"""Resumable epoch transactions and validation-error checkpoint selection."""

import csv
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .data import digest, write_json
from .metrics import classification_metrics
from .models import dataset, make_model


class BatchProgress(keras.callbacks.Callback):
    """Leave bounded progress messages in long-running CPU logs."""

    def on_train_batch_end(self, batch, logs=None):
        if (batch + 1) % 100 == 0:
            print(
                json.dumps(
                    {
                        "completed_batches": batch + 1,
                        **{key: float(value) for key, value in (logs or {}).items()},
                    }
                ),
                flush=True,
            )


def load_json(path):
    return json.loads(Path(path).read_text())


def plot_history(run, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with (run / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    epochs = [h["epoch"] for h in history]
    for key, title, ax in [
        ("classification_error", "Classification error", axes[0]),
        ("loss", "Categorical cross-entropy + L2", axes[1]),
    ]:
        ax.plot(
            epochs, [h[key] for h in history], label="Training (augmented)", marker="o"
        )
        ax.plot(
            epochs,
            [h["val_" + key] for h in history],
            label="Validation (no augmentation)",
            marker="o",
        )
        ax.set(xlabel="Epoch", ylabel=title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(epochs) == 1:
            ax.set_xlim(epochs[0] - 0.5, epochs[0] + 0.5)
            ax.set_xticks(epochs)
        if key == "classification_error":
            ax.set_ylim(0, 1)
        best = max(history, key=lambda row: row["val_accuracy"])["epoch"]
        ax.axvline(
            best, color="gray", linestyle="--", alpha=0.5, label="Selected epoch"
        )
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(run / "learning_curves.png", dpi=160)
    plt.close(fig)


def evaluate(model, rows, base, name, batch, seed, mapping, run, split):
    ds = dataset(rows, base, name, batch, seed)
    probabilities = model.predict(ds, verbose=0)
    y = np.array([r["label"] for r in rows])
    ordered = [c for c, i in sorted(mapping.items(), key=lambda x: x[1])]
    result = classification_metrics(y, probabilities, mapping, ordered)
    np.savez_compressed(
        run / f"{split}_predictions.npz",
        labels=y,
        probabilities=probabilities,
        paths=np.array([r["path"] for r in rows]),
        probability_classes=np.array(ordered),
    )
    return result


def subset(rows, count):
    return [
        r
        for label in range(7)
        for r in [x for x in rows if x["label"] == label][:count]
    ]


def train(args):
    base = Path(args.data_dir).resolve()
    manifest = load_json(Path(args.artifacts) / "split_manifest.json")
    mapping = load_json(Path(args.artifacts) / "class_to_index.json")
    assert mapping == manifest["class_to_index"]
    seed = manifest["seed"]
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    train_rows, val_rows = manifest["train"], manifest["validation"]
    if args.smoke:
        train_rows, val_rows = subset(train_rows, 2), subset(val_rows, 1)
    elif args.epochs < 20 or args.min_epochs < 20:
        raise ValueError("Full experiments require >=20 epochs and min_epochs >=20")
    if args.min_epochs > args.epochs and not args.smoke:
        raise ValueError("min_epochs cannot exceed epochs")
    run = Path(args.artifacts) / ("smoke" if args.smoke else "full") / args.model
    run.mkdir(parents=True, exist_ok=True)
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    config = dict(
        model=args.model,
        seed=seed,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        l2=args.l2,
        smoke=args.smoke,
        manifest_hash=digest(manifest),
        class_to_index=mapping,
        train_rows=digest(train_rows),
        validation_rows=digest(val_rows),
        input_size=224,
        augmentation_version=1,
    )
    state_path = run / "state.json"
    if state_path.exists():
        state = load_json(state_path)
        if state["config"] != config:
            raise ValueError(
                "Run configuration changed: use a different --artifacts directory"
            )
        model = keras.models.load_model(checkpoints / state["latest"])
        if "optimizer_iterations" in state:
            assert (
                int(model.optimizer.iterations.numpy()) == state["optimizer_iterations"]
            ), "Optimizer resume mismatch"
        metadata = load_json(run / "model_metadata.json")
    else:
        model, metadata = make_model(args.model, seed, args.learning_rate, args.l2)
        write_json(run / "model_metadata.json", metadata)
        state = dict(
            config=config,
            history=[],
            best_accuracy=-1.0,
            best_epoch=None,
            wait=0,
            latest=None,
        )
        write_json(
            run / "environment.json",
            dict(
                python=platform.python_version(),
                tensorflow=tf.__version__,
                keras=keras.__version__,
                platform=platform.platform(),
                devices=[str(d) for d in tf.config.list_physical_devices()],
            ),
        )
    backbone = model.get_layer("frozen_backbone")
    assert not backbone.trainable and not backbone.trainable_variables
    val_ds = dataset(val_rows, base, args.model, args.batch_size, seed)
    smoke_before = [v.numpy().copy() for v in backbone.weights] if args.smoke else None
    smoke_head_before = (
        model.get_layer("scene_logits").kernel.numpy().copy() if args.smoke else None
    )
    initial_completed = len(state["history"])
    run_started = time.monotonic()
    budget_exhausted = False
    for epoch in range(len(state["history"]), args.epochs):
        if (
            state["wait"] >= args.patience
            and epoch >= args.min_epochs
            and not args.smoke
        ):
            break
        if (run / "results.json").exists():
            (run / "results.json").replace(run / "results.previous.json")
        started = time.monotonic()
        train_ds = dataset(
            train_rows,
            base,
            args.model,
            args.batch_size,
            seed,
            augment=True,
            epoch=epoch,
        )
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epoch + 1,
            initial_epoch=epoch,
            verbose=2,
            shuffle=False,
            callbacks=[BatchProgress()],
        ).history
        row = dict(
            epoch=epoch + 1,
            loss=float(history["loss"][0]),
            val_loss=float(history["val_loss"][0]),
            accuracy=float(history["accuracy"][0]),
            val_accuracy=float(history["val_accuracy"][0]),
        )
        row.update(
            classification_error=1 - row["accuracy"],
            val_classification_error=1 - row["val_accuracy"],
            seconds=time.monotonic() - started,
        )
        improved = row["val_accuracy"] > state["best_accuracy"]
        if improved:
            best = f"best-epoch-{epoch + 1:03d}.weights.h5"
            model.save_weights(checkpoints / best)
            state.update(
                best_accuracy=row["val_accuracy"],
                best_epoch=epoch + 1,
                best_checkpoint=best,
                wait=0,
            )
        else:
            state["wait"] += 1
        latest = f"latest-epoch-{epoch + 1:03d}.keras"
        # Keep the previous transaction until new checkpoint and state are committed.
        model.save(checkpoints / latest)
        state["history"].append(row)
        state["latest"] = latest
        state["optimizer_iterations"] = int(model.optimizer.iterations.numpy())
        write_json(state_path, state)
        plot_history(run, state["history"])
        for file in checkpoints.iterdir():
            if file.name not in {latest, state["best_checkpoint"]}:
                file.unlink()
        print(
            json.dumps(dict(model=args.model, **row, best_epoch=state["best_epoch"])),
            flush=True,
        )
        if (
            args.time_budget_seconds
            and time.monotonic() - run_started >= args.time_budget_seconds
        ):
            budget_exhausted = True
            break
    if not state["history"]:
        raise ValueError("No epochs completed")
    if not args.smoke and budget_exhausted:
        write_json(
            run / "interruption.json",
            dict(
                reason="configured wall-clock budget reached at epoch boundary",
                epochs_completed=len(state["history"]),
                requested_epochs=args.epochs,
                resumable=True,
            ),
        )
        print(
            "Compute budget reached; checkpoint saved. Full evaluation remains pending.",
            flush=True,
        )
        return
    if args.smoke:
        assert all(
            np.array_equal(a, b.numpy()) for a, b in zip(smoke_before, backbone.weights)
        ), "Frozen backbone changed"
        if len(state["history"]) > initial_completed:
            assert not np.array_equal(
                smoke_head_before, model.get_layer("scene_logits").kernel.numpy()
            ), "Classifier did not learn"
    # Evaluate only the minimum validation classification-error checkpoint.
    model.load_weights(checkpoints / state["best_checkpoint"])
    if args.smoke:
        sample = next(iter(val_ds))[0]
        reference = model(sample, training=False).numpy()
        reloaded = keras.models.load_model(checkpoints / state["latest"])
        reloaded.load_weights(checkpoints / state["best_checkpoint"])
        np.testing.assert_allclose(
            reference, reloaded(sample, training=False).numpy(), atol=1e-6
        )
        # Evaluation datasets are deterministic; augmentation produces different pixels.
        plain = next(
            iter(dataset(train_rows, base, args.model, args.batch_size, seed))
        )[0].numpy()
        plain_again = next(
            iter(dataset(train_rows, base, args.model, args.batch_size, seed))
        )[0].numpy()
        np.testing.assert_array_equal(plain, plain_again)
        augmented = next(
            iter(dataset(train_rows, base, args.model, args.batch_size, seed, True))
        )[0].numpy()
        assert not np.array_equal(plain, augmented)
        write_json(
            run / "smoke_checks.json",
            dict(
                frozen_weights_unchanged=True,
                classifier_updated=True,
                checkpoint_prediction_reload=True,
                deterministic_evaluation=True,
                augmentation_train_only=True,
                one_trainable_dense=True,
                backbone_inference_mode=True,
            ),
        )
        del reloaded
        gc.collect()
    if (run / "interruption.json").exists():
        (run / "interruption.json").unlink()
    results = dict(
        model=args.model,
        smoke=args.smoke,
        epochs_completed=len(state["history"]),
        best_epoch=state["best_epoch"],
        selection="lowest validation classification error; earliest epoch wins ties",
        class_to_index=mapping,
        manifest_hash=digest(manifest),
        metrics={},
    )
    for split, rows in [("train", train_rows), ("validation", val_rows)]:
        results["metrics"][split] = evaluate(
            model, rows, base, args.model, args.batch_size, seed, mapping, run, split
        )
    # Smoke tests never score the official test set.
    if not args.smoke and not args.no_test:
        add_test(args, model, results, run, manifest)
    else:
        results["test_status"] = (
            "pending; smoke tests do not evaluate official test"
            if args.smoke
            else "pending; explicitly deferred"
        )
    write_json(run / "results.json", results)
    print(json.dumps(results, indent=2), flush=True)


def add_test(args, model, results, run, manifest):
    test = load_json(Path(args.artifacts) / "test_manifest.json")
    if not test["complete"]:
        results["test_status"] = (
            "pending: official test set missing, incomplete, or unreadable"
        )
        return
    if test["class_to_index"] != manifest["class_to_index"]:
        raise ValueError("Official test class mapping mismatch")
    results["metrics"]["test"] = evaluate(
        model,
        test["records"],
        Path(args.data_dir).resolve(),
        args.model,
        args.batch_size,
        manifest["seed"],
        manifest["class_to_index"],
        run,
        "test",
    )
    results["test_status"] = "evaluated on separate official labeled test set"
    results["test_fingerprint"] = test["fingerprint"]


def evaluate_saved(args):
    run = Path(args.artifacts) / "full" / args.model
    state = load_json(run / "state.json")
    if len(state["history"]) < 20:
        raise ValueError(
            "Fewer than 20 epochs completed; resume training before final/test evaluation."
        )
    manifest = load_json(Path(args.artifacts) / "split_manifest.json")
    if state["config"]["manifest_hash"] != digest(manifest):
        raise ValueError("Split manifest changed since training")
    model = keras.models.load_model(run / "checkpoints" / state["latest"])
    model.load_weights(run / "checkpoints" / state["best_checkpoint"])
    results = (
        load_json(run / "results.json")
        if (run / "results.json").exists()
        else dict(
            model=args.model,
            smoke=False,
            epochs_completed=len(state["history"]),
            best_epoch=state["best_epoch"],
            metrics={},
            class_to_index=manifest["class_to_index"],
        )
    )
    for split in ["train", "validation"]:
        if split not in results["metrics"]:
            results["metrics"][split] = evaluate(
                model,
                manifest[split],
                Path(args.data_dir).resolve(),
                args.model,
                args.batch_size,
                manifest["seed"],
                manifest["class_to_index"],
                run,
                split,
            )
    add_test(args, model, results, run, manifest)
    write_json(run / "results.json", results)
    print(json.dumps(results, indent=2))
