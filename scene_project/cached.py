"""Resumable ImageNet feature extraction and training on the existing partitions."""

import argparse
import ast
import fcntl
import hashlib
import inspect
import os
import platform
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .data import CLASSES, digest, resolve_image_path, write_json
from .experiment import load_json, plot_history, subset
from .metrics import classification_metrics
from .models import MODEL_NAMES, dataset, make_head, make_model, preprocessing

CHUNK = 512


def weight_hash(backbone):
    result = hashlib.sha256()
    for weight in backbone.weights:
        result.update(str(weight.shape).encode())
        result.update(weight.numpy().tobytes())
    return result.hexdigest()


def verify_inputs(rows, root):
    for row in rows:
        path = resolve_image_path(root, row["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Input differs from audited manifest: {path}")


def extract(cache, key, rows, options, variant=None):
    """Commit complete chunks atomically. Row positions and seeds survive restarts."""
    identity = digest([options["identity"], key, digest(rows), variant])
    directory = cache / key / identity
    directory.mkdir(parents=True, exist_ok=True)
    chunks, records = [], []
    for offset in range(0, len(rows), CHUNK):
        selected = rows[offset : offset + CHUNK]
        path = directory / f"{offset:06d}.npz"
        shape = (len(selected), options["dimension"])
        features = None
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as saved:
                    candidate = saved["features"]
                    seconds = float(saved["seconds"])
                    if (
                        candidate.shape == shape
                        and candidate.dtype == np.float32
                        and np.isfinite(candidate).all()
                        and seconds >= 0
                        and saved["identity"].item() == identity
                        and int(saved["offset"]) == offset
                    ):
                        features = candidate
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pass
        reused = features is not None
        if not reused:
            start = time.perf_counter()
            image_batches = dataset(
                selected,
                options["root"],
                options["model"],
                options["batch"],
                options["seed"],
                augment=variant is not None,
                epoch=0 if variant is None else variant + 1,
                shuffle=False,
                index_offset=offset,
            )
            features = np.concatenate(
                [options["infer"](x).numpy() for x, _ in image_batches]
            )
            if (
                features.shape != shape
                or features.dtype != np.float32
                or not np.isfinite(features).all()
            ):
                raise ValueError(f"Invalid features for {key} at {offset}")
            seconds = time.perf_counter() - start
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as file:
                np.savez(
                    file,
                    features=features,
                    seconds=seconds,
                    identity=identity,
                    offset=offset,
                )
                file.flush()
                os.fsync(file.fileno())
            temp.replace(path)
            print(
                f"{key}: {offset + len(selected)}/{len(rows)} features ({seconds:.2f}s)",
                flush=True,
            )
        chunks.append(features)
        records.append(dict(bytes=path.stat().st_size, seconds=seconds, reused=reused))
    return np.concatenate(chunks), dict(
        images=len(rows),
        bytes=sum(x["bytes"] for x in records),
        extraction_seconds=sum(x["seconds"] for x in records),
        reused_chunks=sum(x["reused"] for x in records),
        chunks=len(records),
        identity=identity,
    )


def evaluate(head, features, rows, mapping, output, split):
    probabilities = head.predict(features, batch_size=256, verbose=0)
    labels = np.array([row["label"] for row in rows])
    classes = sorted(mapping, key=mapping.__getitem__)
    metrics = classification_metrics(labels, probabilities, mapping, classes)
    np.savez_compressed(
        output / f"{split}_predictions.npz",
        probabilities=probabilities,
        labels=labels,
        probability_classes=classes,
        paths=np.array([row["path"] for row in rows]),
    )
    return metrics


def verify_parity(direct, head, features, rows, options, variant=None):
    count = min(len(rows), options["batch"])
    inputs, _ = next(
        iter(
            dataset(
                rows[:count],
                options["root"],
                options["model"],
                count,
                options["seed"],
                augment=variant is not None,
                epoch=0 if variant is None else variant + 1,
                shuffle=False,
            )
        )
    )
    native_features = direct.get_layer("frozen_backbone")(
        inputs, training=False
    ).numpy()
    native_probs = direct(inputs, training=False).numpy()
    cached_probs = head(features[:count], training=False).numpy()
    np.testing.assert_allclose(features[:count], native_features, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(cached_probs, native_probs, atol=2e-5, rtol=2e-4)
    return dict(
        images=count,
        max_feature_delta=float(np.max(np.abs(features[:count] - native_features))),
        max_probability_delta=float(np.max(np.abs(cached_probs - native_probs))),
    )


def run(args, output):
    started = time.perf_counter()
    root = Path(args.data_dir).resolve()
    source = Path(args.source)
    manifest = load_json(source / "split_manifest.json")
    mapping = load_json(source / "class_to_index.json")
    if (
        mapping != manifest["class_to_index"]
        or sorted(mapping, key=mapping.__getitem__) != CLASSES
    ):
        raise ValueError("Class mapping does not match the existing split")
    seed = manifest["seed"]
    train_rows, validation_rows = manifest["train"], manifest["validation"]
    if args.smoke:
        train_rows, validation_rows = subset(train_rows, 2), subset(validation_rows, 1)
    verify_inputs(train_rows + validation_rows, root)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    direct, metadata = make_model(args.model, seed)
    backbone = direct.get_layer("frozen_backbone")
    if backbone.trainable_variables:
        raise ValueError("Expected a fully frozen backbone")
    dimension = int(backbone.output_shape[-1])
    # Path lookup can change without changing the pixels. The manifest and
    # verify_inputs already bind each cached row to its original file bytes.
    pixel_pipeline = inspect.getsource(dataset).replace(
        'resolve_image_path(base, r["path"])', 'base / r["path"]'
    )
    identity = dict(
        version=1,
        manifest=digest(manifest),
        training_fingerprint=manifest["training_fingerprint"],
        architecture=digest(backbone.to_json()),
        pretrained_weights=weight_hash(backbone),
        model=args.model,
        feature_layer=metadata["feature_layer"],
        seed=seed,
        dtype="float32",
        batch=args.extract_batch,
        chunk=CHUNK,
        preprocessing=digest(ast.dump(ast.parse(inspect.getsource(preprocessing)))),
        image_pipeline=digest(ast.dump(ast.parse(pixel_pipeline))),
        variants=args.variants,
        augmentation="202px random crop, horizontal flip, contrast 0.8-1.2, rotation ±36°, zoom 0.85-1.15, translation ±22.4px",
        tensorflow=tf.__version__,
        keras=keras.__version__,
        devices=[str(d) for d in tf.config.list_physical_devices()],
    )
    options = dict(
        identity=identity,
        dimension=dimension,
        root=root,
        model=args.model,
        batch=args.extract_batch,
        seed=seed,
        infer=tf.function(lambda x: backbone(x, training=False), reduce_retracing=True),
    )
    write_json(output / "model_metadata.json", metadata)
    write_json(
        output / "environment.json",
        dict(
            platform=platform.platform(),
            tensorflow=tf.__version__,
            keras=keras.__version__,
            devices=identity["devices"],
        ),
    )
    training_config = dict(cache_identity=digest(identity), batch_size=args.batch_size)
    state_path = output / "state.json"
    state = (
        load_json(state_path)
        if state_path.exists()
        else dict(
            config=training_config,
            history=[],
            best_epoch=None,
            best_accuracy=-1.0,
            wait=0,
        )
    )
    if state["config"] != training_config:
        raise ValueError(
            "This run has a different cache/training configuration; use another artifact directory"
        )
    cache = output / "features"
    stats = {}
    clean_val, stats["validation"] = extract(
        cache, "validation", validation_rows, options
    )
    head_input = keras.Input((dimension,), name="cached_features")
    fresh_head = make_head(head_input, head_input, args.model + "_cached", seed)
    fresh_head.set_weights(
        [
            w
            for layer in direct.layers
            if layer.name != "frozen_backbone"
            for w in layer.get_weights()
        ]
    )
    parity = {
        "clean": verify_parity(direct, fresh_head, clean_val, validation_rows, options)
    }
    variants = []
    for variant in range(args.variants):
        key = f"aug_{variant:02d}"
        features, stats[key] = extract(cache, key, train_rows, options, variant)
        if variant == 0:
            parity["augmented"] = verify_parity(
                direct, fresh_head, features, train_rows, options, variant
            )
        variants.append(features)
    if args.variants > 1 and np.array_equal(variants[0], variants[1]):
        raise ValueError("Augmented feature variants were identical")
    write_json(output / "cache_checks.json", parity)
    write_json(output / "cache_stats.json", dict(identity=identity, splits=stats))
    history = state["history"]
    if history:
        head = keras.models.load_model(output / state["latest"])
        if int(head.optimizer.iterations.numpy()) != state["optimizer_steps"]:
            raise ValueError("Adam state failed to restore")
    else:
        head = fresh_head
    initial_kernel = head.get_layer("scene_logits").kernel.numpy().copy()
    new_epochs = False
    train_labels = np.eye(7, dtype=np.float32)[[row["label"] for row in train_rows]]
    val_labels = np.eye(7, dtype=np.float32)[[row["label"] for row in validation_rows]]
    for index in range(len(history), args.epochs):
        if not args.smoke and index >= 20 and state["wait"] >= args.patience:
            break
        new_epochs = True
        epoch_start = time.perf_counter()
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        choices = rng.integers(args.variants, size=len(train_rows))
        epoch_features = np.empty_like(variants[0])
        for variant, values in enumerate(variants):
            mask = choices == variant
            epoch_features[mask] = values[mask]
        order = rng.permutation(len(train_rows))
        info = head.fit(
            epoch_features[order],
            train_labels[order],
            validation_data=(clean_val, val_labels),
            batch_size=args.batch_size,
            shuffle=False,
            verbose=0,
        ).history
        row = {
            key: float(info[key][0])
            for key in ["loss", "val_loss", "accuracy", "val_accuracy"]
        }
        row.update(
            epoch=index + 1,
            classification_error=1 - row["accuracy"],
            val_classification_error=1 - row["val_accuracy"],
            seconds=time.perf_counter() - epoch_start,
        )
        latest = f"head-epoch-{index + 1:03d}.keras"
        head.save(output / latest)
        if row["val_accuracy"] > state["best_accuracy"]:
            state.update(
                best_accuracy=row["val_accuracy"],
                best_epoch=index + 1,
                best=latest,
                wait=0,
            )
        else:
            state["wait"] += 1
        history.append(row)
        state.update(
            latest=latest, optimizer_steps=int(head.optimizer.iterations.numpy())
        )
        write_json(state_path, state)
        for path in output.glob("head-epoch-*.keras"):
            if path.name not in {state["latest"], state["best"]}:
                path.unlink()
        print(row, flush=True)
    if (
        args.smoke
        and new_epochs
        and np.array_equal(
            initial_kernel, head.get_layer("scene_logits").kernel.numpy()
        )
    ):
        raise ValueError("The smoke classifier failed to learn")
    plot_history(output, history)
    best = keras.models.load_model(output / state["best"])
    if int(best.optimizer.iterations.numpy()) != state["best_epoch"] * (
        (len(train_rows) + args.batch_size - 1) // args.batch_size
    ):
        raise ValueError("Selected checkpoint has wrong optimizer step count")
    del variants
    evaluation_started = time.perf_counter()
    clean_train, stats["train"] = extract(cache, "train", train_rows, options)
    metrics = {
        "train": evaluate(best, clean_train, train_rows, mapping, output, "train"),
        "validation": evaluate(
            best, clean_val, validation_rows, mapping, output, "validation"
        ),
    }
    if args.smoke:
        write_json(
            output / "smoke_checks.json",
            dict(
                cached_and_direct_predictions_match=True,
                optimizer_restored=True,
                checkpoint_predictions_match=bool(
                    np.allclose(
                        best(clean_val, training=False).numpy(),
                        np.load(output / "validation_predictions.npz")["probabilities"],
                        atol=1e-6,
                    )
                ),
            ),
        )
    test_status = "pending"
    test_fingerprint = None
    if not args.smoke:
        test = load_json(source / "test_manifest.json")
        if test["complete"]:
            if test["class_to_index"] != mapping:
                raise ValueError("Official test class mapping mismatch")
            verify_inputs(test["records"], root)
            options["identity"] = {**identity, "test_fingerprint": test["fingerprint"]}
            test_features, stats["test"] = extract(
                cache, "test", test["records"], options
            )
            metrics["test"] = evaluate(
                best, test_features, test["records"], mapping, output, "test"
            )
            test_status = "evaluated once checkpoint selection was complete"
            test_fingerprint = test["fingerprint"]
    write_json(output / "cache_stats.json", dict(identity=identity, splits=stats))
    write_json(
        output / "results.json",
        dict(
            model=args.model,
            smoke=args.smoke,
            epochs_completed=len(history),
            best_epoch=state["best_epoch"],
            metrics=metrics,
            manifest_hash=digest(manifest),
            class_to_index=mapping,
            test_status=test_status,
            test_fingerprint=test_fingerprint,
            extraction_seconds=sum(
                record["extraction_seconds"] for record in stats.values()
            ),
            cache_bytes=sum(record["bytes"] for record in stats.values()),
            training_seconds=sum(row["seconds"] for row in history),
            total_seconds_this_invocation=time.perf_counter() - started,
            evaluation_stage_seconds=time.perf_counter() - evaluation_started,
            feature_variants=args.variants,
            extraction_batch_size=args.extract_batch,
            training_batch_size=args.batch_size,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        "--root",
        dest="data_dir",
        default=".",
        help="Course dataset directory",
    )
    parser.add_argument(
        "--source", default="artifacts", help="Existing split and audit directory"
    )
    parser.add_argument("--artifacts", default="artifacts_cached")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--extract-batch", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(
        args.variants, args.extract_batch, args.batch_size, args.patience
    ) < 1 or args.epochs < (1 if args.smoke else 20):
        parser.error(
            "Positive settings required; formal runs require at least 20 epochs"
        )
    if Path(args.artifacts).resolve() == Path(args.source).resolve():
        parser.error("Keep the cached experiment separate from the original artifacts")
    output = Path(args.artifacts) / ("smoke" if args.smoke else "full") / args.model
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, output)


if __name__ == "__main__":
    main()
