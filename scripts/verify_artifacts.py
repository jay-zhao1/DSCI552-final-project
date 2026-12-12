"""Check persisted run consistency without launching training or reading test labels."""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np

from scene_project.data import CLASSES
from scene_project.metrics import classification_metrics


def verify(artifacts=Path("artifacts"), reload_checkpoints=False, data_dir=Path(".")):
    mapping = json.loads((artifacts / "class_to_index.json").read_text())
    manifest = json.loads((artifacts / "split_manifest.json").read_text())
    assert mapping == manifest["class_to_index"] == dict(zip(CLASSES, range(7)))
    training, validation = manifest["train"], manifest["validation"]
    assert not ({r["path"] for r in training} & {r["path"] for r in validation})
    checks = []
    for path in sorted((artifacts / "smoke").glob("*/results.json")):
        run = path.parent
        state = json.loads((run / "state.json").read_text())
        results = json.loads(path.read_text())
        assert results["epochs_completed"] == len(state["history"])
        best = max(state["history"], key=lambda row: row["val_accuracy"])
        assert state["best_epoch"] == results["best_epoch"] == best["epoch"]
        assert (run / "checkpoints" / state["best_checkpoint"]).is_file()
        assert (run / "checkpoints" / state["latest"]).is_file()
        assert all(json.loads((run / "smoke_checks.json").read_text()).values())
        for split in ["train", "validation"]:
            predictions = np.load(run / f"{split}_predictions.npz")
            calculated = classification_metrics(
                predictions["labels"],
                predictions["probabilities"],
                mapping,
                predictions["probability_classes"].tolist(),
            )
            for metric in [
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "roc_auc_ovr_macro",
            ]:
                assert np.isclose(calculated[metric], results["metrics"][split][metric])
        if reload_checkpoints:
            from tensorflow import keras

            from scene_project.models import dataset

            model = keras.models.load_model(run / "checkpoints" / state["latest"])
            steps = math.ceil(
                results["metrics"]["train"]["n"] / state["config"]["batch_size"]
            )
            assert int(model.optimizer.iterations.numpy()) == steps * len(
                state["history"]
            )
            assert not model.get_layer("frozen_backbone").trainable_variables
            model.load_weights(run / "checkpoints" / state["best_checkpoint"])
            saved = np.load(run / "validation_predictions.npz")
            by_path = {r["path"]: r for r in validation}
            rows = [by_path[path] for path in saved["paths"].tolist()]
            ds = dataset(
                rows,
                data_dir.resolve(),
                run.name,
                state["config"]["batch_size"],
                manifest["seed"],
            )
            np.testing.assert_allclose(
                model.predict(ds, verbose=0), saved["probabilities"], atol=1e-6
            )
            del model
            keras.backend.clear_session()
            gc.collect()
        checks.append(
            {
                "model": run.name,
                "epochs": len(state["history"]),
                "selected_epoch": state["best_epoch"],
                "saved_metrics_recomputed": True,
                "independent_checkpoint_reload": reload_checkpoints,
            }
        )
    assert len(checks) == 4
    output = {
        "split_paths_disjoint": True,
        "mapping_verified": True,
        "smoke_runs": checks,
    }
    (artifacts / "artifact_verification.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--reload-checkpoints", action="store_true")
    args = parser.parse_args()
    verify(args.artifacts, args.reload_checkpoints, args.data_dir)
