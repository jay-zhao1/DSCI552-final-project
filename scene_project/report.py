"""Generate the English report strictly from saved audit and run artifacts."""

import base64
import html
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .data import CLASSES, digest
from .metrics import classification_metrics

FINAL_MODELS = ("resnet50", "efficientnetb0", "vgg16", "resnet101")
SPLITS = ("train", "validation", "test")
METRICS = ("precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro")


def read_json(path):
    return json.loads(path.read_text())


def package_verified_report(artifacts):
    """Check persisted predictions, checkpoint selection and split identity before packaging."""
    manifest = read_json(artifacts / "split_manifest.json")
    test = read_json(artifacts / "test_manifest.json")
    rows_by_split = {
        "train": manifest["train"],
        "validation": manifest["validation"],
        "test": test["records"],
    }
    mapping = manifest["class_to_index"]
    manifest_hash = digest(manifest)
    files = [artifacts / "report.html"]
    for model in FINAL_MODELS:
        run = artifacts / "full" / model
        result = read_json(run / "results.json")
        state = read_json(run / "state.json")
        history = state["history"]
        best = max(history, key=lambda row: row["val_accuracy"])
        if (
            len(history) < 20
            or result["model"] != model
            or result["smoke"]
            or result["epochs_completed"] != len(history)
            or result["best_epoch"] != best["epoch"]
            or state["best_epoch"] != best["epoch"]
            or result["manifest_hash"] != manifest_hash
            or result["class_to_index"] != mapping
            or result["test_fingerprint"] != test["fingerprint"]
        ):
            raise ValueError(f"{model}: inconsistent final run metadata")
        for split, rows in rows_by_split.items():
            with np.load(run / f"{split}_predictions.npz") as predictions:
                if predictions["paths"].tolist() != [
                    row["path"] for row in rows
                ] or predictions["labels"].tolist() != [row["label"] for row in rows]:
                    raise ValueError(
                        f"{model}/{split}: predictions do not match the saved split"
                    )
                measured = classification_metrics(
                    predictions["labels"],
                    predictions["probabilities"],
                    mapping,
                    predictions["probability_classes"].tolist(),
                )
            saved = result["metrics"][split]
            if saved["n"] != len(rows) or any(
                not np.isclose(measured[key], saved[key], rtol=0, atol=1e-12)
                for key in METRICS
            ):
                raise ValueError(
                    f"{model}/{split}: saved metrics do not match archived probabilities"
                )
        curve = run / "learning_curves.png"
        if not curve.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"{model}: invalid learning curve image")
        files.extend([run / "results.json", curve])
    output = artifacts / "final_submission_review.zip"
    temp = output.with_suffix(".zip.tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(artifacts))
    temp.replace(output)
    print(
        f"Verified 12 formal result rows and four formal learning curves. Review bundle: {output}"
    )


def generate(artifacts):
    artifacts = Path(artifacts)
    audit = json.loads((artifacts / "data_audit.json").read_text())
    mapping = json.loads((artifacts / "class_to_index.json").read_text())

    def table(headers, rows):
        return (
            "<table><thead><tr>"
            + "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row)
                + "</tr>"
                for row in rows
            )
            + "</tbody></table>"
        )

    body = [
        "<h1>Seven-Class Scene Classification</h1><p>USC DSCI 552 final project. Python and TensorFlow/Keras. All numbers below are read from saved execution artifacts; pending entries are not estimates of model quality.</p>"
    ]
    body += [
        "<h2>Data audit and split</h2>",
        table(
            [
                "Class / softmax index",
                "Original training",
                "Fit partition",
                "Validation",
                "Official test",
            ],
            [
                [
                    f"{c} / {mapping[c]}",
                    audit["training_counts"][c],
                    audit["train_counts"][c],
                    audit["validation_counts"][c],
                    audit["test_counts"][c],
                ]
                for c in CLASSES
            ],
        ),
    ]
    body += [
        f"<p>Readable training images: {audit['total_training']:,}; readable official test images: {audit['total_test']:,}. Unreadable training/test files: {len(audit['unreadable_train'])}/{len(audit['unreadable_test'])}. Official test complete by the available audit: {audit['test_complete']}. Training count matches the stated 16,034: {audit['expected_training_total_matches']}.</p>"
    ]
    if "conflicting_label_hash_groups" in audit:
        body.append(
            f"<p>Across all partitions, {audit['duplicate_hash_groups']} exact-hash groups contain repeated files, and {audit['conflicting_label_hash_groups']} groups contain conflicting class labels. Labels are retained as supplied; these ambiguities limit interpretation.</p>"
        )
    body += [
        "<p>The training ZIPs store images at their roots. Each is extracted under its named class. Existing extracted directories, including Data/seg_train/seg_train and Data/seg_test/seg_test, are discovered automatically. Hidden AppleDouble files are ignored. The test ZIP is a separate labeled source and is never constructed from training images. Completeness means all seven classes are nonempty with no unreadable image or unknown class directory; no authoritative expected per-class test counts were supplied, so completeness beyond those checks cannot be certified.</p>",
        "<p>NumPy default_rng(552) permutes the sorted file list separately within each class; round(0.2 × class size) images go to validation, and the remainder to training. The immutable split_manifest.json records relative paths, labels, SHA-256 hashes, and dimensions. class_to_index.json fixes softmax column order. Every backbone uses these exact partitions. A changed training fingerprint or seed requires explicit --refresh; existing run configurations reject a changed manifest. Test records have their own manifest and fingerprint.</p>",
        f"<p>Duplicate file hashes within original training: {audit['duplicate_training_files']}; distinct hashes shared across train/validation: {audit['train_validation_duplicate_hashes']}; shared across original training/official test: {audit['train_test_duplicate_hashes']}. Hash duplicates are disclosed rather than silently changing the prescribed image-level split. The duplicate_groups.json artifact lists paths and labels for inspection. If present, these overlaps can inflate measured generalization.</p>",
        "<p>Each image is decoded to RGB and resized with bilinear interpolation to 224 × 224. ResNet and VGG use their Keras ImageNet preprocessing (RGB to BGR and channel mean subtraction). EfficientNet receives float pixels in [0,255] directly: its internal rescaling is retained and no external division by 255 is applied. A build-time assertion checks its initial Rescaling layer. Training applies random crop (202 × 202 then resize), zoom (0.85–1.15), rotation (±36°), horizontal flipping, contrast (0.8–1.2), and translation (±10%). Transform seeds depend on the shared seed, epoch, and shuffled example position; evaluation disables all six augmentations.</p>",
        "<h2>Model design and assignment interpretation</h2><p>The handout says “ResNet100.” No clarification was found among the supplied files. This implementation explicitly assumes Keras ResNet101, configurable with --deep-resnet (ResNet152 is also available). This assumption requires instructor confirmation if an exact alternative is intended.</p>",
        table(
            [
                "Backbone",
                "Original penultimate layer",
                "Feature shape (batch excluded)",
                "Status",
            ],
            [
                ["ResNet50", "avg_pool", "2048", "ImageNet; frozen"],
                [
                    "EfficientNetB0",
                    "top_dropout",
                    "1280",
                    "ImageNet; frozen, inference mode",
                ],
                ["VGG16", "fc2", "4096", "ImageNet; frozen, fc1 and fc2 retained"],
                ["ResNet101 (assumed)", "avg_pool", "2048", "ImageNet; frozen"],
            ],
        ),
        "<p>All backbones are constructed with include_top=True, and the output of original.layers[-2] becomes the feature vector. EfficientNet top_dropout is the literal penultimate layer; inference mode makes it equivalent to its pooled input. VGG16 uses the original fully connected fc2 features rather than substituting global-average pooled convolution features. Each full backbone is nontrainable and called with training=False, keeping pretrained batch normalization and dropout in inference mode.</p>",
        "<p>The head is ReLU on the feature vector → trainable batch normalization → 20% dropout → one trainable Dense(7, kernel L2=0.0001) → softmax. Batch normalization has trainable scale and offset but introduces no Dense layer. ReLU is placed before the seven logits to retain a single trainable fully connected layer while avoiding rectifying the class logits. Frozen original VGG Dense layers remain part of the backbone. Optimization uses Adam (learning rate 0.001) and categorical cross-entropy with seven-dimensional one-hot labels.</p>",
        "<h2>Training and checkpoint protocol</h2><p>The assignment-default batch size is 5 (configurable). Full runs plan 50 epochs by default, can use 20–100, and enforce at least 20 epochs before early stopping. Validation classification error is 1 − validation accuracy. Selection tracks the best accuracy from epoch 1, retains the earliest epoch on ties, and stops after at least 20 epochs when no improvement has occurred for 10 epochs. The lowest validation loss is not the selection rule. Latest full .keras checkpoints include optimizer state; state.json records completed epochs, patience and selected checkpoint. Restarting the same command resumes at the next completed epoch with the same per-epoch data order and transforms. Bitwise continuation of random dropout streams across restarts or hardware is not claimed.</p>",
        "<p>At final evaluation, the selected checkpoint is restored. Training is evaluated again without augmentation or dropout. Macro Precision, Recall and F1 use argmax classes, all seven labels, and zero_division=0. Macro one-vs-rest ROC-AUC uses all seven softmax probability columns. Assertions verify class ordering, finite probabilities, shape and normalization. Prediction archives preserve paths, true labels, softmax scores and column names. AUC is explicitly null if a partition lacks a class.</p>",
        "<h2>Full experiment comparison</h2>",
    ]
    rows = []
    full_results = {}
    run_states = {}
    deep_models = [
        name
        for name in ["resnet101", "resnet152"]
        if (artifacts / "smoke" / name).exists() or (artifacts / "full" / name).exists()
    ] or ["resnet101"]
    for model in ["resnet50", "efficientnetb0", "vgg16"] + deep_models:
        path = artifacts / "full" / model / "results.json"
        result = read_json(path) if path.exists() else None
        state_path = artifacts / "full" / model / "state.json"
        state = read_json(state_path) if state_path.exists() else None
        run_states[model] = state
        for split in SPLITS:
            metrics = result.get("metrics", {}).get(split) if result else None
            if metrics:
                rows.append(
                    [model, split, result["epochs_completed"], result["best_epoch"]]
                    + [
                        f"{metrics[k]:.4f}" if metrics[k] is not None else "undefined"
                        for k in [
                            "precision_macro",
                            "recall_macro",
                            "f1_macro",
                            "roc_auc_ovr_macro",
                        ]
                    ]
                )
                full_results[model] = result
            else:
                rows.append(
                    [
                        model,
                        split,
                        len(state["history"]) if state else "Not run",
                        "Pending",
                        "Pending",
                        "Pending",
                        "Pending",
                        "Pending",
                    ]
                )
    body.append(
        table(
            [
                "Model",
                "Split",
                "Epochs",
                "Selected epoch",
                "Macro P",
                "Macro R",
                "Macro F1",
                "Macro OVR AUC",
            ],
            rows,
        )
    )
    expected_models = ["resnet50", "efficientnetb0", "vgg16"] + deep_models
    completed = {
        name: result
        for name, result in full_results.items()
        if result["epochs_completed"] >= 20
        and all(split in result["metrics"] for split in SPLITS)
    }
    if len(completed) == len(expected_models):
        keys = ["precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"]
        dominance = []
        for name, result in completed.items():
            comparisons = [
                (result["metrics"][split][key], other["metrics"][split][key])
                for other_name, other in completed.items()
                if other_name != name
                for split in SPLITS
                for key in keys
            ]
            if all(
                a is not None and b is not None and a >= b for a, b in comparisons
            ) and any(a > b for a, b in comparisons if a is not None and b is not None):
                dominance.append(name)
        if dominance:
            body.append(
                "<p>"
                + html.escape(", ".join(dominance))
                + " is a consistent measured leader: it is no worse on all four reported macro metrics across all three partitions, and strictly better on at least one comparison. This is descriptive dominance in one seeded experiment, not a significance claim.</p>"
            )
        else:
            body.append(
                "<p>No single model dominates all four macro metrics across all three partitions; these measurements do not show a clear overall winner.</p>"
            )
        leader = max(
            completed,
            key=lambda name: completed[name]["metrics"]["validation"]["f1_macro"],
        )
        body.append(
            f"<p>The highest validation macro F1 is {completed[leader]['metrics']['validation']['f1_macro']:.4f} ({html.escape(leader)}). Repeated seeds or uncertainty intervals would be needed to assess robustness. Official test scores are descriptive and were not used for checkpoint selection.</p>"
        )
    else:
        body.append(
            "<p>No clear winner can be claimed from smoke tests or incomplete full experiments. A credible comparison requires all four completed runs under the same protocol; even then differences without repeated seeds or uncertainty intervals do not establish statistical superiority. The test set is scored only after validation-based selection and is not used to tune models.</p>"
        )
    body.append(
        "<h2>Actual smoke tests (pipeline checks only)</h2><p>Smoke training uses 2 fixed images per class (14 total), validation uses 1 per class (7 total), and two epochs by default (resumed checks may extend this; actual counts appear below). These tiny samples verify execution, not scene-classification performance. The official test is not scored by smoke tests.</p>"
    )
    rows = []
    for path in sorted((artifacts / "smoke").glob("*/results.json")):
        r = read_json(path)
        for split, m in r["metrics"].items():
            rows.append(
                [r["model"], split, m["n"], r["best_epoch"]]
                + [
                    f"{m[k]:.4f}" if m[k] is not None else "undefined"
                    for k in [
                        "precision_macro",
                        "recall_macro",
                        "f1_macro",
                        "roc_auc_ovr_macro",
                    ]
                ]
            )
    body.append(
        table(
            [
                "Model",
                "Split",
                "N",
                "Selected epoch",
                "Macro P",
                "Macro R",
                "Macro F1",
                "Macro OVR AUC",
            ],
            rows,
        )
        if rows
        else "<p>No smoke run completed yet.</p>"
    )
    for path in sorted((artifacts / "smoke").glob("*/history.csv")) + sorted(
        (artifacts / "full").glob("*/history.csv")
    ):
        parent = path.parent
        state = read_json(parent / "state.json")
        metadata = read_json(parent / "model_metadata.json")
        environment = read_json(parent / "environment.json")
        curve_data = base64.b64encode(
            (parent / "learning_curves.png").read_bytes()
        ).decode("ascii")
        mode = (
            "Smoke"
            if state["config"]["smoke"]
            else (
                "Full-data run in progress" if parent.name not in completed else "Full"
            )
        )
        total_seconds = sum(h["seconds"] for h in state["history"])
        body += [
            f"<h3>{mode}: {html.escape(parent.name)}</h3>",
            f"<p>Completed {len(state['history'])} epochs; selected epoch {state['best_epoch']}; recorded fit time {total_seconds:.1f} seconds (excludes weights download, saving and final evaluation). Batch size {state['config']['batch_size']}. Feature layer {metadata['feature_layer']}, shape {metadata['feature_shape']}; trainable parameters {metadata['trainable_parameters']:,}; frozen parameters {metadata['frozen_parameters']:,}. TensorFlow {environment['tensorflow']}, Keras {environment['keras']}; devices: {html.escape(str(environment['devices']))}.</p>",
            f'<img src="data:image/png;base64,{curve_data}" alt="Actual {mode.lower()} classification error and loss curves for {parent.name}">',
        ]
        loss_epoch = min(state["history"], key=lambda row: row["val_loss"])
        if loss_epoch["epoch"] != state["best_epoch"]:
            selected = next(
                row for row in state["history"] if row["epoch"] == state["best_epoch"]
            )
            body.append(
                f"<p>The lowest validation loss occurred at epoch {loss_epoch['epoch']} ({loss_epoch['val_loss']:.4f}), while the selected epoch {state['best_epoch']} had classification error {selected['val_classification_error']:.4f}. Selection follows classification error with earliest-epoch tie breaking; a falling loss alone does not imply fewer classification mistakes.</p>"
            )
        if mode == "Smoke":
            checks = parent / "smoke_checks.json"
            if checks.exists():
                body.append(
                    "<p>Verified: "
                    + html.escape(
                        ", ".join(k for k, v in read_json(checks).items() if v)
                    )
                    + ".</p>"
                )
    pending = [name for name in expected_models if name not in completed]
    if pending:
        progress = ", ".join(
            f"{name}: {len(run_states[name]['history']) if run_states[name] else 0}"
            for name in pending
        )
        body.append(
            "<h2>Execution status</h2>"
            f"<p>Full evaluations are pending for the following models (saved epochs): {html.escape(progress)}.</p>"
        )
    else:
        body.append(
            "<h2>Execution status</h2><p>All listed backbones completed at least 20 "
            "epochs and were evaluated on the training, validation, and official test sets.</p>"
        )
    body += [
        "<h2>Reproduction</h2><pre>./scripts/python.sh -m scene_project prepare\n./scripts/python.sh -m unittest discover -s tests -v\n./scripts/python.sh run_experiments.py --smoke\n./scripts/python.sh run_experiments.py --epochs 20 --batch-size 32\n./scripts/python.sh -m scene_project report</pre>",
        '<p>After adding or completing the official test data, run prepare again without --refresh to preserve the training split, then evaluate each saved full checkpoint:</p><pre>./scripts/python.sh -m scene_project prepare\nfor model in resnet50 efficientnetb0 vgg16 resnet101; do\n  ./scripts/python.sh -m scene_project evaluate --model "$model" --batch-size 32\ndone\n./scripts/python.sh -m scene_project report</pre>',
        '<h2>Sources</h2><p>Assignment: Final Project.pdf, pages 1–2, supplied in this repository. Implementation references: <a href="https://keras.io/api/applications/efficientnet/efficientnet_models/">Keras EfficientNet (input range and built-in preprocessing)</a>; <a href="https://keras.io/api/applications/vgg/vgg_models/">Keras VGG</a>; <a href="https://keras.io/api/applications/resnet/">Keras ResNet</a>; <a href="https://keras.io/guides/transfer_learning/">Keras transfer learning guide</a>. Source code and actual model metadata are authoritative for the installed versions. AI assistance was used in implementation, testing and report generation, as permitted by the instructor according to the project request.</p>',
    ]
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>DSCI 552 Scene Classification Report</title><style>body{font:16px/1.55 system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#1c2936}h1,h2,h3{line-height:1.2}h2{margin-top:36px}table{border-collapse:collapse;font-size:14px;width:100%;margin:16px 0}th,td{text-align:left;padding:8px;border-bottom:1px solid #ccd5dd}th{background:#edf3f7}img{width:100%;max-width:1050px}pre{background:#edf3f7;padding:18px;overflow:auto}@media print{body{font-size:11px}h2{break-after:avoid}img,table{break-inside:avoid}}</style><body>'
        + "".join(body)
        + "</body></html>"
    )
    (artifacts / "report.html").write_text(document)
    print(artifacts / "report.html")
    if set(FINAL_MODELS).issubset(completed):
        package_verified_report(artifacts)
