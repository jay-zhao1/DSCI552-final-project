"""Build and verify the cached-feature experiment report from saved artifacts."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .data import CLASSES, digest
from .metrics import classification_metrics
from .report import FINAL_MODELS, METRICS, SPLITS


def read(path):
    return json.loads(path.read_text())


def verify_run(run, manifest, test):
    result = read(run / "results.json")
    state = read(run / "state.json")
    history = state["history"]
    best = max(history, key=lambda row: row["val_accuracy"])
    assert result["epochs_completed"] == len(history) >= 20
    assert result["best_epoch"] == state["best_epoch"] == best["epoch"]
    assert result["manifest_hash"] == digest(manifest)
    assert result["test_fingerprint"] == test["fingerprint"]
    assert result["class_to_index"] == manifest["class_to_index"]
    stats = read(run / "cache_stats.json")
    assert result["cache_bytes"] == sum(x["bytes"] for x in stats["splits"].values())
    assert np.isclose(
        result["extraction_seconds"],
        sum(x["extraction_seconds"] for x in stats["splits"].values()),
    )
    assert np.isclose(result["training_seconds"], sum(x["seconds"] for x in history))
    assert {key: stats["splits"][key]["images"] for key in SPLITS} == {
        "train": len(manifest["train"]),
        "validation": len(manifest["validation"]),
        "test": len(test["records"]),
    }
    y_test = predictions = None
    for split in SPLITS:
        rows = test["records"] if split == "test" else manifest[split]
        with np.load(run / f"{split}_predictions.npz") as archive:
            y = archive["labels"]
            probabilities = archive["probabilities"]
            assert y.tolist() == [row["label"] for row in rows]
            assert archive["paths"].tolist() == [row["path"] for row in rows]
            measured = classification_metrics(
                y,
                probabilities,
                manifest["class_to_index"],
                archive["probability_classes"].tolist(),
            )
        saved = result["metrics"][split]
        assert saved["n"] == len(rows)
        assert saved["confusion_matrix"] == measured["confusion_matrix"]
        for metric in METRICS:
            np.testing.assert_allclose(
                saved[metric], measured[metric], atol=1e-12, rtol=0
            )
        if split == "test":
            y_test = y
            predictions = probabilities.argmax(axis=1)
    return result, y_test, predictions


def comparison(artifacts, results, labels, predictions):
    """Use shared test-image resamples so pairwise macro-F1 intervals are paired."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(results)
    leader = max(models, key=lambda name: results[name]["metrics"]["test"]["f1_macro"])
    rng = np.random.default_rng(552)
    bootstrap = {model: [] for model in models}
    n = len(labels)
    for _ in range(2000):
        indices = rng.integers(0, n, size=n)
        for model in models:
            cm = np.bincount(
                7 * labels[indices] + predictions[model][indices], minlength=49
            ).reshape(7, 7)
            diag = cm.diagonal()
            denominator = cm.sum(0) + cm.sum(1)
            values = np.divide(
                2 * diag, denominator, out=np.zeros(7), where=denominator != 0
            )
            bootstrap[model].append(float(values.mean()))
    intervals = []
    for model in models:
        if model == leader:
            continue
        delta = np.array(bootstrap[leader]) - bootstrap[model]
        low, high = np.percentile(delta, [2.5, 97.5])
        observed = (
            results[leader]["metrics"]["test"]["f1_macro"]
            - results[model]["metrics"]["test"]["f1_macro"]
        )
        intervals.append([leader, model, float(observed), float(low), float(high)])
    (artifacts / "paired_bootstrap.json").write_text(
        json.dumps(dict(seed=552, repetitions=2000, differences=intervals), indent=2)
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for ax, model in zip(axes.flat, models):
        matrix = np.asarray(results[model]["metrics"]["test"]["confusion_matrix"])
        normalized = matrix / matrix.sum(1, keepdims=True)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for (i, j), value in np.ndenumerate(normalized):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.6 else "#142d43",
                fontsize=7,
            )
        ax.set(
            xticks=range(7),
            yticks=range(7),
            yticklabels=CLASSES,
            title=model,
            ylabel="True class",
            xlabel="Predicted class",
        )
        ax.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
    chart = artifacts / "test_confusion_matrices.png"
    fig.savefig(chart, dpi=175)
    plt.close(fig)
    return leader, intervals, chart


def generate(artifacts, source):
    audit = read(source / "data_audit.json")
    manifest = read(source / "split_manifest.json")
    test = read(source / "test_manifest.json")
    complete, predictions, labels = {}, {}, None
    for model in FINAL_MODELS:
        run = artifacts / "full" / model
        path = run / "results.json"
        if path.exists() and set(SPLITS) <= read(path)["metrics"].keys():
            complete[model], labels, predictions[model] = verify_run(
                run, manifest, test
            )
    final = len(complete) == 4
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="SubtitleCentered",
            fontSize=10,
            leading=14,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#38556a"),
        )
    )
    story = []

    def paragraph(value, style="BodyText"):
        story.append(Paragraph(value, styles[style]))

    def table(headers, rows, widths=None):
        t = Table([headers, *rows], colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183a53")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.HexColor("#eef4f8"), colors.white],
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.extend([t, Spacer(1, 10)])

    paragraph("Seven-class scene classification", "Title")
    paragraph(
        f"USC DSCI 552 final project | {'Formal experiment report' if final else 'Progress report'}",
        "SubtitleCentered",
    )
    paragraph("Data and validation design", "Heading2")
    table(
        ["Class", "Train", "Validation", "Official test"],
        [
            [
                name,
                audit["train_counts"][name],
                audit["validation_counts"][name],
                audit["test_counts"][name],
            ]
            for name in CLASSES
        ]
        + [
            [
                "Total",
                len(manifest["train"]),
                len(manifest["validation"]),
                len(test["records"]),
            ]
        ],
    )
    paragraph(
        f"We set aside about 20% of each class for validation using seed {manifest['seed']}. The split comes from the {audit['total_training']:,} original training images and is shared by all four models. We decode each image as RGB and resize it to 224 x 224. The order in the table matches the one-hot labels and the seven output columns."
    )
    paragraph(
        f"The data audit found {audit['train_validation_duplicate_hashes']} exact hashes across training and validation, {audit['train_test_duplicate_hashes']} across original training and official test, and {audit['conflicting_label_hash_groups']} repeated-hash groups with conflicting labels. Scores may therefore overstate performance on entirely new scenes."
    )
    paragraph("Frozen ImageNet features and classifier", "Heading2")
    paragraph(
        "The assignment lists ResNet100, so we used Keras ResNet101 as the closest available model. We froze each backbone and ran it in inference mode. The original penultimate layers are avg_pool (2,048 features) for both ResNets, top_dropout (1,280) for EfficientNetB0, and fc2 (4,096) for VGG16. EfficientNet preprocesses its inputs internally. For ResNet and VGG16, we convert RGB to BGR and subtract the ImageNet channel means."
    )
    paragraph(
        "The head applies ReLU, batch normalization and 20% dropout to features, followed by one trainable seven-unit Dense layer with L2 regularization (0.0001) and softmax. Adam (0.001) optimizes categorical cross-entropy."
    )
    paragraph("Cached augmentation and evaluation", "Heading2")
    paragraph(
        "Running the frozen backbones every epoch was the slowest part of training. We instead save four float32 feature vectors per training image by default. Each version uses independent random draws for cropping, zoom, rotation, horizontal flipping, contrast, and translation. At the start of each epoch, we pick one saved version per image and shuffle the training examples. This saves computation, but the same four transformations can recur across epochs. We store clean features separately for each split and build the test cache only at final evaluation."
    )
    paragraph(
        "We keep the checkpoint with the lowest validation classification error (1 minus accuracy), starting at epoch 1. If two epochs tie, we keep the earlier one. Training runs for at least 20 epochs before early stopping can take effect. Macro precision, recall, and F1 use the highest-probability class. Macro one-vs-rest ROC-AUC uses all seven softmax probabilities. The plotted loss includes L2 regularization."
    )
    story.append(PageBreak())
    paragraph("Execution and measured results", "Heading1")
    progress = []
    for model in FINAL_MODELS:
        p = artifacts / "full" / model / "state.json"
        smoke = artifacts / "smoke" / model / "results.json"
        checks = artifacts / "smoke" / model / "cache_checks.json"
        error = (
            max(x["max_probability_delta"] for x in read(checks).values())
            if checks.exists()
            else None
        )
        progress.append(
            [
                model,
                read(smoke)["epochs_completed"] if smoke.exists() else "Pending",
                f"{error:.2e}" if error is not None else "Pending",
                len(read(p)["history"]) if p.exists() else 0,
                complete[model]["best_epoch"] if model in complete else "Pending",
            ]
        )
    table(
        [
            "Backbone",
            "Smoke epochs",
            "Max parity delta",
            "Formal epochs",
            "Selected epoch",
        ],
        progress,
    )
    if not final:
        benchmark = artifacts / "smoke_benchmark.json"
        if benchmark.exists():
            measured = read(benchmark)
            paragraph(
                f"The local smoke benchmark used {measured['host_model']} with {measured['cpu_cores']} CPU cores. Each timing includes graph warm-up and represents a small smoke workload."
            )
            table(
                ["Backbone", "Feature vectors", "Extract seconds", "Vectors/second"],
                [
                    [
                        model,
                        run["feature_vectors"],
                        f"{run['extraction_seconds']:.2f}",
                        f"{run['vectors_per_second']:.2f}",
                    ]
                    for model, run in sorted(measured["models"].items())
                ],
            )
    if complete:
        runtime = []
        for model, result in complete.items():
            runtime.append(
                [
                    model,
                    result["feature_variants"],
                    result["extraction_batch_size"],
                    result["training_batch_size"],
                    f"{result['extraction_seconds'] / 60:.1f}",
                    f"{result['cache_bytes'] / 2**20:.1f}",
                    f"{result['training_seconds'] / result['epochs_completed']:.2f}",
                    f"{result['total_seconds_this_invocation'] / 60:.1f}",
                ]
            )
        table(
            [
                "Backbone",
                "Variants",
                "Extract B",
                "Train B",
                "Extract min",
                "MiB",
                "Fit s/epoch",
                "Wall min*",
            ],
            runtime,
        )
        paragraph(
            "* Wall time is the duration of the successful run. Extraction and training times include work saved and reused from earlier attempts. Each run records its platform and device."
        )
    if not final:
        paragraph(
            "The models marked Pending are still awaiting final evaluation. The small smoke runs check feature agreement, checkpoint reload, and metric calculation. The table below includes only models that finished at least 20 full-data epochs and completed all three evaluations."
        )
    rows = []
    for model in FINAL_MODELS:
        if model not in complete:
            continue
        for split in SPLITS:
            values = complete[model]["metrics"][split]
            rows.append(
                [model, split, values["n"]] + [f"{values[k]:.4f}" for k in METRICS]
            )
    if rows:
        table(
            ["Backbone", "Split", "N", "Macro P", "Macro R", "Macro F1", "OVR AUC"],
            rows,
        )
    for group in (FINAL_MODELS[:2], FINAL_MODELS[2:]):
        charts = [
            (model, artifacts / "full" / model / "learning_curves.png")
            for model in group
        ]
        charts = [(model, path) for model, path in charts if path.exists()]
        if charts:
            story.append(PageBreak())
            paragraph("Learning curves", "Heading1")
            for model, path in charts:
                story.append(
                    KeepTogether(
                        [
                            Paragraph(model, styles["Heading2"]),
                            Image(str(path), width=7 * inch, height=2.55 * inch),
                        ]
                    )
                )
    if final:
        leader, intervals, chart = comparison(artifacts, complete, labels, predictions)
        story.append(PageBreak())
        paragraph("Official test comparison", "Heading1")
        paragraph(
            f"{leader} achieved the highest observed official test macro-F1, {complete[leader]['metrics']['test']['f1_macro']:.4f}. The table gives unadjusted 95% paired bootstrap intervals from 2,000 shared test-image resamples. The intervals show how the comparison changes across resamples of the test images. They do not account for different training seeds, and duplicate images may make the results look better than they would on entirely new scenes."
        )
        table(
            ["Leader", "Comparison", "Macro-F1 gap", "95% low", "95% high"],
            [
                [a, b, f"{gap:.4f}", f"{low:.4f}", f"{high:.4f}"]
                for a, b, gap, low, high in intervals
            ],
        )
        if any(low <= 0 for _, _, _, low, _ in intervals):
            paragraph(
                "At least one interval includes zero, so the test results leave the overall winner uncertain."
            )
        else:
            paragraph(
                "The intervals all favor the model with the highest test macro-F1 in this run. We identified that model after seeing the scores, so the intervals are descriptive."
            )
        story.append(Image(str(chart), width=6.4 * inch, height=4.98 * inch))
    paragraph("Reproduction and sources", "Heading2")
    paragraph(
        "Run <font name='Courier'>./scripts/python.sh run_cached.py --epochs 20</font> from the project root. The README explains setup, how to resume, and how to rebuild the report. We followed Final Project.pdf (pp. 1-2) and used the reference notebook as a starting point for the caching idea. We used AI assistance with implementation and testing."
    )
    destination = artifacts / ("final_report.pdf" if final else "progress_report.pdf")
    temporary = destination.with_suffix(".tmp")

    def page_footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#38556a"))
        canvas.drawString(
            0.65 * inch, 0.30 * inch, "USC DSCI 552 | Scene classification"
        )
        canvas.drawRightString(
            document.pagesize[0] - 0.65 * inch, 0.30 * inch, str(document.page)
        )
        canvas.restoreState()

    SimpleDocTemplate(
        str(temporary),
        title="Seven-class scene classification",
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.5 * inch,
    ).build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    if final:
        from pypdf import PdfReader

        pdf = PdfReader(temporary)
        extracted = "\n".join(page.extract_text() for page in pdf.pages)
        if sum(len(page.images) for page in pdf.pages) != 5 or any(
            f"{complete[model]['metrics'][split][metric]:.4f}" not in extracted
            for model in FINAL_MODELS
            for split in SPLITS
            for metric in METRICS
        ):
            raise ValueError("Rendered PDF is missing expected metrics or figures")
    temporary.replace(destination)
    print(destination)
    if final:
        files = [destination, chart, artifacts / "paired_bootstrap.json"]
        for model in FINAL_MODELS:
            run = artifacts / "full" / model
            files.extend(
                run / name
                for name in (
                    "results.json",
                    "learning_curves.png",
                    "history.csv",
                    "cache_stats.json",
                    "environment.json",
                )
            )
        archive = artifacts / "final_cached_submission.zip"
        archive_temp = archive.with_suffix(".tmp")
        with ZipFile(archive_temp, "w", compression=ZIP_DEFLATED) as bundle:
            for path in files:
                bundle.write(path, path.relative_to(artifacts))
        archive_temp.replace(archive)
        print(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts_cached"))
    parser.add_argument("--source", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    generate(args.artifacts, args.source)


if __name__ == "__main__":
    main()
