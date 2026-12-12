"""Verify saved experiments and execute the submission notebook without retraining."""

import hashlib
import json
import os
import sys
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory
from textwrap import dedent

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from scene_project.cached_report import verify_run
from scene_project.report import FINAL_MODELS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
CACHED = Path("artifacts_cached")
SOURCE = Path("artifacts")
DESTINATION = ROOT / "DSCI552_Final_Project.ipynb"


def read(path):
    return json.loads(path.read_text())


def verified_inventory():
    """Recompute all formal metrics from their original probability archives."""
    manifest = read(ROOT / SOURCE / "split_manifest.json")
    official_test = read(ROOT / SOURCE / "test_manifest.json")
    cached = ROOT / CACHED
    required = [
        cached / "final_report.pdf",
        cached / "paired_bootstrap.json",
        cached / "test_confusion_matrices.png",
    ]
    for model in FINAL_MODELS:
        run = cached / "full" / model
        required.extend(
            run / name
            for name in ("results.json", "history.csv", "learning_curves.png")
        )
        required.extend(run / f"{split}_predictions.npz" for split in SPLITS)
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Final evaluation is still pending. Missing: " + ", ".join(missing)
        )
    for model in FINAL_MODELS:
        result, _, _ = verify_run(cached / "full" / model, manifest, official_test)
        if result.get("smoke") or result["model"] != model:
            raise ValueError(f"Invalid formal run for {model}")
    publishable = [
        SOURCE / "data_audit.json",
        SOURCE / "split_manifest.json",
        SOURCE / "class_to_index.json",
        SOURCE / "test_manifest.json",
        CACHED / "paired_bootstrap.json",
        CACHED / "test_confusion_matrices.png",
    ]
    for model in FINAL_MODELS:
        run = CACHED / "full" / model
        publishable.extend(
            run / name
            for name in ("results.json", "history.csv", "learning_curves.png")
        )
    return {
        path.as_posix(): hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in publishable
    }


def notebook(inventory):
    def markdown(value):
        return new_markdown_cell(dedent(value).strip())

    def code(value):
        return new_code_cell(dedent(value).strip())

    intro = markdown("""
        # DSCI 552 Final Project
        ## Seven-class scene classification

        This notebook follows sections 1(a)–1(c)(v) of the assignment. It uses the
        project’s Python modules for reproducible training. The saved outputs below
        include the actual four formal runs and their official test evaluations.
    """)
    setup = code("""
        import hashlib
        import html
        import json
        import os
        import subprocess
        import sys
        from pathlib import Path

        from IPython.display import Image, Markdown, display

        # Project checkout and course data are independent.
        PROJECT_DIR = Path.cwd()
        if not (PROJECT_DIR / "run_cached.py").is_file():
            PROJECT_DIR = PROJECT_DIR / "DSCI552-final-project"
        PROJECT_DIR = PROJECT_DIR.resolve()

        # Edit this one setting to point to the original course dataset.
        # Examples: Path("/content/course_data") or Path("/content/drive/MyDrive/DSCI552")
        DATA_DIR = Path(os.environ.get("DSCI552_DATA_DIR", PROJECT_DIR / "Data")).expanduser().resolve()

        if not (PROJECT_DIR / "run_cached.py").is_file():
            raise FileNotFoundError("Open the notebook in the project checkout, or set PROJECT_DIR.")
        sys.path.insert(0, str(PROJECT_DIR))
        MODELS = ("resnet50", "efficientnetb0", "vgg16", "resnet101")
        SPLITS = ("train", "validation", "test")
        METRICS = ("precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro")

        # Change this to True to train in a separate directory from the course data.
        RUN_FROM_SCRATCH = False
        RUNS = PROJECT_DIR / ("artifacts_notebook_run" if RUN_FROM_SCRATCH else "artifacts_cached")
        SOURCE = RUNS / "data_audit" if RUN_FROM_SCRATCH else PROJECT_DIR / "artifacts"
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        print(f"Comparing {len(MODELS)} models across {len(SPLITS)} splits.")

        def read_json(path):
            return json.loads(path.read_text())

        def show_table(headers, rows):
            lines = ["| " + " | ".join(headers) + " |",
                     "| " + " | ".join(["---"] * len(headers)) + " |"]
            lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
            def html_row(row, tag):
                return "<tr>" + "".join(f"<{tag}>{html.escape(str(item))}</{tag}>" for item in row) + "</tr>"

            rendered = ("<table><thead>" + html_row(headers, "th") + "</thead><tbody>"
                        + "".join(html_row(row, "td") for row in rows) + "</tbody></table>")
            display({"text/html": rendered, "text/plain": "\\n".join(lines)}, raw=True)
    """)
    reproduction = code("""
        if RUN_FROM_SCRATCH:
            if RUNS.exists():
                raise FileExistsError("Move the old scratch run aside before starting a new one.")
            source_path = SOURCE.relative_to(PROJECT_DIR).as_posix()
            subprocess.run([sys.executable, "-m", "scene_project",
                            "--data-dir", str(DATA_DIR), "--artifacts", source_path,
                            "prepare"], cwd=PROJECT_DIR, check=True)
            subprocess.run([
                sys.executable, "run_cached.py", "--artifacts", RUNS.relative_to(PROJECT_DIR).as_posix(),
                "--data-dir", str(DATA_DIR), "--source", source_path,
                "--epochs", "20", "--batch-size", "32", "--extract-batch", "64",
                "--variants", "4",
            ], cwd=PROJECT_DIR, check=True)
            print("Mode: trained and evaluated all four backbones during this execution.")
        else:
            print("Mode: load the completed formal runs. Training did not run during notebook execution.")
    """)
    hashes = new_code_cell(
        "# Digests recorded after comparing final metrics with the original probability archives.\n"
        + "EXPECTED_SHA256 = "
        + pformat(inventory, width=105)
        + "\n\n"
        + dedent("""
            if not RUN_FROM_SCRATCH:
                for name, expected in EXPECTED_SHA256.items():
                    if hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest() != expected:
                        raise ValueError(f"Artifact differs from the verified copy: {name}")
                print(f"Verified {len(EXPECTED_SHA256)} artifact digests.")
        """).strip()
    )
    cells = [
        intro,
        markdown("""
            ### Reproduction modes

            Open this notebook in the repository root and set `DATA_DIR` to the
            folder containing the original course data. For Colab, point it to a
            runtime folder or to an already mounted Google Drive folder.
            The default mode displays the
            saved formal runs. The builder independently recomputed every final metric
            from the original prediction archives before recording the file digests.
            If the archives are present, this notebook also recomputes the metrics.

            For a fresh run, install the dependencies in the notebook kernel,
            keep the dataset folders and filenames as supplied, and set
            `RUN_FROM_SCRATCH = True`. The notebook invokes the original preparation
            and training commands. Scratch training can take several hours on CPU.
        """),
        setup,
        reproduction,
        hashes,
        markdown("""
            ## 1(a) Task and 1(b) data preparation

            Each image belongs to one of seven scene classes. We use a separate
            official test set and hold out about 20% of each training class with a
            fixed seed. The preparation command audits files, records content hashes,
            and writes the stratified split and class mapping. The image loader
            decodes RGB, resizes to 224 × 224, and returns one-hot labels.
        """),
        code("""
            audit = read_json(SOURCE / "data_audit.json")
            manifest = read_json(SOURCE / "split_manifest.json")
            official_test = read_json(SOURCE / "test_manifest.json")
            mapping = read_json(SOURCE / "class_to_index.json")
            assert mapping == manifest["class_to_index"] == official_test["class_to_index"]
            classes = sorted(mapping, key=mapping.__getitem__)
            show_table(["Class", "Index", "Train", "Validation", "Official test"], [
                (name, mapping[name], audit["train_counts"][name],
                 audit["validation_counts"][name], audit["test_counts"][name])
                for name in classes
            ] + [("Total", "", len(manifest["train"]), len(manifest["validation"]),
                  len(official_test["records"]))])
            print("Stratified split seed:", manifest["seed"])
            print("Duplicate hashes across fit / validation:",
                  audit["train_validation_duplicate_hashes"])
            print("Duplicate hashes across original training / official test:",
                  audit["train_test_duplicate_hashes"])
            print("Duplicate groups with conflicting labels:",
                  audit["conflicting_label_hash_groups"])
        """),
        markdown("""
            ## 1(c)(i) Frozen ImageNet models and 1(c)(ii) image augmentation

            The handout names ResNet100. This project uses ResNet101 as the closest
            standard Keras choice. The ResNets use the original `avg_pool` features,
            EfficientNetB0 uses `top_dropout` in inference mode, and VGG16 uses
            `fc2`. EfficientNet applies its own input scaling. The other backbones
            use their ImageNet RGB-to-BGR conversion and mean subtraction.

            We cache four independently augmented versions per training image by
            default. Each version draws a crop, zoom, rotation, horizontal flip,
            contrast adjustment, and translation. Every training epoch samples one
            cached version per image. Cached views can recur across epochs. Clean
            training, validation, and test features have separate caches.
        """),
        code("""
            # Run the existing RGB loader and augmentation on one training example.
            # Keep the course image itself out of the submission file.
            example = manifest["train"][0]
            from scene_project.data import resolve_image_path

            try:
                resolve_image_path(DATA_DIR, example["path"])
            except FileNotFoundError:
                print("Set DATA_DIR to the extracted course dataset to rerun the augmentation check.")
            else:
                import numpy as np
                from scene_project.models import dataset

                sample = [example]
                seed = manifest["seed"]
                clean, one_hot = next(iter(dataset(sample, DATA_DIR, "efficientnetb0", 1, seed)))
                original = clean[0].numpy()
                print("Computed here: image shape", tuple(original.shape),
                      "and one-hot label", one_hot[0].numpy().astype(int).tolist())
                rows = []
                for version in range(4):
                    batch = dataset(sample, DATA_DIR, "efficientnetb0", 1, seed,
                                    augment=True, epoch=version + 1, shuffle=False)
                    pixels = next(iter(batch))[0][0].numpy()
                    rows.append((version + 1, f"{np.abs(pixels - original).mean():.2f}"))
                show_table(["Augmented view", "Mean absolute RGB change"], rows)

        """),
        markdown("""
            ## 1(c)(iii) Classifier and 1(c)(iv) training

            The head applies ReLU, batch normalization, and 20% dropout before its
            single trainable seven-unit Dense layer. The Dense kernel uses L2
            regularization. Softmax gives class probabilities. Adam minimizes
            categorical cross-entropy on one-hot labels.

            Training restores the checkpoint with the lowest validation classification
            error (1 − accuracy), keeping the earlier epoch in a tie. Early stopping
            can take effect after 20 epochs. The official test set is evaluated
            after checkpoint selection. The plots below come from the saved epoch
            histories, with classification error and loss on separate axes.
        """),
        code("""
            from tensorflow import keras
            from scene_project.models import make_head

            # Build the same classifier used by the training code, without fitting it.
            feature_width = {
                "resnet50": 2048, "efficientnetb0": 1280, "vgg16": 4096, "resnet101": 2048
            }
            heads = []
            for name in MODELS:
                features = keras.Input((feature_width[name],))
                head = make_head(features, features, f"{name}_submission_head", manifest["seed"])
                dense_layers = [layer for layer in head.layers
                                if isinstance(layer, keras.layers.Dense) and layer.trainable]
                assert len(dense_layers) == 1 and dense_layers[0].units == 7
                heads.append((name, feature_width[name], len(dense_layers), dense_layers[0].units))
            print("Computed here: classifier checks using the project model builder.")
            show_table(["Model", "Features", "Trainable Dense layers", "Output units"], heads)
        """),
        code("""
            results = {name: read_json(RUNS / "full" / name / "results.json") for name in MODELS}
            checked = []
            for name, result in results.items():
                assert result["epochs_completed"] >= 20 and not result["smoke"]
                assert result["class_to_index"] == mapping
                assert set(SPLITS) == set(result["metrics"])
                run = RUNS / "full" / name
                if all((run / f"{split}_predictions.npz").is_file() for split in SPLITS):
                    from scene_project.cached_report import verify_run

                    verify_run(run, manifest, official_test)
                    checked.append(name)
            print("Recomputed from saved probability archives:", ", ".join(checked) or "none available")
            print("All metrics below use the completed formal runs.")
            show_table(["Model", "Epochs", "Selected", "Extract (min)", "Fit (s/epoch)", "Cache (MiB)"], [
                (name, result["epochs_completed"], result["best_epoch"],
                 f"{result['extraction_seconds']/60:.1f}",
                 f"{result['training_seconds']/result['epochs_completed']:.2f}",
                 f"{result['cache_bytes']/2**20:.1f}")
                for name, result in results.items()
            ])
        """),
        *[
            code(f'''
                display(Markdown("### {{}}".format("{model}")))
                display(Image(filename=str(RUNS / "full" / "{model}" / "learning_curves.png")))
            ''')
            for model in FINAL_MODELS
        ],
        markdown("""
            ## 1(c)(v) Multiclass evaluation

            Macro precision, recall, and F1 use the predicted class. Macro
            one-vs-rest ROC-AUC uses the seven softmax probabilities. The evaluation
            uses clean images for all three splits. Exact duplicate images and
            conflicting labels limit how broadly we can interpret the scores.
        """),
        code("""
            show_table(["Model", "Split", "Images", "Precision", "Recall", "F1", "OVR ROC-AUC"], [
                (name, split, result["metrics"][split]["n"],
                 *(f"{result['metrics'][split][key]:.4f}" for key in METRICS))
                for name, result in results.items() for split in SPLITS
            ])
        """),
        code("""
            bootstrap = read_json(RUNS / "paired_bootstrap.json")
            print("Paired test resamples:", bootstrap["repetitions"])
            show_table(["Leader", "Comparison", "Macro-F1 gap", "95% low", "95% high"], [
                (leader, other, f"{gap:.4f}", f"{low:.4f}", f"{high:.4f}")
                for leader, other, gap, low, high in bootstrap["differences"]
            ])
            leader = max(MODELS, key=lambda name: results[name]["metrics"]["test"]["f1_macro"])
            print(f"Highest test macro-F1: {leader} ({results[leader]['metrics']['test']['f1_macro']:.4f}).")
            if any(low <= 0 for _, _, _, low, _ in bootstrap["differences"]):
                print("At least one interval includes zero. The results leave the overall winner uncertain.")
            else:
                print("All reported intervals favor this run's leader. They are descriptive and use one training seed.")
            display(Image(filename=str(RUNS / "test_confusion_matrices.png")))
        """),
        markdown("""
            ## Sources

            The supplied *Final Project.pdf* sets the requirements. The reference
            notebook suggested the idea of caching frozen features. This notebook
            uses this project’s implementation and independently produced results.
            AI assistance was used in implementation and testing.
        """),
    ]
    return new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )


def validate_execution(book):
    code_cells = [cell for cell in book.cells if cell.cell_type == "code"]
    if any(cell.execution_count is None or not cell.outputs for cell in code_cells):
        raise ValueError("A code cell is missing executed outputs")
    outputs = [output for cell in code_cells for output in cell.outputs]
    if any(output.output_type == "error" for output in outputs):
        raise ValueError("The notebook contains an execution error")
    if sum("image/png" in output.get("data", {}) for output in outputs) != 5:
        raise ValueError("Expected four learning curves and confusion matrices")
    serialized = nbformat.writes(book)
    if any(path in serialized for path in ("/Users/", "/Volumes/", "/private/var/")):
        raise ValueError("Machine-specific path in notebook")


def execute_notebook(book):
    with TemporaryDirectory() as folder:
        spec = Path(folder) / "kernels" / "dsci552-submission"
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [
                        sys.executable,
                        "-m",
                        "ipykernel_launcher",
                        "-f",
                        "{connection_file}",
                    ],
                    "display_name": "DSCI 552 notebook build",
                    "language": "python",
                }
            )
        )
        os.environ["JUPYTER_PATH"] = (
            folder + os.pathsep + os.environ.get("JUPYTER_PATH", "")
        )
        NotebookClient(book, kernel_name="dsci552-submission", timeout=1800).execute(
            cwd=str(ROOT)
        )
    book.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return book


def main():
    book = execute_notebook(notebook(verified_inventory()))
    validate_execution(book)
    nbformat.validate(book)
    temporary = DESTINATION.with_suffix(".tmp")
    nbformat.write(book, temporary)
    temporary.replace(DESTINATION)
    print(DESTINATION)


if __name__ == "__main__":
    main()
