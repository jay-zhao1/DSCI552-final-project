# DSCI 552: seven-class scene classification

This project compares four ImageNet backbones on seven scene classes. The original training set contains 16,034 images. The shared split uses 12,828 for training and 3,206 for validation, with a separate 3,400-image official test set.

The cached workflow writes its report and results to `artifacts_cached/`. The original image-based report (`artifacts/report.html`, local output) records the earlier run, including the 657-second ResNet50 epoch and its 7.30% validation error.

## Executed submission notebook

Open [DSCI552_Final_Project.ipynb](DSCI552_Final_Project.ipynb) in the repository root with Jupyter. The saved outputs include results for all four models and all three data splits, the learning curves, and the confusion matrices. The default mode displays the completed runs, checks published file digests, and recomputes metrics if the original probability archives are available locally.

To reproduce the experiments, set `RUN_FROM_SCRATCH = True` in the notebook and run all cells after installing the environment and placing the course images as described below. The notebook writes its data audit and results under `artifacts_notebook_run/`.

To rebuild the executed notebook from complete local runs:

```sh
uv pip install --python "${DSCI552_ENV:-$HOME/.venvs/dsci552}/bin/python" -r requirements-notebook.txt
./scripts/python.sh -m scripts.build_submission_notebook
```

## Cached feature experiments

Run these commands from the repository root. The course data is supplied separately. Put the training ZIPs in `seg_train/` and `seg_test.zip` at the repository root, or use one of the extracted layouts below.

The cached runs use the original split and class mapping. Their checkpoints, features, logs, predictions, and reports live in `artifacts_cached/`. To resume a run, use its original batch sizes and number of augmentation variants.

```sh
./scripts/setup.sh
./scripts/python.sh -m scene_project prepare
./scripts/python.sh run_cached.py --smoke-only
./scripts/python.sh run_cached.py --epochs 20 --batch-size 32 --extract-batch 64 --variants 4
./scripts/python.sh -m scene_project.cached_report
```

Use `--epochs 50` to extend the schedule in the same run. Early stopping monitors validation classification error and can stop after 20 epochs. A new extraction batch size, variant count, or head batch size should use a separate `--artifacts` directory. The runner performs an initial two-epoch smoke test and a one-epoch checkpoint resume for each backbone. It retries worker failures up to three times, keeps completed cache chunks and epoch checkpoints, and continues with independent backbones after a persistent error. After a system restart, run the same command to resume.

Each of four independently seeded image transforms combines random crop, zoom, rotation, horizontal flip, contrast and translation. The frozen backbone computes float32 penultimate features. Per epoch, a deterministic random stream selects one of the four variants for each image and shuffles the training rows. Four variants limit diversity relative to the image workflow's fresh online transforms. Clean validation and training features have separate files. Only the final evaluation stage reads official test images and extracts their clean features.

Cache compatibility includes hashes of the audited input files, split manifest, Keras backbone graph, actual loaded frozen tensors, preprocessing and augmentation implementation, variant count, seed, device and TensorFlow/Keras versions. The extractor validates stored shape, dtype, position, identity, and finite values, then rewrites corrupt chunks. Each chunk is written to a temporary file and renamed after a complete flush. Resumes can reuse verified chunks safely. The source test manifest fingerprint participates only in identity for the test cache.

The cached PDF uses clean split predictions to verify each reported metric. The final PDF includes both error and loss curves, test confusion matrices and 95% paired bootstrap intervals for macro-F1 differences. It is generated as `artifacts_cached/final_report.pdf` when all 12 formal metric rows are available and verified. The same step writes `final_cached_submission.zip` with the PDF, formal results, learning curves, timing metadata and comparison artifacts. During execution, `progress_report.pdf` shows the saved status. Per-model `results.json` stores extraction, training, evaluation, and invocation times. `cache_stats.json` records stored bytes and extraction timings by split and variant. `artifacts_cached/logs/runner.log` records worker wall time including retries.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required for these commands. The supplied external drive produced AppleDouble copy errors when creating a virtual environment on it; the setup script uses local storage (`~/.venvs/dsci552`). Set `DSCI552_ENV` to override that location. No environment or weight downloads are included in the source submission.

```sh
# Run from the repository root.
./scripts/setup.sh
./scripts/python.sh -m scene_project prepare
./scripts/python.sh -m unittest discover -s tests -v
./scripts/python.sh run_experiments.py --smoke
./scripts/python.sh -m scripts.verify_artifacts --reload-checkpoints
```

`requirements.txt` pins direct dependencies; `requirements-lock.txt` records the exact installed environment. The first model build downloads the original ImageNet weights into `~/.keras/models`. A download failure is an error, never a fallback to random weights.

## Full runs and resume

The command below continues the existing complete-dataset runs using their saved **batch size 32**. The assignment default remains 5; 32 was chosen for the CPU execution probes. Omit the execution budget to continue toward the planned 50 epochs, with early stopping permitted only after at least 20 epochs. A repeated identical command resumes automatically. Do not run two writers for the same model at once.

```sh
./scripts/python.sh run_experiments.py --epochs 50 --batch-size 32
./scripts/python.sh -m scene_project report
```

For a fresh default-batch experiment, use a separate artifact directory so existing configurations and results are preserved:

```sh
./scripts/python.sh -m scene_project --artifacts artifacts_batch5 prepare
./scripts/python.sh run_experiments.py --artifacts artifacts_batch5 --epochs 50 --batch-size 5
```

For one model:

```sh
./scripts/python.sh -m scene_project train --model resnet50 --epochs 50 --batch-size 32
```

The handout names **ResNet100**; no course clarification was supplied. **ResNet101 is an explicit assumption.** Change `--deep-resnet resnet152` in the runner or `--model resnet152` for an available Keras alternative. If the instructor specifies a custom ResNet100, add its constructor in `scene_project/models.py` and update the CLI choices. Original penultimate features are `avg_pool` (2048) for both ResNets, `top_dropout` (1280, inference mode) for EfficientNetB0, and `fc2` (4096) for VGG16. The head contains just one trainable Dense layer; ReLU, batch normalization and dropout act on the features before seven logits and softmax.

## Data and official test evaluation

`prepare` accepts the supplied `seg_train/{class}.zip` archives and `seg_test.zip`, or already extracted class folders in `seg_train`, `Data/seg_train`, or `Data/seg_train/seg_train` (and corresponding test paths). Each root-level training ZIP is placed under its own class directory. It ignores hidden metadata, decodes every image to RGB for a readability check, records hashes and dimensions, reports duplicates, and writes a seeded per-class 80/20 split. The mapping is buildings=0, desert=1, forest=2, glacier=3, mountain=4, sea=5, street=6.

`split_manifest.json` is reused unchanged unless `--refresh` is explicitly passed. Changed training content or seeds fail validation. Do not refresh a split while resuming an experiment. The separate test manifest can be refreshed by an ordinary `prepare` without changing the training split. Test data never becomes a training holdout. Missing classes, unreadable test images or extraction failures leave official test evaluation pending and do not prevent training.

After the official labeled test data is available, or to re-evaluate completed full runs:

```sh
./scripts/python.sh -m scene_project prepare
for model in resnet50 efficientnetb0 vgg16 resnet101; do
  ./scripts/python.sh -m scene_project evaluate --model "$model" --batch-size 32
done
./scripts/python.sh -m scene_project report
```

Evaluation refuses checkpoints with fewer than 20 completed full-data epochs. Test metrics remain pending until then. All final split evaluations restore the checkpoint selected by **minimum validation classification error**, not loss. Evaluation of the training split disables augmentation. Macro Precision, Recall and F1 use predicted classes; macro OVR ROC-AUC uses the seven softmax columns. Undefined AUC is recorded as null rather than fabricated.

## Saved outputs

- `artifacts/data_audit.json`, `split_manifest.json`, `test_manifest.json`, `class_to_index.json`: counts, readability, hashes and shared partitions.
- `artifacts/{smoke,full}/{model}/model_metadata.json`: verified feature layer/shape, frozen and trainable parameter counts.
- `history.csv`, `state.json`, `learning_curves.png`: actual epoch losses, accuracies, classification errors, elapsed fit time and curves.
- `checkpoints/latest-epoch-*.keras`: latest model with optimizer state; `best-epoch-*.weights.h5`: earliest checkpoint with the best validation accuracy. Both are retained after epoch transactions; older checkpoints are removed to limit storage.
- `results.json`, `{split}_predictions.npz`: final macro metrics, confusion matrices and auditable labels/probability columns. These appear only after final evaluation, not after a budget interruption. Stale results are moved to `results.previous.json` when training advances.
- `smoke_checks.json`: frozen-weight, classifier update, checkpoint reload, preprocessing/augmentation and deterministic-evaluation checks.
- `artifacts/logs/`: preserved stdout/stderr for each run. A failed backbone stops the runner with its actual exit status.
- `artifacts/report.html`: English methods, count table, full-comparison table, smoke results and curves made only from saved runs. Regenerate after new runs.

The optional `--time-budget-seconds` pauses at a completed epoch boundary and preserves a resumable checkpoint. It is a resource interruption, not early stopping; it may stop before 20 epochs and deliberately does not compute final test metrics. The initial ResNet50 CPU probe used a budget of 1 second to obtain one complete epoch (the budget is checked only after an epoch). The multi-model probe was stopped after the CPU runtime review; the other three full experiments remain unrun. All four smoke runs completed three epochs through a separate resume verification. A full experiment still requires continuing to at least 20 epochs.

## Interpretation

Smoke results use only 14 training and 7 validation images and cannot rank models. Exact duplicate hashes across the prescribed partitions are disclosed in the report as a limitation. The report distinguishes completed experiments from interrupted or unrun ones and makes no claim of a winner without adequate evidence. I used AI assistance with implementation and testing, as permitted by the instructor.
