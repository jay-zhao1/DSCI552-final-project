# DSCI 552: seven-class scene classification

This project compares four frozen ImageNet backbones on seven scene classes. The final experiments used 12,828 training images and 3,206 validation images from the course training set, plus the separate 3,400-image official test set. All four models completed 20 epochs.

[Executed notebook](DSCI552_Final_Project.ipynb) · [Final report](artifacts_cached/final_report.pdf) · [Final results and curves](artifacts_cached/full)

## Set `DATA_DIR` in the notebook

Open the notebook in the project checkout. In its first code cell, set `DATA_DIR` to the folder containing the original course data. `PROJECT_DIR` points to the code and results. Adjust it separately only if opening the notebook from outside the checkout.

| Environment | Example |
| --- | --- |
| Local Jupyter | `DATA_DIR = Path("/path/to/course_data")` |
| Google Drive mounted in Colab | `DATA_DIR = Path("/content/drive/MyDrive/DSCI552")` |
| Files extracted or uploaded to the Colab runtime | `DATA_DIR = Path("/content/course_data")` |

Keep the course folder names, class folders and filenames as supplied. Both `seg_train/<class>/...` and `seg_train/seg_train/<class>/...` work, with the corresponding `seg_test` layouts. An outer `Data/` folder is also supported. If the original ZIPs are present instead, preparation extracts their images under `DATA_DIR` and leaves the ZIPs in place. For example, point to the parent folder of `seg_train/{class}.zip` and `seg_test.zip`. The original data is supplied separately.

For local Jupyter, set up the environment and register it as a kernel:

```sh
./scripts/setup.sh
uv pip install --python "${DSCI552_ENV:-$HOME/.venvs/dsci552}/bin/python" -r requirements-notebook.txt
./scripts/python.sh -m ipykernel install --user --name dsci552
```

Select the `dsci552` kernel in Jupyter. In Colab, work from the GitHub checkout and install the project dependencies in the active kernel with `%pip install -r requirements.txt`. Mount Google Drive first if the data is there. The notebook uses the active kernel's Python for both preparation and training.

## Notebook modes

- **Saved results** (`RUN_FROM_SCRATCH = False`, the default). The saved cell outputs show all four models, all three data splits, the learning curves and the confusion matrices. Re-execution checks file digests and recomputes metrics if the local probability archives are present. The data are optional for viewing results. Set `DATA_DIR` to run the live image-loading and augmentation example.
- **Fresh training** (`RUN_FROM_SCRATCH = True`). Set `DATA_DIR` and run all cells. The notebook reads the course data and puts manifests, checkpoints and results in the separate `artifacts_notebook_run/` directory. A CPU run can take several hours. The published results remain in `artifacts_cached/`.

To rebuild the executed notebook from complete local runs with the original probability archives:

```sh
uv pip install --python "${DSCI552_ENV:-$HOME/.venvs/dsci552}/bin/python" -r requirements-notebook.txt
DSCI552_DATA_DIR="/path/to/course_data" ./scripts/python.sh -m scripts.build_submission_notebook
```

## Reproduce the final experiments from the terminal

Run from the project checkout. The same `--data-dir` goes to data preparation, feature extraction, training and evaluation. New manifests store paths relative to that directory. The published manifests and prediction IDs keep their original fingerprints. The loader can resolve those image IDs from a relocated copy of the course folders.

```sh
DATA_DIR="/path/to/course_data"
./scripts/setup.sh
./scripts/python.sh -m scene_project --data-dir "$DATA_DIR" \
  --artifacts artifacts_notebook_run/data_audit prepare
./scripts/python.sh run_cached.py --data-dir "$DATA_DIR" \
  --source artifacts_notebook_run/data_audit --artifacts artifacts_notebook_run \
  --epochs 20 --batch-size 32 --extract-batch 64 --variants 4
./scripts/python.sh -m unittest discover -s tests -v
```

The cached workflow stores four augmented feature vectors per training image. Each epoch samples one version per image. Clean features are stored separately for training, validation and the official test set. The test set is evaluated after checkpoint selection. The selected checkpoint has the lowest validation classification error. Exact duplicate files and conflicting labels are recorded in the audit and discussed in the report.

The handout names ResNet100. The experiments use Keras ResNet101 as the closest standard model. The first run downloads the ImageNet weights through Keras. The runner performs smoke tests before full training and resumes compatible runs from saved cache chunks and checkpoints. For a resume, keep the same manifests and experiment settings.

## Historical image-based experiments

The uncached workflow, `run_experiments.py`, trains directly from images. The local `artifacts/report.html`, related checkpoints and smoke logs record the earlier runtime probe, including ResNet50's 657-second epoch and 7.30% validation error. These are historical outputs. The completed final experiments and report are in `artifacts_cached/`.

I used AI assistance with implementation and testing, as permitted by the instructor.
