"""Run the four independent cached experiments and resume a failed worker."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

MODELS = ("efficientnetb0", "resnet50", "resnet101", "vgg16")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--extract-batch", type=int, default=64)
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--artifacts", default="artifacts_cached")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("."), help="Course dataset directory"
    )
    parser.add_argument(
        "--source",
        default="artifacts",
        help="Directory with the prepared data manifests",
    )
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    logs = Path(args.artifacts) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if not args.smoke_only and args.epochs < 20:
        parser.error("Formal experiments require at least 20 epochs")

    def run(model, epochs, smoke):
        command = [
            sys.executable,
            "-m",
            "scene_project.cached",
            "--data-dir",
            str(args.data_dir.resolve()),
            "--model",
            model,
            "--epochs",
            str(epochs),
            "--artifacts",
            args.artifacts,
            "--source",
            args.source,
            "--variants",
            str(args.variants),
            "--extract-batch",
            str(args.extract_batch),
            "--batch-size",
            str(args.batch_size),
        ]
        if smoke:
            command.append("--smoke")
        log = logs / f"{'smoke' if smoke else 'full'}_{model}.log"
        for attempt in range(1, 4):
            started = time.perf_counter()
            print(
                f"{model}, {'smoke' if smoke else 'formal'}, target {epochs}, attempt {attempt}: {log}",
                flush=True,
            )
            with log.open("a") as stream:
                status = subprocess.run(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2"},
                ).returncode
            print(
                f"{model}: exit {status}, wall time {time.perf_counter() - started:.2f}s",
                flush=True,
            )
            if status == 0:
                return True
            time.sleep(3)
        return False

    smoke_ok = [
        model for model in MODELS if run(model, 2, True) and run(model, 3, True)
    ]
    if args.smoke_only:
        return int(len(smoke_ok) != len(MODELS))
    # Continue independent successful backbones even if one exhausts its retries.
    success = [model for model in smoke_ok if run(model, args.epochs, False)]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scene_project.cached_report",
            "--artifacts",
            args.artifacts,
            "--source",
            args.source,
        ],
        check=True,
    )
    return int(len(success) != len(MODELS))


if __name__ == "__main__":
    raise SystemExit(main())
