"""Run backbones in separate processes, preserving logs and allowing safe resume."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--smoke-epochs", type=int, default=2)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch-size", type=int, default=5)
parser.add_argument(
    "--time-budget-seconds",
    type=float,
    default=0,
    help="Per-model execution budget; pauses only at epoch boundaries",
)
parser.add_argument(
    "--deep-resnet", choices=["resnet101", "resnet152"], default="resnet101"
)
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument(
    "--data-dir", type=Path, default=Path("."), help="Course dataset directory"
)
args = parser.parse_args()
Path(args.artifacts, "logs").mkdir(parents=True, exist_ok=True)
for model in ["resnet50", "efficientnetb0", "vgg16", args.deep_resnet]:
    cmd = [
        sys.executable,
        "-m",
        "scene_project",
        "--data-dir",
        str(args.data_dir.resolve()),
        "--artifacts",
        args.artifacts,
        "train",
        "--model",
        model,
        "--epochs",
        str(args.smoke_epochs if args.smoke else args.epochs),
        "--batch-size",
        str(args.batch_size),
    ]
    if args.time_budget_seconds:
        cmd.extend(["--time-budget-seconds", str(args.time_budget_seconds)])
    if args.smoke:
        cmd.append("--smoke")
    log = Path(
        args.artifacts, "logs", f"{'smoke' if args.smoke else 'full'}_{model}.log"
    )
    print("Running:", " ".join(cmd), flush=True)
    with log.open("a") as stream:
        status = subprocess.run(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2"},
        ).returncode
    print(f"{model}: exit {status}; log {log}", flush=True)
    if status:
        sys.exit(status)
subprocess.run(
    [sys.executable, "-m", "scene_project", "--artifacts", args.artifacts, "report"],
    check=True,
)
