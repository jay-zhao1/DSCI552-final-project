import argparse
from pathlib import Path

from .data import prepare


def main():
    parser = argparse.ArgumentParser(
        description="DSCI 552 frozen ImageNet scene classification"
    )
    parser.add_argument(
        "--data-dir",
        "--root",
        dest="data_dir",
        default=".",
        help="Course dataset directory",
    )
    parser.add_argument("--artifacts", default="artifacts")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--seed", type=int, default=552)
    prep.add_argument("--refresh", action="store_true")
    for name in ["train", "evaluate"]:
        p = sub.add_parser(name)
        p.add_argument(
            "--model",
            choices=["resnet50", "efficientnetb0", "vgg16", "resnet101", "resnet152"],
            required=True,
        )
        p.add_argument("--batch-size", type=int, default=5)
        if name == "train":
            p.add_argument("--epochs", type=int, default=50)
            p.add_argument("--min-epochs", type=int, default=20)
            p.add_argument("--patience", type=int, default=10)
            p.add_argument("--learning-rate", type=float, default=0.001)
            p.add_argument("--l2", type=float, default=0.0001)
            p.add_argument(
                "--time-budget-seconds",
                type=float,
                default=0,
                help="Optional execution budget; pause at completed epoch boundary, without final scoring",
            )
            p.add_argument("--smoke", action="store_true")
            p.add_argument("--no-test", action="store_true")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data_dir, args.artifacts, args.seed, args.refresh)
    elif args.command == "report":
        from .report import generate

        generate(Path(args.artifacts))
    else:
        from .experiment import evaluate_saved, train

        if args.command == "train":
            train(args)
        else:
            evaluate_saved(args)


if __name__ == "__main__":
    main()
