"""Command-line interface. Invoke from the project root."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .study import CONFIG, design, read


def parser() -> argparse.ArgumentParser:
    """Expose subcommands and defaults in both CLI and module help."""
    root = argparse.ArgumentParser(description="RealMLP D.5 replication")
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "data", help="Verify the ARFF files or download missing inputs"
    )
    p.add_argument("--download", action="store_true")
    p.add_argument(
        "--uci",
        action="store_true",
        help="Also download and compare UCI archives",
    )
    p.add_argument("--cards", type=Path, default=Path("work/cards"))
    sub.add_parser("plan", help="Print all registered runs as JSON")
    for name in ["train", "audit", "evaluate", "report", "plot"]:
        p = sub.add_parser(name)
        p.add_argument(
            "--out",
            type=Path,
            default=Path("work/study") if name == "train" else Path("results"),
        )
        if name in ["train", "audit", "evaluate"]:
            p.add_argument(
                "--phase",
                default="E0" if name == "train" else "all",
                help="E0, E1, E2, E3, E5, D1 or all. E4 is logged automatically.",
            )
            p.add_argument("--data", choices=["car", "mfeat"])
            p.add_argument("--model", choices=["real", "mlp", "cat"])
            p.add_argument("--split", type=int)
            p.add_argument(
                "--id", help="Exact run ID. Overrides the phase filter."
            )
        if name == "train":
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--save-all", action="store_true")
        if name == "evaluate":
            p.add_argument(
                "--trust-local",
                action="store_true",
                help="Only for personally verified checkpoints. Loading pickle may execute code.",
            )
    return root


def main() -> None:
    """Run one workflow stage. Never tune against the test set."""
    args = parser().parse_args()
    if not CONFIG.is_file():
        raise SystemExit("Run from the project root with configs/study.json")
    tasks = design(read(CONFIG))
    if args.command == "plan":
        print(
            json.dumps([dict(id=r.name, **asdict(r)) for r in tasks], indent=2)
        )
        return
    if args.command == "data":
        from .cards import cards

        cards(args.download, args.uci, args.cards)
        return
    if args.command in ["report", "plot"]:
        if args.command == "report":
            from .summary import aggregate

            aggregate(args.out)
        from .plots import render

        render(args.out)
        return
    selected = [
        r
        for r in tasks
        if (
            r.name == args.id
            if args.id
            else args.phase == "all" or r.phase in args.phase.split(",")
        )
        and (not args.data or r.data == args.data)
        and (not args.model or r.model == args.model)
        and (args.split is None or r.split == args.split)
    ]
    if not selected:
        raise SystemExit("No matching run")
    if args.command == "train":
        from .batch import launch

        if not 1 <= args.workers <= 32:
            raise SystemExit("Choose 1 to 32 workers")
        if args.out.resolve().is_relative_to(Path("results").resolve()):
            raise SystemExit("Use a separate directory, e.g. work/study")
        launch(selected, args.out, args.workers, args.save_all)
    elif args.command == "audit":
        from .audit import audit

        frame = audit(args.out, selected)
        print(
            "Verified paired rows, probabilities, scores, hashes and splits:",
            len(frame),
        )
        print(frame.groupby("phase").size())
    elif args.command == "evaluate":
        from .audit import replay

        if not args.trust_local:
            raise SystemExit(
                "Read the checkpoint warning in README before using --trust-local"
            )
        if not args.id:
            selected = [
                r for r in selected if r.phase in ("E1", "E2") and r.split == 0
            ]
        if not selected:
            raise SystemExit("Specify a checkpoint by ID")
        print(json.dumps([replay(args.out, r) for r in selected], indent=2))


if __name__ == "__main__":
    main()
