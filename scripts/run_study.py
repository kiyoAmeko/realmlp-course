"""Portable runner for all registered tasks, including a smoke gate."""

import sys
from argparse import ArgumentParser
from pathlib import Path
from subprocess import run


def main() -> None:
    """Call the public CLI, stopping on the first failed stage."""
    args = ArgumentParser()
    args.add_argument("--out", type=Path, default=Path("work/study"))
    args.add_argument("--workers", type=int, default=1)
    args.add_argument("--smoke-only", action="store_true")
    opt = args.parse_args()
    prefix = [sys.executable, "-m", "realmlp_course"]
    dest = ["--out", str(opt.out)]
    run([*prefix, "data", "--download"], check=True)
    for phase in ["E0", "E1,E2", "E3,E5,D1"]:
        run(
            [
                *prefix,
                "train",
                "--phase",
                phase,
                "--workers",
                str(opt.workers),
                *dest,
            ],
            check=True,
        )
        run([*prefix, "audit", "--phase", phase, *dest], check=True)
        if opt.smoke_only:
            return
    run([*prefix, "report", *dest], check=True)


if __name__ == "__main__":
    main()
