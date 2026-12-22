"""Regenerate figures for an existing output directory."""

import sys
from pathlib import Path

from realmlp_course.plots import render


def main() -> None:
    """Render figures into the given output directory."""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work/rebuild")
    render(out)
    print("Figures written to", out / "figures")


if __name__ == "__main__":
    main()
