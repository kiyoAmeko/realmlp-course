"""Check the portable SHA-256 manifest without importing ML libraries."""

import argparse
import hashlib
from pathlib import Path


def main() -> None:
    """Fail on missing or changed files, and on out-of-root paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "manifest", type=Path, nargs="?", default=Path("SHA256SUMS")
    )
    path = parser.parse_args().manifest
    root = path.resolve().parent
    entries = path.read_text(encoding="utf-8").splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        target = (root / name).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise SystemExit(f"Invalid or missing file: {name}")
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"Changed file: {name}")
    print("Verified", len(entries), "files")


if __name__ == "__main__":
    main()
