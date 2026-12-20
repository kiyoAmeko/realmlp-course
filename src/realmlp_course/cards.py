"""Build machine-readable data cards and optional UCI cross-checks."""

import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import load, source
from .study import CONFIG, read, sha, write

UCI = {
    "car": (
        "19/car+evaluation",
        "1559d51dcf327f4f8c71b711ceed7fd95a382fc8d8e1998667f4f23b82860403",
    ),
    "mfeat": (
        "72/multiple+features",
        "898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd",
    ),
}


def compare_uci(key: str, spec: dict, x: np.ndarray, y: np.ndarray) -> dict:
    """Verify every row and label, including the numeral label shift."""
    suffix, digest = UCI[key]
    url = f"https://archive.ics.uci.edu/static/public/{suffix}.zip"
    file = Path("data/cache") / f"{key}.zip"
    if not file.exists():
        with urllib.request.urlopen(url, timeout=180) as req:
            file.write_bytes(req.read())
    if sha(file) != digest:
        raise ValueError("UCI archive digest mismatch")
    with ZipFile(file) as archive:
        if key == "car":
            frame = pd.read_csv(
                archive.open("car.data"), header=None, dtype=str
            )
            for j, codes in enumerate(spec["codes"]):
                np.testing.assert_array_equal(
                    np.asarray(codes)[x[:, j]], frame[j]
                )
            np.testing.assert_array_equal(
                np.asarray(spec["classes"])[y], frame[6]
            )
        else:
            np.testing.assert_array_equal(
                np.loadtxt(archive.open("mfeat-fac")), x
            )
            np.testing.assert_array_equal(np.arange(2000) // 200, y)
    return dict(
        archive=url,
        sha256=digest,
        features_and_labels_match=True,
        license="CC BY 4.0",
        source="https://archive.ics.uci.edu/dataset/" + suffix,
    )


def cards(download: bool, check_uci: bool, dest: Path) -> None:
    """Write facts, counts and extrema only. No fitted training statistics."""
    for key, meta in read(CONFIG)["data"].items():
        file = source(meta, download)
        x, y = load(meta)
        _, idx, freq = np.unique(
            x, axis=0, return_inverse=True, return_counts=True
        )
        repeats = [
            np.flatnonzero(idx == j).tolist() for j in np.flatnonzero(freq > 1)
        ]
        info = dict(
            task=meta["task"],
            dataset=meta["dataset"],
            version=meta["version"],
            input_sha256=sha(file),
            url=meta["url"],
            checked_utc=datetime.now(UTC).isoformat(),
            rows=len(y),
            features=x.shape[1],
            dtype=str(x.dtype),
            classes=meta["classes"],
            counts=np.bincount(y).tolist(),
            duplicate_groups=repeats,
            missing=int(pd.isna(x).sum()),
            constant_columns=np.flatnonzero(np.ptp(x, axis=0) == 0).tolist(),
            n_invalid=int((~np.isfinite(x)).sum()),
            observed_range=[float(x.min()), float(x.max())],
        )
        if check_uci:
            info["uci"] = compare_uci(key, meta, x, y)
        write(dest / f"{key}.json", info)
        print(key, info["rows"], info["features"], info["counts"])
