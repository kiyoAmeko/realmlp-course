"""Strictly validated OpenML sources and nested training subsets."""

import io
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytabkit.models.torch_utils import seeded_randperm
from pytabkit.models.utils import combine_seeds

from .study import ROOT, Run, sha


def source(meta: dict, download: bool = False) -> Path:
    """Fetch on explicit request only and check the registered bytes."""
    path = ROOT / "data/cache" / f"{meta['dataset']}.arff"
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(meta["url"], timeout=180) as handle:
            tmp.write_bytes(handle.read())
        if sha(tmp) != meta["sha256"]:
            raise ValueError("Download digest mismatch")
        tmp.replace(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run the data command.")
    if sha(path) != meta["sha256"]:
        raise ValueError("Unexpected dataset digest")
    return path


def load(meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Parse fixed ARFF schemas. Reject missing or unexpected duplicate counts."""
    text = source(meta).read_text(encoding="utf-8")
    offset = text.lower().index("@data") + 5
    df = pd.read_csv(
        io.StringIO(text[offset:]), header=None, comment="%", dtype=str
    )
    if df.shape != (meta["n"], 1 + meta["p"]) or df.isna().any().any():
        raise ValueError("Unexpected shape or missing value")
    y = pd.Categorical(
        df.iloc[:, -1], categories=meta["classes"]
    ).codes.astype("int64")
    df = df.iloc[:, :-1]
    if "codes" in meta:
        cols = [
            pd.Categorical(df[j], categories=v).codes
            for j, v in enumerate(meta["codes"])
        ]
        x = np.column_stack(cols).astype("int64")
        if x.min() < 0:
            raise ValueError("Unregistered category")
    else:
        x = df.to_numpy(dtype=np.float32)
    if (
        (y < 0).any()
        or not np.isfinite(x).all()
        or int(df.duplicated().sum()) != meta.get("duplicates", 0)
    ):
        raise ValueError(
            "Unknown label, unexpected duplicate count or nonfinite value"
        )
    return x, y


def partition(x: np.ndarray, y: np.ndarray, run: Run, base: int) -> dict:
    """Replicate the two ceil-based random permutations in PyTabKit.

    Subsets are stratified within the training pool only. Keep the order
    of all retained training rows and never shuffle the two held-out sets.
    """
    n = len(y)
    if not 0 < run.pct <= 100:
        raise ValueError("Invalid fraction")
    device = torch.device("cpu")
    outer = seeded_randperm(n, device, run.split).numpy()
    pool, test = np.split(outer, [math.ceil(n * 0.8)])
    inner_seed = combine_seeds(n, run.split)
    inner = seeded_randperm(len(pool), device, inner_seed).numpy()
    train, val = np.split(pool[inner], [math.ceil(len(pool) * 0.75)])
    swaps = group_duplicates(x, y, [train, val, test])
    sub_seed = base + run.split
    rng = np.random.default_rng(sub_seed)
    mask = np.zeros(len(train), dtype=bool)
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y[train] == c))
        mask[rows[: max(1, round(len(rows) * run.pct / 100))]] = True
    used = train[mask]
    if len(np.unique(y[used])) != len(np.unique(y)):
        raise ValueError("Training class missing")
    return {
        "outer_seed": run.split,
        "swaps": swaps,
        "inner_seed": inner_seed,
        "subset_seed": sub_seed,
        "train": used.tolist(),
        "validation": val.tolist(),
        "test": test.tolist(),
        "unused": train[~mask].tolist(),
    }


def group_duplicates(
    x: np.ndarray, y: np.ndarray, parts: list[np.ndarray]
) -> list:
    """Co-locate identical vectors using deterministic same-class swaps."""
    _, groups, counts = np.unique(
        x, axis=0, return_inverse=True, return_counts=True
    )
    swaps = []
    for g in np.flatnonzero(counts > 1):
        ids = np.flatnonzero(groups == g)
        if len(np.unique(y[ids])) != 1:
            raise ValueError("Identical inputs have conflicting labels")
        dest = next(part for part in parts if ids[0] in part)
        for row in ids[1:]:
            if row in dest:
                continue
            src = next(part for part in parts if row in part)
            i = np.flatnonzero(src == row)[0]
            j = np.flatnonzero(
                (counts[groups[dest]] == 1) & (y[dest] == y[row])
            )[0]
            swaps.append([int(row), int(dest[j])])
            src[i], dest[j] = dest[j], src[i]
    return swaps
