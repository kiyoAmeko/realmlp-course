"""Verify independent provenance, probabilities, scores and model replay."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, partition
from .metrics import scores
from .study import CONFIG, Run, design, read, sha


def locate(out: Path, r: Run) -> Path:
    """Prefer the preregistered strict variant, regardless of its score."""
    if r.model == "mlp" and r.data == "mfeat" and (out / "strict").is_dir():
        out = out / "strict"
    return out / "raw" / r.name


def receipt(folder: Path) -> tuple[Path, dict]:
    """Check that every original file matches its per-run receipt."""
    rec = read(folder / "done.json")
    if (
        rec["exit_code"]
        or rec["study"] != sha(CONFIG)
        or rec["id"] != folder.name
    ):
        raise ValueError(f"Inconsistent receipt {folder}")
    path = folder / rec["attempt"]
    for f, digest in rec["files"].items():
        if sha(path / f) != digest:
            raise ValueError(f"Changed artifact {path / f}")
    return path, rec


def check_prediction(
    frame: pd.DataFrame, order: list, y: np.ndarray, k: int
) -> dict:
    """Compare row keys, true labels and probability-derived decisions."""
    np.testing.assert_array_equal(frame.row, order)
    np.testing.assert_array_equal(frame.truth, y[order])
    p = frame[[f"p{j}" for j in range(k)]].to_numpy()
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1.000001:
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(p.sum(1), 1, atol=3e-6)
    np.testing.assert_array_equal(p.argmax(1), frame.pred)
    return scores(y[order], frame.pred.to_numpy(), k)


def verify(
    folder: Path,
    r: Run,
    indices: dict,
    y: np.ndarray,
    meta: dict,
    strict: bool = True,
) -> dict:
    """Recompute recorded validation and test metrics. Reject any mismatch."""
    path, rec = receipt(folder)
    cfg = read(path / "config.json")
    if (
        cfg["run"] != asdict(r)
        or cfg["input_sha256"] != meta["sha256"]
        or cfg["indices_sha256"] != sha(path / "indices.json")
        or indices != read(path / "indices.json")
    ):
        raise ValueError(f"Unexpected data/configuration in {r.name}")
    if strict and r.model == "mlp" and r.data == "mfeat":
        if cfg["resolved"].get("fit_scope") != "train":
            raise ValueError("Strict-only numeric baseline required")
    k = len(meta["classes"])
    metrics = read(path / "metrics.json")
    for name, role in [("validation", "validation"), ("predictions", "test")]:
        frame = pd.read_csv(path / f"{name}.csv")
        s = check_prediction(frame, indices[role], y, k)
        if role == "validation":
            np.testing.assert_allclose(s["error"], metrics["val_error"])
        else:
            for field, v in s.items():
                np.testing.assert_allclose(v, metrics[field])
    main = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    return dict(
        id=r.name,
        **asdict(r),
        **main,
        n_train=len(indices["train"]),
        n_val=len(indices["validation"]),
        swaps=len(indices["swaps"]),
        peak_mib=rec["peak_mib"],
        wall_s=rec["wall_s"],
        source=str(path),
        index_sha=cfg["indices_sha256"],
        seed_internal=cfg["sub_seed"],
    )


def audit(out: Path, runs: list[Run] | None = None) -> pd.DataFrame:
    """Validate complete predeclared runs and reconstruct splits from inputs."""
    cfg = read(CONFIG)
    arrays = {key: load(spec) for key, spec in cfg["data"].items()}
    rows = []
    cache = {}
    for r in design(cfg) if runs is None else runs:
        key = (r.data, r.split, r.pct)
        x, y = arrays[r.data]
        if key not in cache:
            cache[key] = partition(x, y, r, cfg["subsample_seed"])
        rows.append(
            verify(locate(out, r), r, cache[key], y, cfg["data"][r.data])
        )
    return pd.DataFrame(rows)


def replay(out: Path, job: Run) -> dict:
    """Reload a trusted checkpoint, comparing its full test distribution."""
    import cloudpickle
    import torch

    torch.set_num_threads(1)
    cfg = read(CONFIG)
    d = locate(out, job)
    path, rec = receipt(d)
    if "model.pkl" not in rec["files"]:
        raise FileNotFoundError("Use a split-0 main fit or --save-all")
    x, y = load(cfg["data"][job.data])
    t = read(path / "indices.json")["test"]
    model = cloudpickle.loads((path / "model.pkl").read_bytes())
    pred = model.predict_proba(x[t])
    old = pd.read_csv(path / "predictions.csv")
    ref = old[[f"p{i}" for i in range(pred.shape[1])]].to_numpy()
    np.testing.assert_allclose(pred, ref, atol=3e-6)
    np.testing.assert_array_equal(old.pred, pred.argmax(1))
    result = dict(
        id=job.name,
        n=len(t),
        max_abs=float(abs(ref - pred).max()),
        error=float(np.mean(pred.argmax(1) != y[t])),
    )
    if job.model == "cat":
        cat = model.alg_interface_.sub_split_interfaces[0].model
        actual = cat.get_all_params()
        result["catboost_effective"] = {
            key: actual.get(key)
            for key in [
                "random_strength",
                "depth",
                "iterations",
                "od_wait",
                "od_type",
                "eval_metric",
                "learning_rate",
            ]
        }
    return result
