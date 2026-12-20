"""Paired comparisons with explicit denominators and uncertainty."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .audit import audit, locate, verify
from .data import load
from .study import CONFIG, design, read, write


def describe(values: pd.Series) -> dict:
    """Summarize fractions, reporting differences in percentage points."""
    a = values.to_numpy(dtype=float) * 100
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Insufficient or non-finite observations")
    sd = a.std(ddof=1)
    width = t.ppf(0.975, len(a) - 1) * sd / np.sqrt(len(a))
    return dict(
        count=len(a),
        mean=a.mean(),
        sd=sd,
        half95=width,
        lo=a.mean() - width,
        hi=a.mean() + width,
    )


def contrasts(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute baseline minus RealMLP for every matched split."""
    idx = ["data", "split", "seed", "pct", "index_sha"]
    wide = main.pivot(index=idx, columns="model", values="error").reset_index()
    if wide.isna().any().any():
        raise ValueError("Missing pair or unmatched training indices")
    paired = []
    for base in ["cat", "mlp"]:
        w = wide[idx].copy()
        w["baseline"] = base
        w["delta"] = wide[base] - wide.real
        paired.append(w)
    full = pd.concat(paired, ignore_index=True)
    rows = []
    for (data, base, pct), g in full.groupby(["data", "baseline", "pct"]):
        d = g.delta
        rows.append(
            dict(
                data=data,
                baseline=base,
                pct=pct,
                **describe(d),
                wins=(d > 0).sum(),
                ties=(d == 0).sum(),
                losses=(d < 0).sum(),
            )
        )
    return full, pd.DataFrame(rows)


def main_cells(main: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Produce Table D.5 comparison, one row per data/model pair."""
    rows = []
    for (data, model), g in main.groupby(["data", "model"]):
        mean, ci = cfg["data"][data]["paper_error"][model]
        stats = describe(g.error)
        d = stats["mean"] - mean * 100
        rows.append(
            dict(
                data=data,
                model=model,
                paper_pct=100 * mean,
                paper_half95=100 * ci,
                **stats,
                signed_pp=d,
                absolute_pp=abs(d),
                relative_pct=d / mean if mean else None,
                accuracy_pct=100 * g.accuracy.mean(),
                macro_f1_pct=100 * g.macro_f1.mean(),
                f1_sd_pp=100 * g.macro_f1.std(),
                mistakes=g.wrong.sum(),
                n_test=g.n.sum(),
                best_split=g.loc[g.error.idxmin(), "split"],
                min_pct=100 * g.error.min(),
                max_pct=100 * g.error.max(),
                mean_selected=g.selected.mean(),
            )
        )
    return pd.DataFrame(rows)


def save_table(folder: Path, name: str, df: pd.DataFrame) -> None:
    """Export a flat UTF-8 table with no display rounding."""
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")


def aggregate(out: Path) -> None:
    """Generate all publication tables from checked per-run artifacts."""
    cfg = read(CONFIG)
    data = audit(out)
    dst = out / "tables"
    dst.mkdir(exist_ok=True)
    save_table(dst, "run_index", data)
    main = data[data.phase.isin(["E1", "E2"])]
    save_table(dst, "main", main_cells(main, cfg))
    pair, paired = contrasts(pd.concat([main, data[data.phase == "E5"]]))
    save_table(dst, "paired_raw", pair)
    save_table(dst, "paired_main", paired[paired.pct == 100])
    n = cfg["analysis_splits"]
    shared = main[main.split < n]
    ext = pd.concat([shared, data[data.phase == "E5"]])
    ep, stats = contrasts(ext)
    save_table(dst, "extension_gaps", stats)
    for name, frame, keys in [
        ("extension", ext, ["data", "model", "pct"]),
        (
            "ablation",
            pd.concat(
                [shared[shared.model == "real"], data[data.phase == "E3"]]
            ),
            ["data", "eps"],
        ),
    ]:
        rows = []
        for group, g in frame.groupby(keys):
            row = dict(zip(keys, group, strict=True))
            row.update(
                describe(g.error),
                fit_s=g.fit_s.mean(),
                peak_mib=g.peak_mib.mean(),
                f1_pct=g.macro_f1.mean() * 100,
                train_n=g.n_train.mean(),
            )
            rows.append(row)
        save_table(dst, name, pd.DataFrame(rows))
    differences = []
    for dataset in cfg["data"]:
        sample = ep[(ep.data == dataset) & (ep.baseline == "cat")].pivot(
            index="split", columns="pct", values="delta"
        )
        a = pd.concat(
            [shared[shared.model == "real"], data[data.phase == "E3"]]
        )
        smooth = a[a.data == dataset].pivot(
            index="split", columns="eps", values="error"
        )
        for contrast, vec in [
            ("E5_d25_minus_d100", sample[25] - sample[100]),
            ("E3_e10_minus_e00", smooth[0.1] - smooth[0]),
            ("E3_e05_minus_e00", smooth[0.05] - smooth[0]),
        ]:
            differences.append(
                dict(
                    data=dataset,
                    contrast=contrast,
                    **describe(vec),
                    **{f"split_{i}_pp": 100 * v for i, v in vec.items()},
                )
            )
    save_table(dst, "hypotheses", pd.DataFrame(differences))
    usage = (
        main.groupby(["data", "model"])
        .agg(
            fit_mean_s=("fit_s", "mean"),
            fit_sd_s=("fit_s", "std"),
            fit_median_s=("fit_s", "median"),
            predict_s=("predict_s", "mean"),
            peak_mean_mib=("peak_mib", "mean"),
            peak_max_mib=("peak_mib", "max"),
            wall_mean_s=("wall_s", "mean"),
            selected_mean=("selected", "mean"),
            steps_mean=("steps", "mean"),
        )
        .reset_index()
    )
    save_table(dst, "resources", usage)
    diag = pd.concat(
        [
            main[
                (main.data == "car")
                & (main.split == 0)
                & (main.model != "cat")
            ],
            data[data.phase == "D1"],
        ]
    )
    save_table(dst, "fixed_split", diag.sort_values(["model", "seed"]))
    classes = []
    for (dataset, model), g in main.groupby(["data", "model"]):
        matrix = sum(
            np.array(read(Path(s) / "metrics.json")["confusion"])
            for s in g.source
        )
        labels = cfg["data"][dataset]["classes"]
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
            dst / f"confusion_{dataset}_{model}.csv"
        )
        for i, label in enumerate(labels):
            classes.append(
                dict(
                    data=dataset,
                    model=model,
                    label=label,
                    support=matrix[i].sum(),
                    missed=matrix[i].sum() - matrix[i, i],
                    recall=matrix[i, i] / matrix[i].sum(),
                )
            )
    save_table(dst, "by_class", pd.DataFrame(classes))
    if (out / "strict").exists():
        rows = []
        meta = cfg["data"]["mfeat"]
        _, y = load(meta)
        for r in design(cfg):
            if r.data == "mfeat" and r.model == "mlp" and r.phase != "E0":
                strict = locate(out, r)
                idx = read(
                    strict
                    / read(strict / "done.json")["attempt"]
                    / "indices.json"
                )
                orig = verify(
                    out / "raw" / r.name, r, idx, y, meta, strict=False
                )
                score = float(data.loc[data.id == r.name, "error"].item())
                rows.append(
                    dict(
                        id=r.name,
                        pct=r.pct,
                        split=r.split,
                        official_pct=100 * orig["error"],
                        strict_pct=100 * score,
                        delta_pp=100 * (score - orig["error"]),
                    )
                )
        save_table(dst, "upstream_sensitivity", pd.DataFrame(rows))
    write(
        dst / "audit.json",
        dict(
            verified=len(data),
            primary=len(main),
            by_phase=data.phase.value_counts().to_dict(),
            original_extra=19 if (out / "strict").exists() else 0,
        ),
    )
