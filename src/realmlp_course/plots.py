"""Render result figures offline without CJK fonts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .study import CONFIG, read

COLORS = {"real": "#067B71", "mlp": "#3263A3", "cat": "#C56528"}
MARKS = {"real": "o", "mlp": "s", "cat": "^"}
LINES = {"real": "-", "mlp": "--", "cat": "-."}
NAMES = {"car": "Car Evaluation", "mfeat": "Multiple Features · Factors"}
INK = "#17374B"


def panels(title: str, subtitle: str) -> tuple:
    """Make aligned dataset panels with a descriptive caption."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
    fig.subplots_adjust(
        left=0.085, right=0.975, bottom=0.22, top=0.72, wspace=0.28
    )
    fig.text(0.026, 0.93, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.026, 0.863, subtitle, fontsize=10.5, color="#466278")
    for ax, (_key, label) in zip(axes, NAMES.items(), strict=True):
        ax.set_title(
            label,
            loc="left",
            color=INK,
            fontweight="bold",
            fontsize=12,
            pad=10,
        )
        ax.grid(axis="y", color="#DCE6EB", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#B4C6CF")
        ax.tick_params(length=0, pad=5, labelsize=10, colors=INK)
        ax.set_ylabel("Classification error (%)", color=INK, labelpad=7)
    return fig, axes


def finish(fig: plt.Figure, file: Path, legend: bool = True) -> None:
    """Write a PNG and a scalable PDF with the same page geometry."""
    if legend:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.002),
            ncol=4,
            frameon=False,
            fontsize=10.5,
        )
    for suffix in [".png", ".pdf"]:
        fig.savefig(
            file.with_suffix(suffix),
            dpi=185,
            facecolor="white",
            metadata={"Creator": "realmlp_course"},
        )
    plt.close(fig)


def render(out: Path) -> None:
    """Create publication figures from verified tables only."""
    src = out / "tables"
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    labels = {k: v["label"] for k, v in read(CONFIG)["models"].items()}
    main = pd.read_csv(src / "main.csv")
    names = list(COLORS)
    fig, axes = panels(
        "01   |   Six comparisons against Table D.5",
        "Lower is better. Local bars show one sample SD over 10 "
        "splits. Paper bars show the reported 95% CI half-width.",
    )
    for key, ax in zip(NAMES, axes, strict=True):
        d = main[main.data == key].set_index("model").loc[names]
        x = np.arange(3)
        for offset, field, err, col, marker, lab in [
            (
                -0.095,
                "paper_pct",
                "paper_half95",
                "#7D8E9C",
                "s",
                "Paper · 95% CI",
            ),
            (0.095, "mean", "sd", "#00786D", "o", "Local · SD"),
        ]:
            ax.errorbar(
                x + offset,
                d[field],
                yerr=d[err],
                fmt=marker,
                capsize=5,
                color=col,
                ms=7,
                lw=2,
                label=lab,
            )
        ax.set_xticks(x, [labels[m] for m in names])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    finish(fig, dest / "01_main")
    pairs = pd.read_csv(src / "paired_raw.csv")
    fig, axes = panels(
        "02   |   Is the advantage consistent across splits?",
        "Each point compares the same held-out rows. Above zero "
        "favors RealMLP-TD. The dashed guide marks a tie.",
    )
    for key, ax in zip(NAMES, axes, strict=True):
        ax.axhline(0, color="#687887", lw=1.15, ls="--")
        for model in ["mlp", "cat"]:
            g = pairs[
                (pairs.data == key)
                & (pairs.pct == 100)
                & (pairs.baseline == model)
            ].sort_values("split")
            ax.plot(
                g.split,
                100 * g.delta,
                marker=MARKS[model],
                ls=LINES[model],
                lw=1.8,
                color=COLORS[model],
                label=labels[model] + " minus RealMLP-TD",
            )
        ax.set_xticks(range(10))
        ax.set_xlabel("Split ID")
        ax.set_ylabel("Paired error gap (pp)")
    finish(fig, dest / "02_pairs")
    for mode in ["ablation", "extension"]:
        is_ext = mode == "extension"
        field = "pct" if is_ext else "eps"
        frame = pd.read_csv(src / f"{mode}.csv")
        fig, axes = panels(
            "04   |   Learning curves under reduced data"
            if is_ext
            else "03   |   Label smoothing at fixed learning rate",
            "Mean and one sample SD over the same first three splits. "
            "The validation and test samples stay fixed within each "
            "split.",
        )
        for key, ax in zip(NAMES, axes, strict=True):
            for j, model in enumerate(names if is_ext else ["real"]):
                d = frame[frame.data == key]
                if is_ext:
                    d = d[d.model == model]
                d = d.sort_values(field)
                x = d[field].to_numpy()
                ax.errorbar(
                    x + (j - 1 if is_ext else 0),
                    d["mean"],
                    yerr=d.sd,
                    marker=MARKS[model],
                    lw=2,
                    ls=LINES[model],
                    color=COLORS[model],
                    label=labels[model],
                    capsize=4,
                )
                ax.set_xticks(x)
                ax.set_xlabel(
                    "Available training pool (%)"
                    if is_ext
                    else "Label smoothing"
                )
                ax.margins(x=0.13, y=0.18)
        finish(fig, dest / ("04_fraction" if is_ext else "03_smoothing"))
    resources = pd.read_csv(src / "resources.csv")
    fig, axes = panels(
        "05   |   CPU resource use",
        "Mean over 10 main runs. Fit time excludes import and "
        "prediction. RSS includes libraries and the Python "
        "runtime.",
    )
    for ax, field, title, unit in zip(
        axes,
        ["fit_mean_s", "peak_mean_mib"],
        ["Fit time · log scale", "Peak resident memory"],
        ["Seconds", "MiB"],
        strict=True,
    ):
        ax.set_title(title, loc="left")
        ax.set_ylabel(unit)
        if field == "fit_mean_s":
            ax.set_yscale("log")
        for i, m in enumerate(names):
            d = (
                resources[resources.model == m]
                .set_index("data")
                .loc[list(NAMES)]
            )
            loc = np.arange(2) + (i - 1) * 0.23
            ax.scatter(
                loc,
                d[field],
                color=COLORS[m],
                marker=MARKS[m],
                label=labels[m],
                s=68,
            )
            for xx, yy in zip(loc, d[field], strict=True):
                ax.annotate(
                    f"{yy:.2f}" if field == "fit_mean_s" else f"{yy:.0f}",
                    (xx, yy),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
        ax.set_xticks([0, 1], ["car", "mfeat-factors"])
        ax.set_xlim(-0.51, 1.51)
        ax.margins(y=0.27)
        if field == "peak_mean_mib":
            ax.set_ylim(bottom=0)
    finish(fig, dest / "05_resources")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.1))
    fig.subplots_adjust(
        left=0.08, right=0.975, bottom=0.13, top=0.81, wspace=0.28
    )
    fig.text(
        0.026,
        0.94,
        "06   |   RealMLP-TD confusion matrices",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.026,
        0.886,
        "Counts over 10 test splits. Rows show true classes. "
        "Shading shows the fraction within a row. Samples may "
        "recur.",
        fontsize=10.3,
        color="#466278",
    )
    cm = LinearSegmentedColormap.from_list(
        "teals", ["#F1F6F7", "#78C2BD", "#00695F"]
    )
    for key, ax in zip(NAMES, axes, strict=True):
        table = pd.read_csv(src / f"confusion_{key}_real.csv", index_col=0)
        a = table.to_numpy()
        perc = a / a.sum(axis=1, keepdims=True)
        ax.imshow(perc, cmap=cm, vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(a):
            if v > 0:
                ax.text(
                    j,
                    i,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=9 if key == "mfeat" else 12,
                    color="white" if perc[i, j] > 0.5 else INK,
                )
        ax.set_xticks(range(len(a)), table.columns)
        ax.set_yticks(range(len(a)), table.columns)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(NAMES[key], fontweight="bold", color=INK, pad=9)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    finish(fig, dest / "06_confusion", False)
