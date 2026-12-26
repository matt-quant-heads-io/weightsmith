"""Plot the published aggregate measurements. Does not require checkpoints or a GPU."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

COLORS = {"A": "#465973", "B": "#8061AC", "C": "#007B77", "D": "#CD572A"}
LABELS = {"A": "Ordinary", "B": "Fixed initializer", "C": "Kimi circuit", "D": "Shuffled edits"}


def plot(folder):
    runs = list(json.loads((folder / "evidence.json").read_text()).values())

    def series(arm, field, fn):
        return np.array([[fn(row) for row in seed[arm][field]] for seed in runs])

    ink = "#142C41"
    grey = "#486277"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.titleweight": "bold",
            "font.size": 11,
            "axes.titlepad": 14,
            "axes.labelcolor": grey,
            "xtick.color": grey,
            "ytick.color": grey,
        }
    )
    fig, (copy, loss) = plt.subplots(1, 2, figsize=(14, 6.3), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=0.064, right=0.973, bottom=0.22, top=0.69, wspace=0.23)
    fig.text(0.04, 0.91, "Can a programmed copy circuit save training tokens?", fontsize=22, weight="bold")
    fig.text(
        0.04,
        0.85,
        "WeightSmith    /    50.3M parameters    /    FineWeb-Edu    /    Mean of three paired seeds",
        color=grey,
        fontsize=12,
    )
    handles = [Line2D([], [], color=COLORS[a], lw=4, label=LABELS[a]) for a in "ABCD"]
    fig.legend(
        handles=handles,
        loc="upper right",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.987, 0.89),
        handlelength=1.4,
        columnspacing=1.4,
        fontsize=10,
    )
    for ax in (copy, loss):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#DFE6EC", linewidth=0.9)
        ax.set_xlabel("Optimizer updates", labelpad=11)
    copy.set_title("Copying across a 32-token gap", loc="left", fontsize=14)
    steps = [p["step"] for p in runs[0]["A"]["probes"]]
    x = np.arange(len(steps))
    for i, a in enumerate("ABCD"):
        score = series(a, "probes", lambda row: row["gap32"]["both_swaps_correct"]).mean(axis=0)
        copy.bar(x + 0.2 * (i - 1.5), score, width=0.18, color=COLORS[a])
    copy.set_xticks(x, [str(n) if n < 1000 else f"{n / 1000:g}k" for n in steps])
    copy.set_ylim(0, 1)
    copy.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    copy.set_xlim(-0.55, len(x) - 0.48)
    loss.set_title("Validation loss relative to ordinary initialization", loc="left", fontsize=14)
    steps = [p["step"] for p in runs[0]["A"]["validation"]]

    def values(arm):
        return series(arm, "validation", lambda row: row["nats"])

    for arm in "BDC":
        delta = values(arm) - values("A")
        color = COLORS[arm]
        if arm == "C":
            loss.fill_between(steps, delta.min(axis=0), delta.max(axis=0), color=color, alpha=0.13, lw=0)
        loss.plot(steps, delta.mean(axis=0), color=color, lw=2.5 if arm == "C" else 1.9)
    loss.axhline(0, ls=(0, (4, 3)), lw=1.3, color=COLORS["A"])
    loss.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    loss.set_xticks([0, 1000, 2000, 3000, 4000], ["0", "1k", "2k", "3k", "4k"])
    loss.set_xlim(0, 4000)
    fig.text(
        0.064,
        0.052,
        "Across 128 pairs, the target must outrank the distractor\nbefore and after swapping their positions.",
        color=grey,
        fontsize=10,
    )
    fig.text(
        0.521,
        0.052,
        "Nats per token above or below the baseline. Lower is better.\nThe band spans the three seeds for Kimi’s circuit.",
        color=grey,
        fontsize=10,
    )
    fig.savefig(folder / "learning.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    plot(ap.parse_args().folder)
