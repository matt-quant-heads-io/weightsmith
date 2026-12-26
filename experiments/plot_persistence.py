"""Plot the measured probe scores and matched English validation losses without any checkpoints."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

COLORS = {
    "A": "#2F4355",
    "K": "#9770B4",
    "P": "#365FC2",
    "S": "#458EAC",
    "L": "#758B26",
    "G": "#A45C83",
    "H": "#007767",
    "U": "#CF5123",
}
NAMES = {
    "A": "Ordinary",
    "K": "Original Kimi",
    "P": "Original protected",
    "S": "One token",
    "L": "Two tokens",
    "G": "One token + gate",
    "H": "Combined protected",
    "U": "Combined unlocked",
}


def plot(root):
    runs = list(json.loads((root / "evidence.json").read_text()).values())

    def series(arm, group, evaluate):
        return np.array([[evaluate(r) for r in s[arm][group]] for s in runs])

    ink, muted = "#132E40", "#445E72"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.titleweight": "bold",
            "axes.titlepad": 16,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.4, 7), gridspec_kw=dict(width_ratios=[1, 1.12]))
    fig.subplots_adjust(left=0.068, right=0.97, wspace=0.24, bottom=0.26, top=0.715)
    fig.text(
        0.04, 0.91, "What survives when the optimizer can’t change the circuit?", fontsize=21, weight="bold"
    )
    fig.text(
        0.04,
        0.85,
        "WeightSmith    /    50.3M parameters    /    FineWeb-Edu    /    Means across three matched seeds",
        fontsize=12,
        color=muted,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="y", color="#DAE4EC", lw=0.9)
    left.set_title("Ambiguous copying at a 32-token gap", loc="left", fontsize=14)
    pts = [r["step"] for r in runs[0]["H"]["probes"]]
    x = np.arange(len(pts))
    for a in "HU":
        for mode in ("intact", "disabled"):
            ys = series(a, "probes", lambda row, mode=mode: row[mode]["ambiguous"]["both_swaps_correct"])
            enabled = mode == "intact"
            label = ("Protected" if a == "H" else "Unlocked") + ("" if enabled else ", head off")
            left.plot(
                x,
                ys.mean(0),
                lw=2.7 if enabled else 1.6,
                ls="-" if enabled else "--",
                color=COLORS[a],
                marker="o" if enabled else "s",
                mfc=COLORS[a] if enabled else "white",
                ms=6 if enabled else 4,
                label=label,
            )
    left.set_xticks(x, [str(i) if i < 1000 else f"{i / 1000:g}k" for i in pts])
    left.set_ylim(-0.02, 1.02)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set_xlim(-0.12, len(pts) - 0.9)
    right.set_title("English validation loss relative to baseline", fontsize=14, loc="left")

    def vals(arm):
        return series(arm, "validation", lambda r: r["nats"])

    steps = [r["step"] for r in runs[0]["A"]["validation"]]
    for a in "HUKP":
        ys = vals(a) - vals("A")
        if a == "H":
            right.fill_between(steps, ys.min(0), ys.max(0), color=COLORS[a], alpha=0.13, lw=0)
        right.plot(steps, ys.mean(0), lw=2.6 if a in "HU" else 1.85, color=COLORS[a], label=NAMES[a])
    right.axhline(0, ls=(0, (4, 3)), color=COLORS["A"], lw=1.2)
    right.set_xticks([0, 1000, 2000, 3000, 4000], ["0", "1k", "2k", "3k", "4k"])
    right.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    right.set_xlim(0, 4000)
    for ax in (left, right):
        ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.125), fontsize=10)
    fig.text(
        0.068,
        0.052,
        "Success requires both swaps to rank correctly. Each tick is a\nscheduled probe. Dashed lines disable the matching head.",
        fontsize=10,
        color=muted,
    )
    fig.text(
        0.53,
        0.052,
        "Nats per token by optimizer update. Lower is better. The band\nspans seeds for the protected two-token matcher with a gate.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(root / "retention.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
