"""Plot test bits-per-byte vs gradient steps against the hand-built model."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "runs/cpu-10m.json"))
out = sys.argv[2] if len(sys.argv) > 2 else "chart.png"

steps = [e["step"] for e in run["evals"]]
bpb = [e["bpb"] for e in run["evals"]]
mins = {e["step"]: e["seconds"] / 60 for e in run["evals"]}

INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
ax.plot(steps, bpb, color=BLUE, lw=2.2, marker="o", ms=4, zorder=3)

refs = [(1.54, "hand-built by 200 GPT-Ada agents, 73 h (1.54)", ORANGE, 2.0),
        (1.85, "PPMd (1.85)", INK2, 1.0),
        (2.17, "xz -9e (2.17)", INK2, 1.0),
        (2.82, "gzip -9 (2.82)", INK2, 1.0)]
x_end = steps[-1]
for y, label, c, lw in refs:
    ax.axhline(y, color=c, lw=lw, ls="--" if c != ORANGE else "-", zorder=2)
    ax.text(x_end, y + 0.03, label, ha="right", va="bottom", color=INK if c == ORANGE else INK2, fontsize=11)

cross = run.get("first_step_below_1_54")
if cross is not None:
    ax.annotate(f"gradient descent passes it at step {cross}\n({mins[cross]:.0f} min on a 4-core CPU)",
                xy=(cross, 1.54), xytext=(cross * 0.45, 1.2), color=INK, fontsize=11,
                arrowprops=dict(arrowstyle="->", color=INK, lw=1))

final = run.get("final_test_bpb")
title_tail = f", final {final:.2f} bpb on the full 5 MB" if final else ""
ax.set_title(f"{run['params']/1e6:.0f}M-param byte transformer trained with Muon on enwik8{title_tail}",
             loc="left", color=INK, fontsize=13)
ax.set_xlabel("gradient steps (batch of %d x %d bytes)" % (run["cfg"]["batch"], run["cfg"]["ctx"]), color=INK2)
ax.set_ylabel("bits per byte, last 5 MB of enwik8 (lower is better)", color=INK2)
ax.set_ylim(1.0, 3.2)
ax.set_xlim(0, x_end * 1.01)
ax.grid(axis="y", color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK2)
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
