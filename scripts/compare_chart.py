"""Gradient descent vs an agent programming weights by hand, on one chart (x = wall-clock minutes)."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

gd = json.load(open("baseline/runs/cpu-10m.json"))
hist = [json.loads(l) for l in open(sys.argv[1] + "/history.jsonl")]
agent_test = float(sys.argv[2])
out = sys.argv[3]

INK, INK2, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
fig, ax = plt.subplots(figsize=(10, 5.8), dpi=200)

gx = [e["seconds"] / 60 for e in gd["evals"]][1:]
gy = [e["bpb"] for e in gd["evals"]][1:]
ax.plot(gx, gy, color=BLUE, lw=2.2, zorder=3)
ax.text(gx[-1] + 2, gy[-1] + 0.02, f"gradient descent (Muon)\n{gd['params']/1e6:.1f}M params, 1,200 steps\ntest: {gd['final_test_bpb']:.2f}",
        color=INK, fontsize=10.5, va="bottom")

t0 = hist[0]["time"]
ax_x, ax_y = [], []
for h in hist[1:]:
    ax_x.append((h["time"] - t0) / 60)
    ax_y.append(h["dev_bpb"])
best = []
b = 8.0
for y in ax_y:
    b = min(b, y)
    best.append(b)
ax.step(ax_x, best, where="post", color=ORANGE, lw=2.2, zorder=3)
ax.scatter(ax_x, ax_y, color=ORANGE, s=16, zorder=4)
ax.text(ax_x[-1] + 2, best[-1] + 0.04, f"Sonnet 5.6 writing every weight\n11.0M params, {len(hist)-1} kept programs, $3 of API\ntest: {agent_test:.2f}",
        color=INK, fontsize=10.5, va="bottom")

for y, label in [(2.82, "gzip -9 2.82"), (2.17, "xz -9e 2.17"), (1.85, "PPMd 1.85"),
                 (1.54, "Loch Ericht 1.54 (200 agents, 73 h, 100M)")]:
    ax.axhline(y, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.text(1, y + 0.03, label, color=INK2, fontsize=9.5)

ax.set_title("Same-size byte transformer on enwik8: training vs hand-programming", loc="left", color=INK, fontsize=13)
ax.set_xlabel("wall-clock minutes on a 4-core CPU", color=INK2)
ax.set_ylabel("bits per byte (lower is better)", color=INK2)
ax.set_ylim(1.3, 5.5)
ax.set_xlim(0, 160)
ax.grid(axis="y", color=GRID, lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GRID)
ax.tick_params(colors=INK2)
fig.text(0.01, 0.01, "Curves: GD on 256 KB of test, agent on 128 KB of dev. 'test' = full last 5 MB, 512-byte chunks. Agent and GD shared the same CPU.",
         color=INK2, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out)
print("wrote", out)
