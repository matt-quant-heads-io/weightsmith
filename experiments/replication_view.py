"""Create an offline view of the trials. The file embeds only measurements."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from .repeat_arc import ROOT
from .repeat_train import ARMS, PAIRS, read


def continuation_curves(path):
    """One point per ten second-phase steps, averaged over all five matched runs."""
    outcomes = {
        k: {m: [[] for _ in range(20)] for m in ("nats", "grad_norm")}
        for k in ("hybrid3", "restart3", "hybrid16", "restart16")
    }
    with path.open() as f:
        for row in csv.DictReader(f):
            arm = row["arm"]
            if arm not in outcomes:
                continue
            for metric, groups in outcomes[arm].items():
                groups[(int(row["step"]) - 1) // 10].append(float(row[metric]))
    if any(len(g) != 10 * len(PAIRS) for arm in outcomes.values() for metric in arm.values() for g in metric):
        raise ValueError("incomplete training histories")
    return {k: {m: [fmean(g) for g in groups] for m, groups in arm.items()} for k, arm in outcomes.items()}


def data(root):
    arc = read(root / "arc/scores.json")
    sudoku = read(root / "sudoku/scores.json")
    students = arc["seeds"]
    measurements = {}
    for split in arc["splits"]:
        measurements[split] = {}
        for arm in ARMS:
            details = [students[str(seed)]["models"][arm]["metrics"][split] for seed in PAIRS]
            measurements[split][arm] = dict(
                shared=[m["accuracy"] for m in details],
                strict=[m["strict_correct"] / m["n"] for m in details],
                loss=[m["nats"] for m in details],
                ties=[m["ties"] / m["n"] for m in details],
            )
    return dict(
        seeds=PAIRS,
        qa=measurements,
        training=continuation_curves(root / "arc/steps.csv"),
        sudoku={
            name: dict(
                n=m["puzzles"],
                exact=m["exact"],
                blank=m["unique_correct"] / m["blanks"],
                failed=m.get("nonfinite"),
                fixed=m.get("fixed"),
            )
            for name, m in sudoku.items()
        },
    )


def render(payload):
    template = Path(__file__).with_name("replication_view.html").read_text()
    blob = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__RESULTS__", blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT.parent)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(data(a.root)))
