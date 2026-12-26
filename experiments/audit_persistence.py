"""Rebuild the protected values from the frozen program and compare with a final inference checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from .circuits import install
from .induction import digest, setup
from .persistence import ARMS, configuration, restore
from .protection import WeightLocks


def audit(data, root, seed, arm):
    path = root / str(seed) / arm
    saved, sha = restore(data, path, "cpu")
    if sum(p.numel() for p in saved.net.parameters()) != 50_331_648:
        raise ValueError("unexpected parameter count")
    decision = root / "decision.json"
    recipe, regions = configuration(arm, json.loads(decision.read_text()))
    locked = 0
    largest = 0.0
    changed = 0
    if regions:
        original, _ = setup(data, seed, "cpu")
        install(original, recipe)
        initial = WeightLocks(original, regions)
        final = WeightLocks(saved, regions)
        locked = initial.size
        for (_, _, v, _), (_, _, w, _) in zip(initial.parts, final.parts, strict=True):
            largest = max(largest, (v - w).abs().max().item())
            changed += int((v != w).sum())
        if not largest <= 2e-6:
            raise ValueError(f"unexpected deviation in reconstructed protected values {largest}")
    return dict(
        seed=seed,
        arm=arm,
        checkpoint=sha,
        decision=digest(decision),
        protected=locked,
        changed=changed,
        max_abs=largest,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    args = p.parse_args()
    torch.set_num_threads(2)
    rows = []
    for seed in range(3):
        for arm in ARMS:
            row = audit(args.data, args.out, seed, arm)
            print(seed, arm, row["protected"], row["changed"], row["max_abs"], flush=True)
            rows.append(row)
    (args.out / "audit.json").write_text(json.dumps(rows, indent=2) + "\n")
