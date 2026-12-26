"""Evaluate frozen weights on pinned Sudoku-Extreme puzzles. No decisions outside the network."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .circuit_demo import ARTIFACTS
from .looped import run_compact
from .run_lm50 import write
from .sudoku import build, readout_scores
from .sudoku_design import base, install

DEFAULT = ARTIFACTS.parent / "2026-12-26-sudoku" / "decision.json"
TEST_SHA = "a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8"
N = 1024
CAP = 40000


def samples(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TEST_SHA:
            raise ValueError("unexpected test CSV")
    ids = np.r_[
        np.arange(N), np.random.default_rng(740912).choice(422786 - N, size=N, replace=False) + N
    ].tolist()
    wanted = set(ids)
    with path.open() as f:
        lookup = {i: row for i, row in enumerate(csv.DictReader(f)) if i in wanted}
    if len(lookup) != 2 * N or len(set(r["question"] for r in lookup.values())) != 2 * N:
        raise ValueError("invalid or repeated puzzle")
    rows = [lookup[i] for i in ids]
    q, a = [
        torch.tensor([[int(c) for c in r[key].replace(".", "0")] for r in rows])
        for key in ("question", "answer")
    ]
    if not valid(a).all() or ((q != 0) & (q != a)).any():
        raise ValueError("invalid Sudoku reference")
    return ids, q, a


def valid(digits):
    grid = digits.reshape(-1, 9, 9)
    boxes = grid.reshape(-1, 3, 3, 3, 3).transpose(2, 3).reshape(-1, 9, 9)
    units = torch.cat([grid, grid.transpose(1, 2), boxes], dim=1)
    return (units.sort(dim=-1).values == torch.arange(1, 10, device=grid.device)).all(-1).all(-1)


def variants(decision):
    old = json.loads((ARTIFACTS / "sudoku" / "decision.json").read_text())["program"]
    result = {"original": (build(old), old["loops"])}
    w = install(base(), decision["source"])
    for mode, col in [("no_branch", 127), ("no_undo", 125)]:
        down = w["L3.down"].copy()
        if np.count_nonzero(down[:, col]) != 1:
            raise ValueError("wrong control weight")
        down[:, col] = 0
        result[mode] = ({**w, "L3.down": down}, CAP)
    result["full"] = (w, CAP)
    return result


def score(q, a, logits, ends, fixed):
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite scores")
    top = logits.topk(2).values
    tie = top[:, :, 0] == top[:, :, 1]
    pred = logits.argmax(-1) + 1
    changed = ((q != 0) & ((pred != q) | tie)).any(1)
    exact = (pred == a).all(1) & ~tie.any(1) & valid(pred) & ~changed & fixed
    record = readout_scores(q, a, logits)
    record.update(
        exact=int(exact.sum()),
        puzzles_with_given_error=int(changed.sum()),
        fixed=int(fixed.sum()),
        median_loops=float(np.median(ends.numpy())),
        p95_loops=float(np.percentile(ends.numpy(), 95, method="higher")),
        max_loops=int(ends.max()),
    )
    return record, exact


def evaluate(data, out, decision, device, batch, arms):
    out.mkdir(parents=True, exist_ok=True)
    bundle = json.loads(decision.read_text())
    if (
        "scaffold_sha256" in bundle
        and hashlib.sha256(Path(__file__).with_name("sudoku_scaffold.py").read_bytes()).hexdigest()
        != bundle["scaffold_sha256"]
    ):
        raise ValueError("scaffold differs from frozen decision")
    if bundle.get("evaluation_loops", CAP) != CAP:
        raise ValueError("wrong evaluation loop budget")
    models = variants(bundle)
    ids, q, a = samples(data / "test.csv")
    for arm in arms:
        w, cap = models[arm]
        results = []
        start = time.monotonic()
        for i, x in enumerate(q.split(batch)):
            values = run_compact(w, x, cap, device=device, interval=8)
            results.append(values)
            print(
                arm,
                i + 1,
                len(q.split(batch)),
                float(values[1].float().mean()),
                int(values[1].max()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
        duration = time.monotonic() - start
        logits, ends, fixed = [torch.cat(v) for v in zip(*results, strict=True)]
        np.savez_compressed(
            out / (arm + ".npz"), logits=logits.numpy(), ends=ends.numpy(), fixed=fixed.numpy()
        )
        summary = dict(
            arm=arm,
            seconds=duration,
            device=device,
            cap=cap,
            slots=sum(v.size for v in w.values()),
            nonzero=sum(int((v != 0).sum()) for v in w.values()),
            program_sha256=hashlib.sha256(decision.read_bytes()).hexdigest(),
            weights_sha256=hashlib.sha256(b"".join(w[k].tobytes() for k in sorted(w))).hexdigest(),
        )
        for label, idx in [("prefix", slice(0, N)), ("fresh", slice(N, None))]:
            summary[label] = score(q[idx], a[idx], logits[idx], ends[idx], fixed[idx])[0]
        write(out / (arm + ".json"), summary)
        print(arm, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decision", type=Path, default=DEFAULT)
    p.add_argument("--data", type=Path, default=Path("data/sudoku"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--arms", nargs="+", default=["original", "no_branch", "no_undo", "full"])
    args = p.parse_args()
    torch.set_num_threads(3)
    evaluate(args.data, args.out, args.decision, args.device, args.batch, args.arms)
