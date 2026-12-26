"""Verify the two locks and score each fixed LM50, with no service calls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .arc import NO, YES, Questions, item, summary, weight_digest
from .feedback_data import DEV, EXT, ROOT, commitment, heldout
from .feedback_loop import MODES, rounded, save
from .feedback_replay import load, locked
from .induction import digest
from .science_circuits import Pool
from .score_arc import DEFAULT, baselines, bootstrap, checkpoint, rotated


@torch.inference_mode()
def dense(t, q, batch=64):
    """Use regular float32 neural modules without any knowledge of the programmed features.

    The last position can be isolated once all remaining attention outputs
    are zero. All remaining MLPs are pointwise. Padding to the right is causal.
    """
    net = t.net
    end = 1 + max((j for j, b in enumerate(net.blocks) if b.proj.weight.count_nonzero()), default=-1)
    values = torch.empty(len(q.order))
    for k in range(0, len(q.order), batch):
        order = q.order[k : k + batch]
        ids = [q.sequences[i] for i in order]
        n = len(ids[-1])
        x = net.emb(torch.tensor([row + [0] * (n - len(row)) for row in ids]))
        for b in list(net.blocks)[:end]:
            x = b(x)
        x = x[torch.arange(len(ids)), [len(row) - 1 for row in ids]].unsqueeze(1)
        for b in list(net.blocks)[end:]:
            if b.out.weight.count_nonzero():
                x = b(x)
        logits = net.head(F.rms_norm(x[:, 0], (x.size(-1),)))
        values[order] = logits[:, YES] - logits[:, NO]
    if not values.isfinite().all():
        raise ValueError("non-finite score")
    return q.group(values.numpy())


def credits(q, values):
    return np.array([item(v, g)["credit"] for v, g in zip(values, q.gold, strict=True)])


def compare_paths(q, official, fast):
    diff = np.abs(np.concatenate(official) - np.concatenate(fast))
    return dict(
        n=len(diff),
        max_logit_error=float(diff.max()),
        mean_logit_error=float(diff.mean()),
        different_credits=int((credits(q, rounded(official)) != credits(q, rounded(fast))).sum()),
    )


def report(q, results):
    metrics = {}
    points = {}
    for arm, scores in results.items():
        vals = rounded(scores)
        metrics[arm] = summary(q, vals)
        metrics[arm]["unrounded_accuracy"] = summary(q, scores)["accuracy"]
        points[arm] = credits(q, vals)
    pairs = {}
    for arm in MODES:
        for other in points:
            if arm == other or (arm == "control" and other == "feedback"):
                continue
            pairs[arm + "-" + other] = bootstrap(points[arm] - points[other])
    return dict(metrics=metrics, paired=pairs), points


def verify(root):
    locks = {k: locked(root, k) for k in MODES}
    for field in ("initial", "weights", "schedule", "plan", "splits"):
        if locks["feedback"][2][field] != locks["control"][2][field]:
            raise ValueError("unmatched arms")
    source = {k: digest(root / k / "lock.json") for k in MODES}
    expected = json.loads((ROOT / "commitment.json").read_text())
    return source, expected


def score(root, out, dev=DEV, ext=EXT):
    source, expected = verify(root)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "results.json").exists():
        raise FileExistsError("choose a fresh output directory")
    print("Replaying locked programs", flush=True)
    students = {k: load(root, k) for k in MODES}
    previous, meta = checkpoint(DEFAULT.parent, json.loads(DEFAULT.read_text()), "selected", "cpu")
    assert (
        meta["weights"]
        == json.loads((DEFAULT.parent / "scores.json").read_text())["models"]["selected"]["weights"]
    )
    data = heldout(dev, ext)
    if commitment(data) != expected:
        raise ValueError("different evaluation data")
    results = dict(locks=source, previous=meta["weights"], splits={})
    table = []
    tok = students["feedback"][1]
    for name, rows in data.items():
        q = Questions(tok, rows)
        rotation = Questions(tok, rotated(rows))
        values = baselines(q)
        pathchecks = {}
        for arm, t in [("previous", previous)] + [(a, s[0]) for a, s in students.items()]:
            for suffix, questions in [("", q), ("_rotated", rotation)]:
                if arm == "previous" and suffix:
                    continue
                label = arm + suffix
                # Private caches contain choice scores, never answer keys. Resume only
                # when the model and entire committed dataset match.
                path = out / f"{name}_{label}.json"
                tag = dict(weights=weight_digest(t), split=expected["splits"][name]["sha256"], label=label)
                if path.exists():
                    part = json.loads(path.read_text())
                    if part["tag"] != tag:
                        raise ValueError("different cached conditions")
                    values[label] = part["values"]
                else:
                    values[label] = dense(t, questions)
                    save(path, dict(tag=tag, values=values[label]))
                if arm in students:
                    fast = Pool(questions).forward(students[arm][2])
                    pathchecks[label] = compare_paths(questions, values[label], fast)
                print(name, label, round(100 * credits(q, rounded(values[label])).mean(), 3), flush=True)
        rec, pts = report(q, values)
        rec["path_checks"] = pathchecks
        results["splits"][name] = rec
        for i, r in enumerate(rows):
            table.append(dict(split=name, index=r["index"], **{arm: float(v[i]) for arm, v in pts.items()}))
    if source != verify(root)[0]:
        raise ValueError("locks changed")
    with (out / "credits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    results["credit_sha256"] = digest(out / "credits.csv")
    save(out / "results.json", results)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--dev", type=Path, default=DEV)
    cli.add_argument("--ext", type=Path, default=EXT)
    args = cli.parse_args()
    torch.set_num_threads(3)
    score(args.root, args.out, args.dev, args.ext)
