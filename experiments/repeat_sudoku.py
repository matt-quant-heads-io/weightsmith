"""Re-test Sudoku programs on disjoint puzzles, with an exploratory supervised reference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .looped import layers, run_compact, step
from .qa_train import save, sha
from .sudoku import puzzles, readout_scores
from .sudoku_design import base, install
from .sudoku_search import CAP, DEFAULT, TEST_SHA, score, valid

ROOT = DEFAULT.parent.parent / "2026-12-26-replication" / "sudoku"
DATA = Path("data/sudoku")
N = 2048
SEEDS = (77, 78, 79)
DEPTH = 4


def read(p):
    return json.loads(p.read_text())


def input_string(row):
    return row["question"].replace(".", "0")


def heldout(data=DATA):
    """Exclude previous row numbers *and* puzzles, with or without dots."""
    path = data / "test.csv"
    if sha(path) != TEST_SHA:
        raise ValueError("unrecognized Sudoku-Extreme split")
    with (DEFAULT.parent / "results.csv").open() as f:
        used = {int(r["row"]) for r in csv.DictReader(f)}
    if len(used) != N:
        raise ValueError("wrong exclusion set")
    observations = puzzles(data / "train.csv", 16)[0]
    avoid = {"".join(map(str, r)) for r in observations.tolist()}
    order = np.random.default_rng(740913).permutation(422786).tolist()
    wanted = set(order[: 3 * N]) | used
    with path.open() as f:
        candidates = {i: r for i, r in enumerate(csv.DictReader(f)) if i in wanted}
    avoid.update(input_string(candidates[i]) for i in used)
    ids = []
    for i in order[: 3 * N]:
        text = input_string(candidates[i])
        if text in avoid:
            continue
        ids.append(i)
        avoid.add(text)
        if len(ids) == N:
            break
    if len(ids) != N or used.intersection(ids):
        raise ValueError("incomplete or overlapping sample")
    x, y = [
        torch.tensor([[int(c) for c in candidates[i][field].replace(".", "0")] for i in ids])
        for field in ["question", "answer"]
    ]
    if not valid(y).all() or ((x != 0) & (x != y)).any():
        raise ValueError("invalid puzzle")
    return ids, x, y


def hash_weights(w):
    return hashlib.sha256(b"".join(w[k].tobytes() for k in sorted(w))).hexdigest()


def designs(root):
    scaffold = base()
    old = install(scaffold, read(DEFAULT)["source"])
    if hash_weights(old) != read(DEFAULT.parent / "scores.json")["full"]["weights_sha256"]:
        raise ValueError("published solver differs")
    yield "published", old
    off = old["L3.down"].copy()
    if np.count_nonzero(off[:, 125]) != 1:
        raise ValueError("missing rollback weight")
    off[:, 125] = 0
    yield "no_undo", {**old, "L3.down": off}
    for i in range(1, 4):
        p = root / f"run{i}" / "decision.json"
        if p.exists():
            yield f"run{i}", install(scaffold, read(p)["source"])
        elif (p.parent / "last.json").exists():
            yield f"unfinished{i}", install(scaffold, read(p.parent / "last.json")["source"])


def supervised(weights, tokens):
    w, blocks = layers(weights, "cpu")
    x = w["emb"][tokens] + w["pos"]
    for _ in range(DEPTH):
        x = step(x, blocks)
    return x @ w["head"]


def metrics(x, y, z):
    if not torch.isfinite(z).all():
        raise ValueError("invalid prediction")
    first, second = z.topk(2).values.unbind(-1)
    a = z.argmax(-1) + 1
    correct = valid(a) & (a == y).all(1) & (first > second).all(1)
    return dict(**readout_scores(x, y, z), exact=int(correct.sum())), correct


def train(out, data=DATA):
    x, y = puzzles(data / "train.csv", 16)
    out.mkdir(exist_ok=True, parents=True)
    shapes = base()
    for seed in SEEDS:
        torch.manual_seed(seed)
        weights = {}
        for k, v in shapes.items():
            a = torch.zeros(v.shape)
            if a.ndim == 2:
                scale = (
                    0.15
                    if k in ("emb", "pos")
                    else (0.1 if k.endswith((".down", ".o")) else 1.0) / a.size(0) ** 0.5
                )
                a.normal_(std=scale)
            weights[k] = torch.nn.Parameter(a)
        opt = torch.optim.AdamW(weights.values(), lr=0.001)
        curve = []
        for _ in range(200):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(supervised(weights, x).flatten(0, 1), y.flatten() - 1)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0, error_if_nonfinite=True)
            opt.step()
            curve.append([float(loss.detach()), float(norm)])
        w = {k: a.detach().numpy() for k, a in weights.items()}
        m = metrics(x, y, supervised(w, x))[0]
        np.savez_compressed(out / f"adam{seed}.npz", **w)
        save(out / f"adam{seed}.json", dict(seed=seed, training=m, weights=hash_weights(w), log=curve))
        print(seed, m, flush=True)


def prepare(root, data=DATA):
    x = heldout(data)[1]
    pack = {"tokens": x.numpy()}
    seen = {}
    for name, w in designs(root):
        seen[name] = hash_weights(w)
        for k, v in w.items():
            pack[name + "_" + k] = v
    for seed in SEEDS:
        seen[f"adam{seed}"] = read(root / f"adam{seed}.json")["weights"]
    np.savez_compressed(root / "input.npz", **pack)
    save(root / "locked.json", dict(weights=seen, inputs=sha(root / "input.npz")))


def predict(source, destination, device="cpu", update=None):
    with np.load(source, allow_pickle=False) as z:
        tokens = torch.from_numpy(z["tokens"])
        names = sorted({k.rsplit("_", 1)[0] for k in z.files if k != "tokens"})
        results = {}
        for name in names:
            w = {k.rsplit("_", 1)[1]: z[k] for k in z.files if k.rsplit("_", 1)[0] == name}
            if update:
                update(name)
            runs = [
                run_compact(w, t, CAP, device=device, interval=8, return_nonfinite=True)
                for t in tokens.split(2048 if device == "cuda" else 64)
            ]
            for tag, vals in zip(("logits", "ends", "fixed"), zip(*runs, strict=True), strict=True):
                results[name + "_" + tag] = torch.cat(vals).numpy()
    np.savez_compressed(destination, **results)


def score_program(x, y, z, ends, fixed):
    # Preserve the denominator. An invalid row has no decided cells and cannot earn credit.
    invalid = ~torch.isfinite(z).flatten(1).all(1)
    if invalid.any():
        z = z.clone()
        z[invalid] = 0
    fixed = fixed & ~invalid
    stats, ok = score(x, y, z, ends, fixed)
    stats["nonfinite"] = int(invalid.sum())
    return stats, ok, fixed, invalid


def evaluate(root, data=DATA):
    locked = read(root / "locked.json")
    ids, x, y = heldout(data)
    if sha(root / "input.npz") != locked["inputs"]:
        raise ValueError("input changed")
    summary = {}
    rows = [dict(row=i, blanks=int((v == 0).sum())) for i, v in zip(ids, x, strict=True)]
    with np.load(root / "input.npz") as packet, np.load(root / "full.npz") as output:
        np.testing.assert_array_equal(packet["tokens"], x.numpy())
        for name, w in designs(root):
            if hash_weights(w) != locked["weights"][name]:
                raise ValueError("changed solver")
            for k, v in w.items():
                np.testing.assert_array_equal(packet[name + "_" + k], v)
            z, ends, fixed = [torch.from_numpy(output[name + "_" + k]) for k in ("logits", "ends", "fixed")]
            stats, ok, fixed, invalid = score_program(x, y, z, ends, fixed)
            summary[name] = dict(**stats, nonzero=sum(int(np.count_nonzero(v)) for v in w.values()))
            for i, r in enumerate(rows):
                r[name] = int(ok[i])
                r[name + "_loops"] = int(ends[i])
                r[name + "_fixed"] = int(fixed[i])
                r[name + "_nonfinite"] = int(invalid[i])
    for seed in SEEDS:
        name = f"adam{seed}"
        with np.load(root / (name + ".npz")) as saved:
            w = dict(saved)
        if hash_weights(w) != locked["weights"][name]:
            raise ValueError("changed training run")
        logits = torch.cat([supervised(w, t) for t in x.split(64)])
        stats, ok = metrics(x, y, logits)
        summary[name] = stats
        for i, r in enumerate(rows):
            r[name] = int(ok[i])
    save(root / "scores.json", summary)
    with (root / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print({k: v["exact"] for k, v in summary.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["train", "prepare", "predict", "score"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.phase == "train":
        train(a.root)
    if a.phase == "prepare":
        prepare(a.root)
    if a.phase == "predict":
        predict(a.root / "input.npz", a.root / "full.npz", a.device)
    if a.phase == "score":
        evaluate(a.root)
