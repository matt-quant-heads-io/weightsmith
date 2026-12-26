"""Prepare the frozen programs, verify locks, score predictions locally and compare runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .arc import Questions, records
from .feedback_data import DEV, commitment, heldout
from .feedback_data import ROOT as ORIGINAL
from .feedback_loop import rounded
from .feedback_loop import schedule as order_for
from .feedback_replay import load, locked, rows
from .qa_train import save, sha
from .repeat_program import check_header
from .repeat_train import ARMS, PAIRS, rate, read, schedule, start_from
from .science_circuits import build
from .score_arc import bootstrap
from .score_feedback import credits
from .score_qa_train import stats

ROOT = ORIGINAL.parent / "2026-12-26-replication" / "arc"
SETS = ("easy", "hard", "open")
CONTRASTS = [("program", "scratch"), ("program", "matched")] + [
    (f"hybrid{b}", other)
    for b in (3, 16)
    for other in (f"restart{b}", f"continuous{b}", "program", "matched" if b == 3 else "scratch")
]


def sources(programs):
    out = {}
    for i in PAIRS:
        folder = programs / str(i)
        check_header(folder / "control/header.json")
        lock, _, _ = locked(folder, "control")
        out[str(i)] = dict(weights=lock["weights"], decision=sha(folder / "control/lock.json"))
    return out


def train_packet(q):
    return dict(sequences=q.sequences, index=q.index, gold=q.gold, order=order_for(q.rows))


def prepare(programs, data, verify_all=False):
    src = sources(programs)
    data.mkdir(exist_ok=True, parents=True)
    save(data / "sources.json", src)
    for i in PAIRS:
        t, tok, _, _ = load(programs / str(i), "control", verify_all=verify_all)
        np.savez_compressed(
            data / f"program-{i}.npz", **{k: v.detach().numpy() for k, v in t.net.state_dict().items()}
        )
        print("compiled", i, flush=True)
    save(data / "train.json", train_packet(Questions(tok, records(DEV, "validation"))))


def locks(data, out, *, arms=ARMS):
    digest = {}
    for seed in PAIRS:
        path = out / str(seed) / "locked.json"
        lock = read(path)
        if (
            lock["pair"] != seed
            or lock["train"] != sha(data / "train.json")
            or lock["sources"] != sha(data / "sources.json")
        ):
            raise ValueError("training inputs differ")
        if (
            set(lock["weights"]) != set(arms)
            or lock["weights"]["program"] != read(data / "sources.json")[str(seed)]["weights"]
        ):
            raise ValueError("missing checkpoint or wrong program")
        digest[str(seed)] = sha(path)
    return digest


def evaluation(digest, tok):
    splits = heldout()
    if commitment(splits) != read(ORIGINAL / "commitment.json"):
        raise ValueError("changed evaluation split")
    qs = {k: Questions(tok, v) for k, v in splits.items()}
    test = dict(locks=digest, sets={k: dict(sequences=q.sequences, index=q.index) for k, q in qs.items()})
    return test, qs


def seal(programs, data, out):
    if sources(programs) != read(data / "sources.json"):
        raise ValueError("changed program")
    digest = locks(data, out)
    _, tok = build()
    test, _ = evaluation(digest, tok)
    save(data / "test.json", test)


def contrast(x, y):
    """Keep uncertainty over programming/training draws separate from item uncertainty."""
    if x.shape != y.shape or x.shape[0] != len(PAIRS) or x.ndim != 2:
        raise ValueError("unaligned trials")
    delta = x - y
    values = delta.mean(axis=1)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    # Student t critical value with 4 degrees of freedom.
    half = 2.7764451051977987 * se
    return dict(
        difference=mean,
        by_pair=values.tolist(),
        positive=int((values > 0).sum()),
        runs_interval=[mean - half, mean + half],
        question_bootstrap=bootstrap(delta.mean(axis=0)),
    )


def tables(points):
    a = {}
    for split, by_name in points.items():
        a[split] = dict(
            methods={
                k: dict(
                    mean=float(v.mean()), sd=float(v.mean(axis=1).std(ddof=1)), values=v.mean(axis=1).tolist()
                )
                for k, v in by_name.items()
            },
            differences={
                f"{left}-{right}": contrast(by_name[left], by_name[right]) for left, right in CONTRASTS
            },
        )
    return a


def write_table(path, records):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def check_training(
    name, seed, records, train, lock, *, make_batches=schedule, lr_at=rate, initial_arm="scratch"
):
    origin = start_from(name)
    r = records[name]
    if (
        r["arm"] != name
        or r["seed"] != seed
        or r["weights"] != lock["weights"][name]
        or r["origin"] != origin
    ):
        raise ValueError("incorrect trained model identity")
    expected = (
        lock["weights"][origin]
        if origin
        else (r["weights"] if name == "program" else records[initial_arm]["start"])
    )
    if r["start"] != expected:
        raise ValueError("wrong starting point")
    items = make_batches(train["order"], name)
    if len(r["log"]) != r["updates"] or r["updates"] != len(items) or r["examples"] != sum(map(len, items)):
        raise ValueError("step or example count mismatch")
    for j, (i, lr, nats, norm) in enumerate(r["log"], 1):
        if i != j or abs(lr - lr_at(i, len(items))) > 1e-12 or not (np.isfinite(nats) and np.isfinite(norm)):
            raise ValueError("invalid optimizer log")


def score(programs, data, out, dest):
    if sources(programs) != read(data / "sources.json"):
        raise ValueError("changed programs")
    digest = locks(data, out)
    _, tok = build()
    packet, qs = evaluation(digest, tok)
    if packet != read(data / "test.json"):
        raise ValueError("held-out inputs differ")
    qs = dict(development=Questions(tok, records(DEV, "validation")), **qs)
    train = train_packet(qs["development"])
    if train != read(data / "train.json"):
        raise ValueError("training inputs differ")
    points = {s: {k: [] for k in ARMS} for s in qs}
    info = {}
    log = []
    for seed in PAIRS:
        folder = out / str(seed)
        lock = read(folder / "locked.json")
        pred = read(folder / "predictions.json")
        if (
            pred["locks"] != digest
            or pred["test"] != sha(data / "test.json")
            or set(pred["scores"]) != set(ARMS)
        ):
            raise ValueError("wrong evaluation run")
        training = {k: read(folder / (k + ".json")) for k in ARMS}
        student = programs / str(seed) / "control"
        usage = rows(student / "usage.jsonl")
        info[seed] = dict(
            lock=lock,
            programmer=dict(
                calls=len(usage),
                cost=sum(r["cost"] or 0 for r in usage),
                total_tokens=sum(r["total_tokens"] or 0 for r in usage),
                recalls=sum(r["tool"] == "wsp_recall" for r in usage),
                last_edit=rows(student / "ledger.jsonl")[-1]["accuracy"],
            ),
            models={},
        )
        for name, r in training.items():
            check_training(name, seed, training, train, lock)
            metrics = {}
            for s, q in qs.items():
                vals = r["development"] if s == "development" else pred["scores"][name][s]
                metrics[s] = stats(q, vals)
                points[s][name].append(credits(q, rounded(vals)))
            meta = {k: v for k, v in r.items() if k not in ("development", "log")}
            info[seed]["models"][name] = dict(**meta, metrics=metrics)
            for step, lr, nats, norm in r["log"]:
                log.append(dict(seed=seed, arm=name, step=step, lr=lr, nats=nats, grad_norm=norm))
        print("validated", seed, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    entries = []
    for s, q in qs.items():
        for k in ARMS:
            points[s][k] = np.stack(points[s][k])
        for j, row in enumerate(q.rows):
            x = dict(split=s, index=row.get("index", j))
            for name in ARMS:
                for i, seed in enumerate(PAIRS):
                    x[f"{name}-{seed}"] = float(points[s][name][i, j])
            entries.append(x)
    write_table(dest / "credits.csv", entries)
    write_table(dest / "steps.csv", log)
    result = dict(
        sources=sources(programs),
        locks=digest,
        test=sha(data / "test.json"),
        seeds=info,
        credits=sha(dest / "credits.csv"),
        steps=sha(dest / "steps.csv"),
        splits=tables(points),
    )
    (dest / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "seal", "score"])
    p.add_argument("--programs", type=Path, default=ROOT)
    p.add_argument("--data", type=Path, default=Path("lab/repeat/data"))
    p.add_argument("--out", type=Path, default=Path("lab/repeat/trained"))
    p.add_argument("--dest", type=Path, default=Path("lab/repeat/report"))
    p.add_argument("--verify-all", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.phase == "prepare":
        prepare(a.programs, a.data, a.verify_all)
    if a.phase == "seal":
        seal(a.programs, a.data, a.out)
    if a.phase == "score":
        result = score(a.programs, a.data, a.out, a.dest)
        for key, part in result["splits"].items():
            print(key, {k: round(v["mean"] * 100, 3) for k, v in part["methods"].items()})
