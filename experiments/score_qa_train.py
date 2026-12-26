"""Compare conventional controls with final programmed students, using aligned per-question credit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .arc import Questions, records, summary
from .feedback_data import DEV, ROOT, commitment, heldout
from .feedback_loop import rounded
from .qa_train import ARMS, SOURCE, STEPS, batches, sha
from .science_circuits import build
from .score_arc import bootstrap
from .score_feedback import credits, verify


def read(p):
    return json.loads(p.read_text())


def stats(q, vals):
    if len(vals) != len(q.rows) or any(
        len(a) != len(b["answers"]) for a, b in zip(vals, q.rows, strict=True)
    ):
        raise ValueError("unaligned options")
    if not np.isfinite(np.concatenate(vals)).all():
        raise ValueError("invalid score")
    m = summary(q, rounded(vals))
    return dict(
        n=m["n"],
        accuracy=m["accuracy"],
        ties=m["ties"],
        strict_correct=m["strict_correct"],
        nats=m["nats"],
        unrounded_accuracy=summary(q, vals)["accuracy"],
    )


def score(root, program_scores, training, out):
    locks, expected = verify(root)
    signatures = read(training / "locked.json")
    tests = read(training / "tested.json")
    models = signatures["models"]
    if signatures["input"] != sha(training / "train.json") or tests["test"] != sha(training / "test.json"):
        raise ValueError("unexpected QA inputs")
    if tests["models"] != models or tests["locks"] != locks:
        raise ValueError("wrong control checkpoint set")
    scored = read(program_scores / "results.json")
    if scored["locks"] != locks or scored["credit_sha256"] != sha(program_scores / "credits.csv"):
        raise ValueError("program scores changed")
    with (program_scores / "credits.csv").open() as f:
        refs = list(csv.DictReader(f))
    _, tok = build()
    rows = heldout()
    if commitment(rows) != expected:
        raise ValueError("different questions")
    dev = Questions(tok, records(DEV, "validation"))
    data = read(training / "train.json")
    if data["gold"] != dev.gold or dev.sequences != data["sequences"] or dev.index != data["index"]:
        raise ValueError("different development data")
    from .feedback_loop import schedule

    if data["order"] != schedule(dev.rows):
        raise ValueError("different presentation order")
    qs = {s: Questions(tok, r) for s, r in rows.items()}
    sealed = read(training / "test.json")
    if sealed != dict(
        locks=locks, sets={k: dict(sequences=q.sequences, index=q.index) for k, q in qs.items()}
    ):
        raise ValueError("held-out options changed")
    pts = {s: {} for s in qs}
    records_by_model = {}
    families = {}
    for arm, (batch, _, seeds) in ARMS.items():
        if arm == "pretrained" and not any(x.startswith("pretrained-") for x in models):
            continue
        by_name = []
        for seed in seeds:
            name = f"{arm}-{seed}"
            record = read(training / (name + ".json"))
            if (
                record["steps"] != STEPS
                or record["weights"] != models[name]
                or record["examples"] != batch * STEPS
            ):
                raise ValueError("training metadata differs")
            if (record["arm"], record["seed"]) != (arm, seed) or len(record["log"]) != STEPS:
                raise ValueError("wrong training run")
            if (record["source"] is not None) != (arm == "pretrained"):
                raise ValueError("pretraining source mismatch")
            if arm == "pretrained":
                record["original_source"] = record["source"] == SOURCE[seed]
            counts = [
                sum(len(x) for x in dev.sequences[i:j])
                for i, j in zip(dev.index[:-1], dev.index[1:], strict=True)
            ]
            if record["tokens"] != sum(counts[i] for group in batches(data["order"], arm) for i in group):
                raise ValueError("token count differs")
            info = dict(record, development=stats(dev, read(training / (name + ".dev.json"))), tests={})
            results = read(training / (name + ".test.json"))
            for s, q in qs.items():
                info["tests"][s] = stats(q, results[s])
                pts[s][name] = credits(q, rounded(results[s]))
            records_by_model[name] = info
            by_name.append(name)
        families[arm] = by_name
    output = []
    combined = {}
    for split, q in qs.items():
        ids = [r for r in refs if r["split"] == split]
        if [row["index"] for row in q.rows] != [int(r["index"]) for r in ids]:
            raise ValueError("row order changed")
        trained = {}
        for arm, names in families.items():
            matrix = np.stack([pts[split][name] for name in names])
            mean = matrix.mean(0)
            trained[arm] = dict(
                accuracy=float(mean.mean()),
                per_seed=matrix.mean(1).tolist(),
                sd=float(matrix.mean(1).std(ddof=1)),
                paired={
                    key: bootstrap(np.array([float(r[key]) for r in ids]) - mean)
                    for key in ["feedback", "control"]
                },
            )
        combined[split] = trained
        for j, r in enumerate(ids):
            output.append(dict(split=split, index=r["index"], **{k: v[j] for k, v in pts[split].items()}))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "training-credits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    result = dict(
        locked=signatures,
        tested=tests,
        runs=records_by_model,
        groups=combined,
        credits=sha(out / "training-credits.csv"),
    )
    (out / "training.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--programs", type=Path, default=ROOT)
    p.add_argument("--scores", type=Path, default=ROOT)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    metrics = score(a.programs, a.scores, a.training, a.out)
    for split, v in metrics["groups"].items():
        print(split, {k: round(100 * r["accuracy"], 2) for k, r in v.items()})
