"""Score a locked first and selected recipe, plus controls, without contacting a provider."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .arc import HASHES, SEED, Questions, item, rank, records, summary, weight_digest
from .circuits import install
from .induction import digest, setup
from .run_lm50 import write
from .tools_lm50 import load_tokenizer

DEFAULT = Path(__file__).resolve().parents[1] / "runs/2026-12-26-arc/decision.json"


def baselines(q):
    def overlap(x, y):
        a, b = set(x), set(y)
        return len(a & b) / max(1.0, (len(a) * len(b)) ** 0.5)

    return dict(
        uniform=[[0.0] * len(a) for _, a in q.stats],
        longest=[[len(choice) for choice in a] for _, a in q.stats],
        overlap=[[overlap(x, choice) for choice in a] for x, a in q.stats],
    )


def rotated(rows):
    return [dict(r, question=rows[(i + 1) % len(rows)]["question"]) for i, r in enumerate(rows)]


def bootstrap(delta):
    rng = np.random.default_rng(9231)
    values = np.concatenate(
        [delta[rng.integers(0, len(delta), size=(100, len(delta)))].mean(axis=1) for _ in range(20)]
    )
    return dict(
        difference=float(delta.mean()),
        interval=np.quantile(values, [0.025, 0.975]).tolist(),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def summarize(q, results):
    metrics = {name: summary(q, scores) for name, scores in results.items()}
    credits = {
        name: np.array([item(row, k)["credit"] for row, k in zip(scores, q.gold, strict=True)])
        for name, scores in results.items()
    }
    paired = {
        f"selected-{name}": bootstrap(credits["selected"] - v)
        for name, v in credits.items()
        if name != "selected"
    }
    return dict(metrics=metrics, paired=paired)


def checkpoint(data, decision, arm, device):
    if arm not in ("selected", "first"):
        raise ValueError("unknown program")
    trainer, _ = setup(data, SEED, device)
    recipe = decision["recipe" if arm == "selected" else "first"]
    changes = install(trainer, recipe)
    return trainer, dict(weights=weight_digest(trainer), changes=changes)


def outcomes(split, q, scores, seen):
    """Per-question credit without the answer text or key. Preserve official file order."""
    for i, row in enumerate(q.rows):
        stem = " ".join(row["question"].lower().split())
        credit = {name: item(values[i], q.gold[i]) for name, values in scores.items()}
        yield dict(
            split=split,
            index=i,
            repeated_stem=int(stem in seen),
            selected_strict=int(credit["selected"]["strict"]),
            selected_tied=int(credit["selected"]["tied"]),
            **{name: info["credit"] for name, info in credit.items()},
        )
        seen.add(stem)


def score(data, arc, out, decision, device, fast):
    out.mkdir(parents=True, exist_ok=True)
    locked = json.loads(decision.read_text())
    if any((out / name).exists() for name in ("scores.json", "test.json", "challenge.json", "outcomes.csv")):
        raise FileExistsError("use a fresh scoring directory")
    m = json.loads((data / "manifest.json").read_text())
    tok = load_tokenizer(data, m)
    result = dict(decision_sha256=digest(decision), seed=SEED, models={}, splits={}, fast=fast)
    previous = set()
    stems = set()
    credits = []
    for split in ("train", "validation", "test", "challenge"):
        rows = records(arc, split)
        ids = {row["id"] for row in rows}
        if previous & ids:
            raise ValueError("overlapping ARC question IDs")
        previous.update(ids)
        if split in ("train", "validation"):
            stems.update(" ".join(row["question"].lower().split()) for row in rows)
            continue
        q = Questions(tok, rows)
        scores = baselines(q)
        for arm in ("first", "selected"):
            t, meta = checkpoint(data, locked, arm, device)
            if arm in result["models"] and result["models"][arm]["weights"] != meta["weights"]:
                raise ValueError("model changed between splits")
            result["models"][arm] = meta
            scores[arm] = rank(t, q, fast=fast)
            if arm == "selected":
                scores["rotated"] = rank(t, Questions(tok, rotated(rows)), fast=fast)
            del t
        credits.extend(outcomes(split, q, scores, stems))
        report = summarize(q, scores)
        report.update(source=HASHES[split], questions=len(rows))
        result["splits"][split] = report
        write(out / (split + ".json"), dict(gold=q.gold, scores=scores))
        print(split, {k: round(v["accuracy"], 5) for k, v in report["metrics"].items()}, flush=True)
    if digest(decision) != result["decision_sha256"]:
        raise ValueError("decision changed during scoring")
    with (out / "outcomes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(credits[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(credits)
    write(out / "scores.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT.parent)
    p.add_argument("--arc", type=Path, default=Path("data/arc"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decision", type=Path, default=DEFAULT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fast", action="store_true", help="Skip blocks where both output matrices are zero.")
    args = p.parse_args()
    torch.set_num_threads(3)
    score(args.data, args.arc, args.out, args.decision, args.device, args.fast)
