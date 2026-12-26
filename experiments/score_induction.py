"""Verify the twelve locked trajectories, then score matched seeds and paired documents."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from .induction import digest
from .run_lm50 import write
from .score_lm50 import paired_interval, validation_summary

ARMS = "ABCD"
SEEDS = (0, 1, 2)
COMPARISONS = ("BA", "CA", "DA", "CB", "CD")


def read(path):
    return json.loads(path.read_text())


def validate_test(test, data):
    meta = read(test / "test.json")
    manifest = data / "manifest.json"
    if digest(manifest) != meta["source_manifest"]:
        raise ValueError("wrong source manifest")
    if digest(test / "test.ids") != meta["documents_sha256"]:
        raise ValueError("invalid test document index")
    ids = (test / "test.ids").read_text().splitlines()
    if len(set(ids)) != len(ids) or len(ids) != meta["documents"]:
        raise ValueError("incorrect or duplicate test document IDs")
    for name, split in read(manifest)["splits"].items():
        path = data / (name + ".ids")
        if digest(path) != split["documents_sha256"] or set(ids).intersection(path.read_text().splitlines()):
            raise ValueError(f"invalid or overlapping {name} documents")
    path = test / "test.bin"
    if (
        meta["tokens"] != 2097152
        or path.stat().st_size != 2 * meta["tokens"]
        or digest(path) != meta["sha256"]
    ):
        raise ValueError("invalid test stream")
    return meta, np.memmap(path, dtype="<u2", mode="r")


def read_arm(folder, seed, arm, test, recipes, *, programmed="CD"):
    log = read(folder / "log.json")
    if (log["arm"], log["seed"], log["finished"], log["data_id"]) != (
        arm,
        seed,
        True,
        test["source_manifest"],
    ):
        raise ValueError(f"{folder} is incomplete or mismatched")
    if len(log["train"]) != 4000 or any(
        r["step"] != i or not math.isfinite(r["nats"]) for i, r in enumerate(log["train"], 1)
    ):
        raise ValueError(f"incomplete training history in {folder}")
    if log["recipe_sha256"] not in (recipes if arm in programmed else {None}):
        raise ValueError(f"wrong decision in {folder}")
    meta = read(folder / "test.json")
    checkpoint = read(folder / "checkpoint.json")["sha256"]
    if checkpoint != meta["checkpoint"] or digest(folder / "latest.pt") != checkpoint:
        raise ValueError(f"checkpoint differs in {folder}")
    path = folder / "test.losses"
    if (
        meta["dataset"] != test["sha256"]
        or path.stat().st_size != 4 * test["tokens"]
        or digest(path) != meta["losses"]
    ):
        raise ValueError(f"inconsistent test data in {folder}")
    losses = np.memmap(path, dtype="<f4", mode="r")
    if not math.isclose(float(losses.mean(dtype=np.float64)), meta["nats"], abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"inconsistent NLL in {folder}")
    return log, losses, meta


def summarize(logs, test_scores):
    scores = validation_summary(logs)
    arms = scores["arms"]
    for arm, row in arms.items():
        test_nats = test_scores[arm]
        saved = row["fraction_saved_vs_A"]
        # Integer comparison avoids rounding the exact 20 percent threshold down.
        success = (
            saved is not None
            and 5 * row["crossing_tokens"] <= 4 * arms["A"]["crossing_tokens"]
            and row["validation_nats"] <= arms["A"]["validation_nats"]
        )
        row.update(
            test_nats=test_nats,
            test_perplexity=math.exp(test_nats),
            validation_delta=row["validation_nats"] - arms["A"]["validation_nats"],
            test_delta=test_nats - test_scores["A"],
            goal_met=success,
        )
    return scores


def aggregate(results, arms=ARMS):
    summary = {}
    for arm in arms:
        rows = [s["arms"][arm] for s in results]
        row = dict(goal_met=sum(r["goal_met"] for r in rows))
        for key in (
            "crossing_tokens",
            "fraction_saved_vs_A",
            "validation_nats",
            "validation_delta",
            "test_nats",
            "test_delta",
        ):
            values = [r[key] for r in rows]
            # Never silently exclude an arm that did not cross.
            row[key] = None if None in values else dict(mean=mean(values), low=min(values), high=max(values))
        row["perplexity_at_mean_loss"] = math.exp(row["test_nats"]["mean"])
        summary[arm] = row
    return summary


def curves(path, evidence):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "arm", "update", "tokens", "mean_train_nats_last_100", "validation_nats"])
        for seed, arms in evidence.items():
            for arm, run in arms.items():
                for item, nll in zip(run["validation"], [None, *run["train_means"]], strict=True):
                    writer.writerow([seed, arm, item["step"], item["tokens"], nll, item["nats"]])


def score(root, data, test):
    meta, tokens = validate_test(test, data)
    decision = root / "decision.json"
    # Jobs may receive the same object serialized without the local file's trailing newline.
    recipes = {digest(decision), hashlib.sha256(json.dumps(read(decision)).encode()).hexdigest()}
    results, evidence = {}, {}
    loss_sums = {a: np.zeros(len(tokens), dtype=np.float64) for a in ARMS}
    for seed in SEEDS:
        logs, test_scores = {}, {}
        evidence[seed] = {}
        for arm in ARMS:
            folder = root / str(seed) / arm
            log, losses, record = read_arm(folder, seed, arm, meta, recipes)
            logs[arm] = log
            evidence[seed][arm] = dict(
                test=record,
                probes=log["probes"],
                validation=log["validation"],
                train_means=[mean(r["nats"] for r in log["train"][i : i + 100]) for i in range(0, 4000, 100)],
                changes=log["changes"],
                recipe_sha256=log["recipe_sha256"],
            )
            test_scores[arm] = record["nats"]
            loss_sums[arm] += losses
        results[seed] = summarize(logs, test_scores)
    # Pair the same documents across all arms and average seeds before bootstrapping.
    intervals = {
        f"{a}-{b}": paired_interval((loss_sums[a] - loss_sums[b]) / len(SEEDS), tokens)
        for a, b in COMPARISONS
    }
    summary = dict(
        test=meta,
        decision_sha256=digest(decision),
        seeds=results,
        aggregate=aggregate(results.values()),
        paired_test=intervals,
    )
    write(root / "scores.json", summary)
    write(root / "evidence.json", evidence)
    curves(root / "learning.csv", evidence)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    ap.add_argument("--test", type=Path, default=Path("data/lm50/heldout2"))
    args = ap.parse_args()
    print(json.dumps(score(args.out, args.data, args.test)["aggregate"], indent=2))
