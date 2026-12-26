"""Validate locked persistence trials and estimate effects with paired document resampling."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .induction import digest
from .persistence import ARMS, LOCKED, PROBES, configuration
from .run_lm50 import write
from .score_induction import SEEDS, aggregate, curves, read, read_arm, summarize, validate_test
from .score_lm50 import paired_interval


def validate_stream(data, previous, test):
    meta, tokens = validate_test(test, data)
    old = read(previous / "test.json")
    if (
        old["source_manifest"] != meta["source_manifest"]
        or digest(previous / "test.ids") != old["documents_sha256"]
        or meta.get("excluded_test_ids") != [old["documents_sha256"]]
    ):
        raise ValueError("invalid previous test provenance")
    current = (test / "test.ids").read_text().splitlines()
    if set(current).intersection((previous / "test.ids").read_text().splitlines()):
        raise ValueError("repeated earlier test document")
    if np.sum(tokens[:-1] == 1) + 1 != len(current):
        raise ValueError("unexpected document boundaries")
    return meta, tokens


def check_evidence(logs):
    if set(logs) != set(ARMS):
        raise ValueError("incomplete seed")
    if {record["protected"] for a, record in logs.items() if a in "SLGH"} != {5094048}:
        raise ValueError("mismatched common mask")
    if logs["P"]["protected"] != 3670016:
        raise ValueError("wrong original mask")
    for a, log in logs.items():
        if bool(log["protected"]) != (a in LOCKED):
            raise ValueError("wrong protection state")
        if tuple(p["step"] for p in log["probes"]) != PROBES:
            raise ValueError("missing behavioral measurements")
        for p in log["probes"]:
            if sum(g["tokens"] for g in p["groups"].values()) != 262144:
                raise ValueError("incomplete feedback")
            for variant in ["intact", "disabled"]:
                for kind in ["ordinary", "ambiguous"]:
                    b = p[variant][kind]
                    if (b["distance"], b["pairs"], b["challenge"]) != (32, 128, kind == "ambiguous"):
                        raise ValueError("wrong paired probe")
    for a, b in ("PK", "HU"):
        if logs[a]["changes"] != logs[b]["changes"]:
            raise ValueError("unequal starting edits")
        for k in ["ordinary", "ambiguous"]:
            for variant in ["intact", "disabled"]:
                first, second = (logs[t]["probes"][0][variant][k] for t in (a, b))
                if (
                    first["both_swaps_correct"] != second["both_swaps_correct"]
                    or abs(first["mean_log_odds"] - second["mean_log_odds"]) > 1e-4
                ):
                    raise ValueError("mismatched initial behavior")


def contrasts(values):
    result = {
        a + "-" + b: values[a] - values[b]
        for a, b in ("HA", "KA", "PA", "SA", "LA", "GA", "UA", "PK", "HU", "LS", "HG", "GS", "HL")
    }
    result.update(
        long_main=(result["L-S"] + result["H-G"]) / 2,
        gate_main=(result["G-S"] + result["H-L"]) / 2,
        interaction=result["H-L"] - result["G-S"],
    )
    return result


def behavior(evidence):
    rows = []
    for i, step in enumerate(PROBES):
        for a in ARMS:
            probes = [arms[a]["probes"][i] for arms in evidence.values()]
            row = dict(step=step, arm=a, feedback_nats=mean(p["feedback"] for p in probes))
            for k in ("ordinary", "ambiguous"):
                for condition in ("intact", "disabled"):
                    pred = [p[condition][k] for p in probes]
                    for metric in ("both_swaps_correct", "mean_log_odds", "target_top1"):
                        row[f"{k}_{condition}_{metric}"] = mean(b[metric] for b in pred)
            for k in ("novel", "repeat_hit", "repeat_miss"):
                row[k] = mean(p["groups"][k]["nats"] for p in probes)
            rows.append(row)
    return rows


def score(root, data, test, previous):
    meta, tokens = validate_stream(data, previous, test)
    decision = root / "decision.json"
    programs = read(decision)
    choices = {digest(decision), hashlib.sha256(json.dumps(programs).encode()).hexdigest()}
    seeds, evidence = {}, {}
    sums = {a: np.zeros(len(tokens), dtype=np.float64) for a in ARMS}
    for seed in SEEDS:
        evidence[seed] = {}
        scores, logs = {}, {}
        for a in ARMS:
            path = root / str(seed) / a
            log, losses, record = read_arm(path, seed, a, meta, choices, programmed=ARMS[1:])
            if log["regions"] != configuration(a, programs)[1]:
                raise ValueError("unexpected mask")
            scores[a] = record["nats"]
            sums[a] += losses
            logs[a] = log
            evidence[seed][a] = dict(
                test=record,
                probes=log["probes"],
                validation=log["validation"],
                train_means=[mean(r["nats"] for r in log["train"][i : i + 100]) for i in range(0, 4000, 100)],
                changes=log["changes"],
                protected=log["protected"],
                regions=log["regions"],
                recipe_sha256=log["recipe_sha256"],
            )
        check_evidence(logs)
        seeds[seed] = summarize(logs, scores)
        seeds[seed]["effects"] = contrasts(scores)
    intervals = {k: paired_interval(v / len(SEEDS), tokens) for k, v in contrasts(sums).items()}
    for name, interval in intervals.items():
        vals = [s["effects"][name] for s in seeds.values()]
        if abs(mean(vals) - interval["delta_nats"]) > 1e-9:
            raise ValueError("inconsistent paired scores")
        interval.update(seed_low=min(vals), seed_high=max(vals))
    summary = dict(
        test=meta,
        decision_sha256=digest(decision),
        seeds=seeds,
        aggregate=aggregate(seeds.values(), arms=ARMS),
        paired_test=intervals,
    )
    write(root / "scores.json", summary)
    write(root / "evidence.json", evidence)
    curves(root / "learning.csv", evidence)
    rows = behavior(evidence)
    with (root / "behavior.csv").open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    ap.add_argument("--previous", type=Path, default=Path("data/lm50/heldout2"))
    ap.add_argument("--test", type=Path, default=Path("data/lm50/heldout3"))
    args = ap.parse_args()
    print(json.dumps(score(args.out, args.data, args.test, args.previous)["aggregate"], indent=2))
