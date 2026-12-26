"""Freeze the selected designs and run every teacher on identical Sudoku-Extreme puzzles."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .qa_train import save, sha
from .repeat_sudoku import DATA, hash_weights, heldout, predict, read, score_program
from .sudoku_design import PROMPT, base, install
from .teachers import MODELS, select, settings


def archive(folder, name):
    """Keep public programs and scores. Omit training examples, tool IDs and provider internals."""
    profile = select(name, check=False)
    trace = read(folder / "trace.json")
    if any(trace.get(k) != v for k, v in settings(profile).items()):
        raise ValueError("mismatched solver session")
    if trace["messages"][1]["content"] != PROMPT:
        raise ValueError("different design brief")
    calls = {}
    trials = []
    errors = 0
    for message in trace["messages"]:
        if message["role"] == "assistant":
            calls.update({c["id"]: c["function"] for c in message["tool_calls"]})
        elif message["role"] == "tool":
            report = json.loads(message["content"])
            fn = calls.pop(message["tool_call_id"])
            errors += int("error" in report)
            if fn["name"] == "wsp_program" and "score" in report:
                report.pop("turns_left", None)  # Appended by the controller after measuring the candidate.
                trials.append({**json.loads(fn["arguments"]), "measurement": report})
    decision = trace.get("decision")
    if len(trace["usage"]) > 12 or (not decision and len(trace["usage"]) != 12):
        raise ValueError("uncompleted design session")
    if decision:
        chosen = next(t for t in trials if t["measurement"]["trial"] == decision["trial"])
        if any(decision[k] != v for k, v in chosen.items()) or decision != read(folder / "decision.json"):
            raise ValueError("chosen design differs from measured candidate")
    return dict(
        profile=profile,
        selected=decision["trial"] if decision else None,
        errors=errors,
        usage=trace["usage"],
        trials=trials,
    )


def compile_selections(root):
    scaffold = base()
    for name in MODELS:
        trial = read(root / name / "attempts.json")
        if trial["profile"] != select(name, check=False):
            raise ValueError("unexpected teacher")
        if trial["selected"] is None:
            continue
        chosen = next(t for t in trial["trials"] if t["measurement"]["trial"] == trial["selected"])
        score = chosen["measurement"]["score"]
        if not score["solved"] or score["changed_givens"]:
            raise ValueError("ineligible selection")
        yield name, install(scaffold, chosen["source"])


def designs(root):
    return {name: sha(root / name / "attempts.json") for name in MODELS}


def prepare(root, data=DATA):
    frozen = designs(root)
    programs = dict(compile_selections(root))
    if not programs:
        raise ValueError("no eligible programs")
    x = heldout(data)[1]
    packet = {"tokens": x.numpy()}
    for name, w in programs.items():
        packet.update({f"{name}_{k}": v for k, v in w.items()})
    np.savez_compressed(root / "input.npz", **packet)
    save(
        root / "locked.json",
        dict(
            records=frozen,
            weights={k: hash_weights(w) for k, w in programs.items()},
            inputs=sha(root / "input.npz"),
        ),
    )


def evaluate(root, data=DATA):
    lock = read(root / "locked.json")
    if designs(root) != lock["records"] or sha(root / "input.npz") != lock["inputs"]:
        raise ValueError("changed designs or input")
    ids, x, y = heldout(data)
    table = [dict(row=i, blanks=int((input_row == 0).sum())) for i, input_row in zip(ids, x, strict=True)]
    scores = {}
    with (
        np.load(root / "input.npz", allow_pickle=False) as packet,
        np.load(root / "full.npz", allow_pickle=False) as output,
    ):
        np.testing.assert_array_equal(packet["tokens"], x.numpy())
        for name, w in compile_selections(root):
            if hash_weights(w) != lock["weights"][name]:
                raise ValueError("changed weight program")
            for k, v in w.items():
                np.testing.assert_array_equal(packet[f"{name}_{k}"], v)
            logits, loops, fixed = [
                torch.from_numpy(output[f"{name}_{k}"]) for k in ("logits", "ends", "fixed")
            ]
            metrics, ok, stable, invalid = score_program(x, y, logits, loops, fixed)
            scores[name] = dict(**metrics, nonzero=sum(int(np.count_nonzero(v)) for v in w.values()))
            for j, row in enumerate(table):
                row[name] = int(ok[j])
                row[name + "_loops"] = int(loops[j])
                row[name + "_fixed"] = int(stable[j])
                row[name + "_nonfinite"] = int(invalid[j])
    if set(scores) != set(lock["weights"]):
        raise ValueError("missing solver")
    with (root / "results.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(table)
    save(root / "scores.json", scores)
    print({k: v["exact"] for k, v in scores.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "prepare", "predict", "score"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase == "freeze":
        records = {k: archive(args.root / k, k) for k in MODELS}
        for k, v in records.items():
            save(args.root / k / "attempts.json", v)
            print(k, v["selected"])
    if args.phase == "prepare":
        prepare(args.root, args.data)
    if args.phase == "predict":
        predict(args.root / "input.npz", args.root / "full.npz", device=args.device)
    if args.phase == "score":
        evaluate(args.root, args.data)
