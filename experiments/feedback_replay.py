"""Offline replay of a paired WeightSmith run. No provider or datasets required."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .arc import NO, SEED, YES, Questions, weight_digest
from .feedback_data import ROOT, STEPS
from .feedback_loop import MODES, rounded
from .induction import digest
from .qa_demo import OPTIONS, QUESTION
from .science_circuits import Pool, build, initialize, matrix_window, patch, transition


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def locked(root, mode, *, total_steps=STEPS):
    """Refuse changed records, altered commitments, duplicate states, and incomplete runs."""
    folder = root / mode
    lock = json.loads((folder / "lock.json").read_text())
    ledger = folder / "ledger.jsonl"
    header = json.loads((folder / "header.json").read_text())
    if lock.get("steps") != total_steps or lock.get("mode") != mode:
        raise ValueError("wrong run")
    if digest(folder / "header.json") != lock["header"] or digest(ledger) != lock["ledger"]:
        raise ValueError("log fingerprint mismatch")
    if header["plan"] != digest(ROOT / "plan.md") or header["splits"] != digest(ROOT / "commitment.json"):
        raise ValueError("changed evaluation split or plan")
    history = rows(ledger)
    if (
        len(history) != total_steps
        or len({header["weights"], *[x["weights"] for x in history]}) != total_steps + 1
    ):
        raise ValueError("incomplete or repeated student")
    if history[-1]["weights"] != lock["weights"]:
        raise ValueError("incorrect final digest")
    return lock, history, header


def sequence(tok, history):
    programs = [{}]
    for i, row in enumerate(history, 1):
        if not 0 <= row["parent"] < i or row["round"] != i:
            raise ValueError("bad parent or round number")
        edits, ids = patch(tok, programs[row["parent"]], row["edits"])
        if ids != row["slots"]:
            raise ValueError("slot assignment changed")
        programs.append(edits)
    return programs


def load(root, mode, step=STEPS, *, verify_all=False):
    if not 0 <= step <= STEPS:
        raise ValueError("round out of range")
    lock, history, header = locked(root, mode)
    t, tok = build()
    w = initialize(t)
    if weight_digest(t) != header["weights"]:
        raise ValueError("initial weights differ")
    programs = sequence(tok, history)
    if programs[-1] != {int(k): v for k, v in lock["program"].items()}:
        raise ValueError("program mismatch")
    if verify_all:
        for i in range(1, len(programs)):
            transition(w, tok, programs[i - 1], programs[i])
            if weight_digest(t) != history[i - 1]["weights"]:
                raise ValueError("student mismatch at round " + str(i))
        transition(w, tok, programs[-1], programs[step])
    else:
        transition(w, tok, {}, programs[step])
    if step and weight_digest(t) != history[step - 1]["weights"]:
        raise ValueError("selected weights mismatch")
    return t, tok, w, programs[step]


@torch.inference_mode()
def inspect(t, tok, w, program, question, options):
    prompts = Questions(tok, [dict(question=question, answers=options, gold=None)])
    # Call the complete unmodified decoder, one choice at a time.
    raw = []
    for ids in prompts.sequences:
        z = t.net(torch.tensor([ids]))[0, -1]
        raw.append(float(z[YES] - z[NO]))
    predictions, _, writes = Pool(prompts).forward(w, diagnostics=True)
    np.testing.assert_allclose(predictions[0], raw, atol=0.0001, rtol=0.0001)
    vs = rounded([raw])[0]
    choices = []
    for j, v in enumerate(vs):

        def show(slot, j=j):
            rule = program[slot]
            return dict(
                slot=slot,
                layer=rule["layer"],
                name=rule["name"],
                destination=rule.get("send", 0) or "score",
                residual=float(writes[j, slot - 1]),
            )

        active = [show(k) for k in program if abs(float(writes[j, k - 1])) > 0.00001]
        choices.append(dict(option=options[j], score=v, top=v == max(vs), circuits=active))
    return dict(question=question, choices=choices)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("question", nargs="?")
    cli.add_argument("choices", nargs="*")
    cli.add_argument("--arm", choices=MODES, default="feedback")
    cli.add_argument("--round", type=int, default=STEPS)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--save", type=Path)
    cli.add_argument("--verify-all", action="store_true")
    cli.add_argument("--matrix")
    cli.add_argument("--row", default=0, type=int)
    cli.add_argument("--col", default=0, type=int)
    args = cli.parse_args()
    if args.question is not None and len(args.choices) < 2:
        cli.error("include at least two choices")
    torch.set_num_threads(3)
    t, tok, w, program = load(args.root, args.arm, args.round, verify_all=args.verify_all)
    result = inspect(t, tok, w, program, args.question or QUESTION, args.choices or OPTIONS)
    if args.matrix:
        result["window"] = matrix_window(w, args.matrix, args.row, args.col)
    print(json.dumps(dict(arm=args.arm, round=args.round, **result), indent=2, ensure_ascii=False))
    if args.save:
        args.save.parent.mkdir(exist_ok=True, parents=True)
        torch.save(
            dict(
                net=t.net.state_dict(),
                config=asdict(t.cfg),
                seed=SEED,
                weights=weight_digest(t),
                arm=args.arm,
                step=args.round,
            ),
            args.save,
        )


if __name__ == "__main__":
    main()
