"""Try either frozen Kimi program locally. No dataset, GPU, API key or training required."""

import argparse
import json
from pathlib import Path

import torch

from wsp.model import Config, LM_50M
from wsp.trainer import Schedule, Trainer
from .circuits import ablate, induction, install
from .looped import run
from .sudoku import build

ARTIFACTS = Path(__file__).resolve().parents[1] / "runs" / "2026-12-26-circuits"


def grid(text):
    for i in range(0, 81, 9):
        if i in (27, 54):
            print("------+-------+------")
        print(" | ".join(" ".join(text[j : j + 3]) for j in range(i, i + 9, 3)))


def sudoku(program, puzzle, device):
    # Small demonstration outside the benchmark, with no answer supplied to the runner.
    if puzzle is None:
        puzzle = "1.34..7.9456..9.23..9123..623.567..1..7.9.23.8.123.5.734..7891.67...2..591234.6.8"
    puzzle = "".join(puzzle.split()).replace("0", ".")
    if len(puzzle) != 81 or set(puzzle) - set("123456789."):
        raise ValueError("use exactly 81 digits, with 0 or . for each blank")
    x = torch.tensor([[int(d) for d in puzzle.replace(".", "0")]])
    w = build(program)
    logits, steps = run(w, x, program["loops"], device=device)
    scores, ids = logits[0].topk(2)
    digits = "".join(
        str(int(pair[0]) + 1) if a > b else "." for pair, (a, b) in zip(ids, scores, strict=True)
    )
    print("Input")
    grid(puzzle)
    print(f"\nAfter {steps} loops   ·   {digits.count('.')} unresolved   ·   dots mean tied logits")
    grid(digits)
    return digits


def lm50(recipe, device, pairs):
    trainer = Trainer(Config(**LM_50M), Schedule(seed=0), device, data_id="demo")
    edits = install(trainer, recipe)
    print(f"Edited {sum(c['changed'] for c in edits):,} weights in {len(edits)} matrices before training.")
    print(f"Testing {pairs} pairs of prompts at gap 32, seed 0. Both exchanged answers must win.")
    for label, layer in (("Intact", None), ("Matching heads off", 1), ("Previous-token heads off", 0)):
        model = trainer if layer is None else ablate(trainer, layer, list(range(7)))
        result = induction(model, pairs=pairs, seed=9164, distance=32)
        print(
            f"{label:26} {result['both_swaps_correct']:6.1%} paired   {result['mean_log_odds']:+6.3f} mean log odds",
            flush=True,
        )
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["sudoku", "lm50"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--puzzle", help="81 cells, with 0 or . for blanks")
    p.add_argument("--pairs", type=int, default=16, help="128 repeats the seed-0 ablation")
    args = p.parse_args()
    torch.set_num_threads(2)
    d = json.loads((ARTIFACTS / args.task / "decision.json").read_text())
    if args.task == "sudoku":
        sudoku(d["program"], args.puzzle, args.device)
    else:
        lm50(d["recipe"], args.device, args.pairs)
