"""Ask Kimi to build a recurrent transformer on Sudoku-Extreme. Score frozen weights separately."""

import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from wsp.program import LANGUAGE

from .circuit_agent import session, tool
from .looped import compile_block, run
from .run_lm50 import write
from .tool_specs import array, integer

PROMPT = (
    """Construct a neural Sudoku solver from zero weights. Every number is your code. There is NO training,
no hidden solver, no data-dependent changes at inference. Solve standard 9 by 9 Sudoku, each digit 1..9 appears
once per row, column and 3x3 box, givens fixed. Input is 81 symbols in row-major order (0 blank, 1..9 given).
Output is simultaneously 81 digits. We grade exact solved grids on unseen Sudoku-Extreme test puzzles, as well
as correctness on blanks. Practice uses 16 training puzzles, some intentionally easier with more clues revealed.
Do not memorize examples. First implement a robust solver based on propagating constraints, including hidden
singles if possible. Test it. Then aim to solve hard cases via additional deduction or search if practical.

You write a recurrent transformer. All W arrays start at zero. You choose width D, per-layer hidden sizes and
head counts, and loop count. Initial X = W['emb'][tokens] + W['pos'] with shapes emb [10,D], pos [81,D].
One loop executes your layers in order. Layer i prefix e.g. 'L0.' (zero-based). Where h>0, q,k,v each
have shape [D,h*16], o [h*16,D]. Compute Q=X@W['L0.q'] etc, split contiguous groups of 16 per head.
Unmasked attention per head softmax(Q@K.T / 4)@V. Concatenate and X += attention @ W['L0.o'].
Every layer (even h=0) then does X += ReLU(X@W['L0.up']+W['L0.b'])@W['L0.down']+W['L0.c'].
Shapes [D,m],[m],[m,D],[D]. No normalization. After loops, output argmax(X@W['head'])+1 per cell,
head [D,9]. No other operations. Float32. A fixed point can halt early. Use robust margins and reset scratch
channels when needed. Up to 16M parameters. No access to puzzles in program. Prefer compact, fast blocks.
Use wsp_program with complete source. You can reuse prior sources with wsp_amend. You have up to 14 trials.
Select a measured trial with wsp_finish, mentioning its limitations.\n"""
    + LANGUAGE
)


def puzzles(path, n, *, practice=False):
    rows = []
    with path.open() as f:
        for row in itertools.islice(csv.DictReader(f), n):
            q = [int(x) for x in row["question"].replace(".", "0")]
            a = [int(x) for x in row["answer"]]
            if len(q) != 81 or len(a) != 81 or any(x and x != y for x, y in zip(q, a, strict=True)):
                raise ValueError("invalid Sudoku pair")
            rows.append([q, a])
    if len(rows) != n:
        raise ValueError("insufficient grids")
    q, a = torch.tensor(rows).unbind(1)
    if practice:
        # These partial puzzles belong only to development and are never counted as final results.
        rng = np.random.default_rng(83)
        for i in range(len(q) // 2):
            indices = rng.permutation(81)[: (48 if i < len(q) // 4 else 24)]
            q[i, indices] = a[i, indices]
    return q, a


def scores(q, a, pred):
    blanks = q == 0
    equal = pred == a
    return dict(
        solved=int(equal.all(1).sum()),
        puzzles=len(q),
        correct_blanks=int(equal[blanks].sum()),
        blanks=int(blanks.sum()),
        changed_givens=int((~equal & ~blanks).sum()),
    )


class Sudoku:
    def __init__(self, data):
        self.q, self.a = puzzles(data / "train.csv", 16, practice=True)
        self.trials = {}
        self.attempts = 0
        fields = dict(
            source=dict(type="string", minLength=1, maxLength=32768),
            width=integer(8, 512),
            heads=array(integer(0, 10), 14),
            hidden=array(integer(1, 4096), 14),
            loops=integer(1, 40000),
        )
        self.tools = {
            "wsp_program": tool(
                "wsp_program",
                "Construct fresh weights, run on development and show exact scores.",
                fields,
                list(fields),
            ),
            "wsp_amend": tool(
                "wsp_amend",
                "Append numeric source to a prior successful recipe to modify W. May change the loop count.",
                dict(trial=integer(1, 14), source=fields["source"], loops=fields["loops"]),
                ["trial", "source"],
            ),
            "wsp_peek": tool(
                "wsp_peek",
                "Show one training example in the described format.",
                dict(index=integer(0, 15)),
                ["index"],
            ),
        }

    def call(self, name, args):
        if name == "wsp_peek":
            i = args["index"]
            return dict(input=self.q[i].tolist(), solution=self.a[i].tolist())
        if self.attempts >= 14:
            raise ValueError("trial budget exhausted")
        self.attempts += 1
        if name == "wsp_amend":
            old = self.trials[args["trial"]]["program"]
            args = {
                **old,
                "source": old["source"] + "\n" + args["source"],
                "loops": args.get("loops", old["loops"]),
            }
        weights = build(args)
        preds, steps = run(weights, self.q, args["loops"], timeout=50)
        pred = preds.argmax(-1) + 1
        r = dict(
            trial=self.attempts,
            practice=scores(self.q, self.a, pred),
            iterations=steps,
            easier_solved=int((pred[:8] == self.a[:8]).all(1).sum()),
            correct_per_grid=(pred == self.a).sum(1).tolist(),
            prediction_8=pred[8].tolist(),
        )
        self.trials[self.attempts] = dict(program=args, measurements=r)
        return r

    def finish(self, trial, rationale):
        return dict(**self.trials[trial], rationale=rationale)


def build(program):
    return compile_block(**{k: v for k, v in program.items() if k != "loops"})


def readout_scores(q, a, logits):
    """Argmax always emits a digit. Also count decisions with an unambiguous winner."""
    pred = logits.argmax(-1) + 1
    first, second = logits.topk(2).values.unbind(-1)
    tied = first == second
    blank = q == 0
    correct = pred == a
    return dict(
        **scores(q, a, pred),
        undecided_blanks=int((blank & tied).sum()),
        uncertain_correct=int((blank & tied & correct).sum()),
        unique_correct=int((blank & ~tied & correct).sum()),
        unique_wrong=int((blank & ~tied & ~correct).sum()),
        exact_with_ties=int((correct.all(1) & tied.any(1)).sum()),
    )


def evaluate(recipe, data, out, count, device):
    decision = json.loads(recipe.read_text())
    weights = build(decision["program"])
    np.savez_compressed(out / "weights.npz", **weights)
    q, a = puzzles(data / "test.csv", count)
    start = time.monotonic()
    chunks, steps = [], []
    for batch in q.split(32):
        logits, n = run(weights, batch, decision["program"]["loops"], device=device, timeout=600)
        chunks.append(logits)
        steps.append(n)
    logits = torch.cat(chunks)
    pred = logits.argmax(-1) + 1
    elapsed = time.monotonic() - start
    np.save(out / "predictions.npy", pred.numpy())
    summary = dict(
        **readout_scores(q, a, logits),
        seconds=elapsed,
        device=device,
        steps_by_batch=steps,
        parameters=int(sum(w.size for w in weights.values())),
        nonzero=int(sum(np.count_nonzero(w) for w in weights.values())),
        decision_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
    )
    write(out / "test.json", summary)
    print(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["design", "test"])
    ap.add_argument("--data", type=Path, default=Path("data/sudoku"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.command == "design":
        session(Sudoku(args.data), PROMPT, args.out)
    else:
        evaluate(args.out / "decision.json", args.data, args.out, args.count, args.device)
