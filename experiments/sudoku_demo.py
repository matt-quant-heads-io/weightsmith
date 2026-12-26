"""Run the neural Sudoku search circuit locally and optionally export an interactive state trace."""

import argparse
import json
from pathlib import Path

import torch

from .circuit_demo import grid
from .looped import layers, step
from .sudoku_design import base, install
from .sudoku_search import CAP, DEFAULT, valid

# Unmodified training row 3, zero based. No answer supplied.
EXAMPLE = ".....4....4.37.1..7..61........5..8.4....73..1.9..3..5.7.2...196....12....2......"


def parse(text):
    text = "".join(text.split()).replace(".", "0")
    if len(text) != 81 or not set(text) <= set("0123456789"):
        raise ValueError("supply 81 digits in row order with . or 0 for empty cells")
    x = torch.tensor([[int(c) for c in text]])
    board = x.reshape(9, 9)
    boxes = board.reshape(3, 3, 3, 3).transpose(1, 2).reshape(9, 9)
    for unit in torch.cat((board, board.T, boxes)):
        digits = unit[unit > 0]
        if len(digits) != len(digits.unique()):
            raise ValueError("conflicting givens")
    return x


def snapshot(x):
    flags = x[0, :, :9]
    top = flags.topk(2, dim=-1)
    ids = top.indices[:, 0] + 1
    cells = torch.where(top.values[:, 0] > top.values[:, 1], ids, 0)
    return dict(
        cells="".join(map(str, cells.tolist())),
        guesses=x[0, :, 9].nonzero().flatten().tolist(),
        retry=x[0, :, 11].nonzero().flatten().tolist(),
        conflicts=(flags.sum(1) > 1).nonzero().flatten().tolist(),
    )


@torch.inference_mode()
def solve(puzzle, decision=DEFAULT, loops=CAP, record=False):
    if not 1 <= loops <= CAP:
        raise ValueError("invalid loop budget")
    inputs = parse(puzzle)
    network = install(base(), json.loads(decision.read_text())["source"])
    w, blocks = layers(network, "cpu")
    x = w["emb"][inputs] + w["pos"]
    frames = [snapshot(x)] if record else []
    stationary = False
    count = 0
    while count < loops:
        count += 1
        old = x
        x = step(x, blocks)
        stationary = torch.equal(x, old)
        if record:
            frames.append(snapshot(x))
        if stationary:
            break
    logits = x @ w["head"]
    top = logits.topk(2)
    digits = top.indices[:, :, 0] + 1
    ties = top.values[:, :, 0] == top.values[:, :, 1]
    solved = (
        stationary and not ties.any() and valid(digits).all() and ((inputs == 0) | (inputs == digits)).all()
    )
    return dict(
        solved=bool(solved),
        steps=count,
        stationary=stationary,
        digits="".join(str(n) if n else "." for n in digits.masked_fill(ties, 0)[0].tolist()),
        frames=frames,
    )


def export(result, path):
    template = Path(__file__).with_name("sudoku_view.html").read_text()
    path.write_text(template.replace("/*TRACE*/", json.dumps(result, separators=(",", ":"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--puzzle", default=EXAMPLE)
    p.add_argument("--loops", type=int, default=CAP)
    p.add_argument("--html", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = solve(args.puzzle, loops=args.loops, record=bool(args.html))
    print("Verified solution" if result["solved"] else "Unresolved", "after", result["steps"], "loops")
    grid(result["digits"])
    if args.html:
        export(result, args.html)
