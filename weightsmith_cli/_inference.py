"""Portable CPU inference for the two published student architectures.

Matrices use x @ W, as in wsp.model. The wheel carries only numeric recipes,
the ARC tokenizer and local UI assets. See scripts/export_cli_weights.py.
"""

import gzip
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).with_name("assets")
PUZZLE = (
    ".....4....4.37.1..7..61........5..8.4....73..1.9..3..5.7.2...196....12....2......"
)
QUESTION = "Which object gives Earth sunlight?"
CHOICES = ["the moon", "the sun", "a leaf"]


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _expand(sparse):
    out = {}
    for key, (shape, idx, values) in sparse.items():
        a = np.zeros(shape, dtype=np.float32)
        a.flat[idx] = values
        out[key] = a
    return out


def load(task, arm="feedback", round=200):
    if task == "sudoku":
        return _expand(json.loads((ASSETS / "sudoku.json").read_bytes())), None
    if task != "arc" or arm not in ("feedback", "control"):
        raise ValueError("use task sudoku or arc and arm feedback or control")
    integer(round, 0, 200, "round")
    with gzip.open(ASSETS / "arc.json.gz") as f:
        data = json.load(f)
    w = _expand(data["base"])
    for changes in data[arm][:round]:
        for key, (idx, values) in changes.items():
            w[key].flat[idx] = values
    return w, (data["tokenizer"], data["yes"], data["no"])


def _softmax(x):
    x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def _units(board):
    x = board.reshape(9, 9)
    return np.concatenate(
        (x, x.T, x.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9))
    )


def puzzle_ids(puzzle):
    if not isinstance(puzzle, str):
        raise TypeError("provide the puzzle as a quoted string")
    s = "".join(puzzle.split()).replace(".", "0")
    if len(s) != 81 or not set(s) <= set("0123456789"):
        raise ValueError("use 81 digits in row order, with 0 or . for blanks")
    ids = np.array(list(s), dtype=int)
    for unit in _units(ids):
        given = unit[unit != 0]
        if np.unique(given).size != given.size:
            raise ValueError("conflicting givens")
    return ids


def _sudoku_step(x, w):
    for i in range(5):
        p = f"L{i}."
        if p + "q" in w:
            q, k, v = [
                (x @ w[p + key]).reshape(81, -1, 16).transpose(1, 0, 2) for key in "qkv"
            ]
            att = _softmax((q @ k.transpose(0, 2, 1)) / 4)
            x = x + (att @ v).transpose(1, 0, 2).reshape(81, -1) @ w[p + "o"]
        x = x + (
            np.maximum(x @ w[p + "up"] + w[p + "b"], 0) @ w[p + "down"] + w[p + "c"]
        )
    return x


def sudoku(w, puzzle=PUZZLE, loops=512):
    integer(loops, 1, 40000, "loops")
    given = puzzle_ids(puzzle)
    x = w["emb"][given] + w["pos"]
    stationary = False
    with np.errstate(over="raise", invalid="raise"):
        for count in range(1, loops + 1):
            prev = x
            x = _sudoku_step(x, w)
            if np.array_equal(x, prev):
                stationary = True
                break
        logits = x @ w["head"]
    digits = np.argmax(logits, axis=1) + 1
    digits[(logits == logits.max(axis=1, keepdims=True)).sum(axis=1) > 1] = 0
    solved = (
        stationary
        and np.all((given == 0) | (digits == given))
        and np.all(np.sort(_units(digits), axis=1) == np.arange(1, 10))
    )
    return {
        "solved": bool(solved),
        "steps": count,
        "stationary": stationary,
        "digits": "".join(str(i) if i else "." for i in digits),
    }


def _rms(x):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + np.finfo(np.float32).eps)


def _score(w, ids, yes, no):
    # Same pre-norm, query/key normalization, rotary pairs and squared ReLU
    # as LM_50M. Compute the two readout columns used by experiments.arc.
    t = len(ids)
    x = w["emb"][ids]
    inv = 1 / (10000 ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
    theta = np.outer(np.arange(t, dtype=np.float32), inv)
    c, s = np.cos(theta), np.sin(theta)
    mask = np.triu(np.ones((t, t), dtype=bool), 1)

    def rotate(a):
        a = _rms(a)
        even, odd = a[..., ::2], a[..., 1::2]
        return np.stack((even * c - odd * s, even * s + odd * c), axis=-1).reshape(
            8, t, 64
        )

    for i in range(12):
        p = f"L{i}."
        h = _rms(x)
        q, k, v = [
            (h @ w[p + key]).reshape(t, 8, 64).transpose(1, 0, 2)
            for key in ("wq", "wk", "wv")
        ]
        scores = rotate(q) @ rotate(k).transpose(0, 2, 1) / 8
        scores[:, mask] = -np.inf
        x = x + (_softmax(scores) @ v).transpose(1, 0, 2).reshape(t, 512) @ w[p + "wo"]
        x = x + np.maximum(_rms(x) @ w[p + "w1"], 0) ** 2 @ w[p + "w2"]
    logits = _rms(x[-1]) @ w["head"][:, [yes, no]]
    return round(float(logits[0] - logits[1]), 4)


def arc(w, vocabulary, question=QUESTION, choices=None):
    from tokenizers import Tokenizer

    if choices is None:
        choices = CHOICES
    if not isinstance(choices, list) or not 2 <= len(choices) <= 32:
        raise ValueError("supply 2 to 32 answer choices")
    tok, yes, no = vocabulary
    tokenizer = Tokenizer.from_str(json.dumps(tok))

    def encode(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("the question and each choice must be nonempty strings")
        return tokenizer.encode(" " + text.strip().lower()).ids

    q = encode(question)
    out = []
    for answer in choices:
        ids = [0, *q, 1, *encode(answer), 0]
        if len(ids) > 1024:
            raise ValueError("question and choice exceed the 1,024-token context")
        with np.errstate(over="raise", invalid="raise"):
            out.append({"option": answer, "score": _score(w, ids, yes, no)})
    best = max(o["score"] for o in out)
    for o in out:
        o["top"] = o["score"] == best
    return {"question": question, "choices": out}
