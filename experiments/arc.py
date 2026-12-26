"""ARC-Easy multiple-choice scoring for an untrained LM50. Every candidate runs independently."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from .induction import digest

REVISION = "210d026faf9955653af8916fad021475a3f00453"
HASHES = {
    "challenge": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    "train": "b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5",
    "validation": "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74",
    "test": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
}
YES, NO = 10180, 718
SEED = 74


def weight_digest(trainer):
    """Fingerprint the actual student, independent of how many patches produced it."""
    sha = hashlib.sha256()
    for value in trainer.net.state_dict().values():
        sha.update(value.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def records(folder, split):
    import pyarrow.parquet as pq

    path = folder / (split + ".parquet")
    if digest(path) != HASHES[split]:
        raise ValueError("unexpected ARC data revision")
    rows = []
    for row in pq.read_table(path).to_pylist():
        choices = row["choices"]
        rows.append(
            dict(
                id=row["id"],
                question=row["question"],
                answers=choices["text"],
                gold=choices["label"].index(row["answerKey"]),
            )
        )
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("repeated question ID")
    return rows


def encode(tok, text):
    return tok.encode(" " + text.strip().lower()).ids


class Questions:
    def __init__(self, tok, rows):
        self.rows = rows
        self.sequences = []
        self.index = [0]
        self.gold = []
        self.stats = []
        if not rows:
            raise ValueError("at least one question is required")
        for row in rows:
            if len(row["answers"]) < 2:
                raise ValueError("at least two choices are required")
            q = encode(tok, row["question"])
            answers = [encode(tok, a) for a in row["answers"]]
            for a in answers:
                self.sequences.append([0] + q + [1] + a + [0])
            self.gold.append(row["gold"])
            self.index.append(len(self.sequences))
            self.stats.append((q, answers))
        if max(map(len, self.sequences)) > 1024:
            raise ValueError("prompt exceeds context length")
        self.order = sorted(range(len(self.sequences)), key=lambda i: len(self.sequences[i]))

    def group(self, values):
        return [
            values[start:stop].tolist() for start, stop in zip(self.index[:-1], self.index[1:], strict=True)
        ]


@torch.inference_mode()
def rank(trainer, questions, *, fast=True, batch=64):
    """Compute only the two required logits. During design, skip exact identity residual blocks."""
    net = trainer.net
    layers = [
        b
        for b in net.blocks
        if not fast or bool(b.proj.weight.count_nonzero()) or bool(b.out.weight.count_nonzero())
    ]
    head = net.head.weight[[YES, NO]]
    values = torch.empty(len(questions.sequences), device=trainer.device)
    if fast and not head.count_nonzero():
        return questions.group(values.zero_().cpu().numpy())
    for begin in range(0, len(questions.order), batch):
        ids = questions.order[begin : begin + batch]
        tokens = [questions.sequences[i] for i in ids]
        n = len(tokens[-1])
        x = torch.tensor([s + [0] * (n - len(s)) for s in tokens], device=trainer.device)
        end = torch.tensor([len(s) - 1 for s in tokens], device=trainer.device)
        pos = torch.arange(len(ids), device=trainer.device)
        h = net.emb(x)
        for b in layers:
            h = b(h)
        last = F.rms_norm(h[pos, end], (h.size(-1),))
        logits = F.linear(last, head)
        values[ids] = logits[:, 0] - logits[:, 1]
    if not torch.isfinite(values).all():
        raise FloatingPointError("nonfinite choice scores")
    return questions.group(values.cpu().numpy())


def item(scores, gold):
    scores = np.array(scores, dtype=float)
    top = scores == scores.max()
    ties = int(top.sum())
    credit = float(top[gold]) / ties
    return dict(
        credit=credit,
        strict=bool(top[gold] and ties == 1),
        tied=bool(ties > 1),
        first=int(scores.argmax()) == gold,
        margin=float(scores[gold] - np.delete(scores, gold).max()),
        nll=float(np.logaddexp.reduce(scores) - scores[gold]),
    )


def summary(questions, values):
    rows = [item(v, g) for v, g in zip(values, questions.gold, strict=True)]

    def stats(ids):
        group = [rows[i] for i in ids]
        return dict(
            n=len(group),
            accuracy=sum(x["credit"] for x in group) / len(group),
            strict_correct=sum(x["strict"] for x in group),
            ties=sum(x["tied"] for x in group),
            first_accuracy=sum(x["first"] for x in group) / len(group),
            nats=sum(x["nll"] for x in group) / len(group),
            mean_margin=sum(x["margin"] for x in group) / len(group),
        )

    groups = {}
    for i in range(len(questions.rows)):
        key = "short" if max(map(len, questions.stats[i][1])) <= 6 else "long"
        groups.setdefault(key, []).append(i)
    return dict(**stats(range(len(rows))), choice_length={k: stats(ids) for k, ids in groups.items()})
