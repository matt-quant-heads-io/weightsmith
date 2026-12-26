"""Fifty edits versus fifty AdamW updates, then the same two continuations. No API access."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from .qa_train import STEPS, batches
from .repeat_train import LR, PAIRS, rate, test_pair, train_pair, triple_batches

ROUNDS = 50
ARMS = ("program", "matched", "hybrid3", "restart3", "hybrid16", "restart16")


def schedule(order, arm):
    if arm not in ARMS:
        raise ValueError("unexpected training arm")
    if arm == "program":
        return []
    if arm == "matched":
        return triple_batches(order, steps=ROUNDS)
    if arm.endswith("16"):
        return batches(order, "scratch")
    return triple_batches(order, offset=ROUNDS)


def learning_rate(i, n):
    if n == STEPS:
        return rate(i, n)
    if n != ROUNDS or not 1 <= i <= n:
        raise ValueError("mismatched schedule")
    warmup = n // 10
    if i <= warmup:
        return LR * i / warmup
    return LR * (0.1 + 0.45 * (1 + math.cos(math.pi * (i - warmup) / (n - warmup))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["train", "test"])
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pair", type=int, required=True, choices=PAIRS)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase == "train":
        train_pair(
            args.data, args.out, args.pair, args.device, arms=ARMS, make_batches=schedule, lr_at=learning_rate
        )
    else:
        test_pair(args.data, args.out, args.pair, args.device, arms=ARMS)
