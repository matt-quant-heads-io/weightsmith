"""Inspect a frozen program on ambiguous prompts. No corpus, training, API key or GPU needed."""

import argparse
import json

import torch

from wsp.model import LM_50M, Config
from wsp.trainer import Schedule, Trainer

from .circuits import induction, install
from .persistence import ARMS, DEFAULT, configuration, mute_matching_heads
from .protection import WeightLocks


def demo(arm, pairs, seed, device):
    model = Trainer(Config(**LM_50M), Schedule(seed=seed), device, data_id="synthetic")
    recipe, regions = configuration(arm, json.loads(DEFAULT.read_text()))
    if recipe:
        install(model, recipe)
    locks = WeightLocks(model, regions)
    print(f"{arm}   {locks.size:,} protected weights   {pairs} prompt pairs   gap 32   seed {seed}")

    def measure(label):
        rows = []
        for challenge in [False, True]:
            result = induction(
                model, seed=11862 if challenge else 31428, pairs=pairs, distance=32, challenge=challenge
            )
            print(
                f"{label:18} {'ambiguous' if challenge else 'ordinary':11}  {result['both_swaps_correct']:6.1%} paired   {result['target_top1']:6.1%} top-1   {result['mean_log_odds']:+6.3f} log odds",
                flush=True,
            )
            rows.append(result)
        return rows

    intact = measure("Intact")
    with mute_matching_heads(model, arm):
        muted = measure("Matching off")
    locks.verify()
    return intact, muted


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=tuple(ARMS), default="H")
    p.add_argument(
        "--pairs", type=int, default=16, help="Positive even number up to 512. Use 128 for the full check."
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if not 2 <= args.pairs <= 512 or args.pairs % 2:
        p.error("--pairs must be even and between 2 and 512")
    torch.set_num_threads(2)
    demo(args.arm, args.pairs, args.seed, args.device)
