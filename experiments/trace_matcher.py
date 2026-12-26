"""Locate changes along the protected two-token path on synthetic prompts, before and after training."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .circuits import copy_batch, install
from .induction import setup
from .persistence import configuration, restore


@torch.inference_mode()
def measure(trainer, batch, target, other):
    """Measure attention at the query position and the signal at each stage of the protected path."""
    net = trainer.net
    x = net.emb(batch)
    block = net.blocks[1]
    shape = (x.size(-1),)
    d = trainer.cfg.d_head

    def rms(v):
        return float(v.square().mean().sqrt())

    def norm(v):
        return F.rms_norm(v, shape)

    # With distinct probe IDs the correct successor has exactly one location.
    hits = batch == target[:, None]
    if not torch.all(hits.sum(1) == 1):
        raise ValueError("expected one occurrence of each target")
    locations = hits.long().argmax(1)
    before = net.blocks[0](x)
    q, k, _ = block.qkv(norm(before)).chunk(3, dim=-1)

    def rotate(h):
        return block.rot(F.rms_norm(h[:, None, :, :d], (d,)))

    # The last query attends to the entire prefix, with no future positions to mask.
    logits = rotate(q)[:, :, -1:] @ rotate(k).transpose(-2, -1) / math.sqrt(d)
    weights = logits[:, 0, 0].softmax(-1)
    after = block(before)
    result = norm(after)[:, -1, 145:193]
    head = net.head.weight[target, 145:193] - net.head.weight[other, 145:193]
    # In H, all other paths writing to the retrieval channels are fixed at zero in blocks 0 and 1.
    return dict(
        prompts=len(batch),
        correct_location=float((weights.argmax(1) == locations).float().mean()),
        mean_target_attention=float(weights.gather(1, locations[:, None]).mean()),
        embedding_rms=rms(x[:, -1]),
        first_block_rms=rms(before[:, -1]),
        second_block_rms=rms(after[:, -1]),
        shifted_code_rms=rms(before[:, -1, 49:97]),
        retrieval_rms=rms(after[:, -1, 97:145]),
        gate_output_rms=rms(after[:, -1, 145:193]),
        normalized_output_rms=rms(result),
        designated_margin=float((result * head).sum(1).mean()),
    )


def compare(root, data, seed):
    final, checkpoint = restore(data, root / str(seed) / "H", "cpu")
    start, _ = setup(data, seed, "cpu")
    install(start, configuration("H", json.loads((root / "decision.json").read_text()))[0])
    prompts = copy_batch(start, 11862, 128, 32, challenge=True)
    return dict(
        seed=seed,
        arm="H",
        checkpoint=checkpoint,
        initial=measure(start, *prompts),
        trained=measure(final, *prompts),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    args = p.parse_args()
    torch.set_num_threads(3)
    rows = [compare(args.out, args.data, s) for s in range(3)]
    (args.out / "matcher.json").write_text(json.dumps(rows, indent=2) + "\n")
