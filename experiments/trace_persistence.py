"""Post-training diagnostic. Project each residual through the final readout on the synthetic pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .circuits import copy_batch
from .persistence import mute_matching_heads, restore


def margin_stats(margin):
    first, second = margin.chunk(2)
    return dict(log_odds=float(margin.mean()), both_swaps=float(((first > 0) & (second > 0)).float().mean()))


@torch.inference_mode()
def trace(trainer, batch, target, other, channels):
    """Split the readout margin exactly, using the same normalization for both terms."""
    net = trainer.net
    weight = net.head.weight[target] - net.head.weight[other]
    x = net.emb(batch)
    points = []
    for layer, block in enumerate(net.blocks):
        x = block(x)
        parts = F.rms_norm(x[:, -1], (x.shape[-1],)) * weight
        total = parts.sum(1)
        designated = parts[:, channels].sum(1)
        points.append(
            dict(
                layer=layer,
                all=margin_stats(total),
                designated=margin_stats(designated),
                other=margin_stats(total - designated),
            )
        )
    return points


def inspect(data, folder, seed, arm):
    trainer, checkpoint = restore(data, folder, "cpu")
    challenge = arm == "H"
    batch, target, other = copy_batch(trainer, 11862 if challenge else 31428, 128, 32, challenge=challenge)
    channels = slice(145, 193) if challenge else slice(128, 192)
    rows = trace(trainer, batch, target, other, channels)
    with mute_matching_heads(trainer, arm):
        disabled = trace(trainer, batch, target, other, channels)
    kind = "ambiguous" if challenge else "ordinary"
    observed = json.loads((folder / "log.json").read_text())["probes"][-1]
    errors = {}
    for mode, result in (("intact", rows), ("disabled", disabled)):
        error = abs(observed[mode][kind]["mean_log_odds"] - result[-1]["all"]["log_odds"])
        if not error <= 1e-3:
            raise ValueError(f"{mode} last layer disagrees with recorded margin by {error}")
        errors[mode] = error
    return dict(
        seed=seed,
        arm=arm,
        checkpoint=checkpoint,
        probe=kind,
        channels=[channels.start, channels.stop],
        final_margin_error=errors,
        disabled=disabled,
        layers=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    args = p.parse_args()
    torch.set_num_threads(3)
    rows = [inspect(args.data, args.out / str(seed) / arm, seed, arm) for seed in range(3) for arm in "PH"]
    (args.out / "readout.json").write_text(json.dumps(rows, indent=2) + "\n")
