"""Eight-arm study of protection, longer matching and confidence gating in LM50."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from wsp.model import wsp_views

from .circuits import induction, install
from .induction import digest, match_groups, setup
from .protection import WeightLocks
from .run_lm50 import load_tokens, write
from .score_lm50 import test_losses

ARMS = "AKPSLGHU"
LOCKED = "PSLGH"
PROBES = (0, 25, 100, 500, 1000, 2400, 3000, 4000)
DEFAULT = Path(__file__).resolve().parents[1] / "runs/2026-12-26-persistence/decision.json"


def configuration(arm, programs):
    if arm not in tuple(ARMS):
        raise ValueError("unknown arm")
    if arm == "A":
        return [], []
    if arm in "KP":
        # The original writes (including zeros) plus the token codes used for the readout.
        regions = [dict(matrix=m, layers=[0, 1]) for m in ("wq", "wk", "wv", "wo")]
        regions.extend([dict(matrix="emb", cols=[0, 64]), dict(matrix="head", rows=[128, 192])])
        return programs["original"], regions if arm == "P" else []
    recipe = list(programs["base"])
    if arm in "LHU":
        recipe.extend(programs["long"])
    if arm in "GHU":
        recipe.extend(programs["gate"])
    if arm == "U":
        return recipe, []
    regions = [dict(matrix="emb", cols=[0, 193]), dict(matrix="head", rows=[97, 193])]
    regions.extend(dict(matrix=m, layers=[0, 1], heads=[0, 1]) for m in ("wq", "wk", "wv", "wo"))
    # Preserve the first two blocks' scratch channels against writes from other heads and neurons.
    regions.extend(
        [
            dict(matrix="wo", layers=[0, 1], rows=[128, 512], cols=[0, 193]),
            dict(matrix="w2", layers=[0], cols=[0, 193]),
            dict(matrix="w1", layers=[1], cols=[0, 96]),
            dict(matrix="w2", layers=[1], rows=[0, 96]),
            dict(matrix="w2", layers=[1], rows=[96, 2048], cols=[0, 193]),
        ]
    )
    return recipe, regions


@contextmanager
def mute_matching_heads(trainer, arm):
    # Keep the uniform reference head. Only suppress the matching output contribution.
    n = 7 if arm in "KP" else 1
    rows = wsp_views(trainer.net, trainer.cfg)["L1.wo"][: n * trainer.cfg.d_head]
    saved = rows.clone()
    try:
        rows.zero_()
        yield
    finally:
        rows.copy_(saved)


@torch.no_grad()
def probe(trainer, arm, locks, feedback, group):
    locks.verify()
    losses = test_losses(trainer, feedback)

    def paired():
        return dict(
            ordinary=induction(trainer, seed=31428, distance=32, pairs=128),
            ambiguous=induction(trainer, seed=11862, distance=32, pairs=128, challenge=True),
        )

    intact = paired()
    with mute_matching_heads(trainer, arm):
        disabled = paired()
    locks.verify()
    return dict(
        step=trainer.step,
        intact=intact,
        disabled=disabled,
        feedback=float(losses.mean(dtype=np.float64)),
        groups={
            name: dict(nats=float(losses[group == i].mean(dtype=np.float64)), tokens=int((group == i).sum()))
            for i, name in enumerate(("novel", "repeat_hit", "repeat_miss"))
        },
    )


def train(data, out, decision, arm, seed, device):
    trainer, manifest = setup(data, seed, device)
    stream, feedback, validation = [
        load_tokens(data, manifest, k) for k in ("train", "feedback", "validation")
    ]
    group = match_groups(feedback, trainer.cfg.ctx)
    recipe, regions = configuration(arm, json.loads(decision.read_text()))
    changes = install(trainer, recipe) if recipe else []
    locks = WeightLocks(trainer, regions)
    out.mkdir(parents=True, exist_ok=False)
    log = dict(
        arm=arm,
        seed=seed,
        data_id=trainer.data_id,
        changes=changes,
        regions=regions,
        protected=locks.size,
        recipe_sha256=digest(decision) if recipe else None,
        train=[],
        validation=[],
        probes=[],
        finished=False,
    )
    start = time.monotonic()
    while True:
        step = trainer.step
        if step in PROBES:
            log["probes"].append(probe(trainer, arm, locks, feedback, group))
        if not step % 100:
            locks.verify()
            nats = trainer.evaluate(validation)
            if not math.isfinite(nats):
                raise FloatingPointError("validation diverged")
            row = dict(
                step=step, tokens=step * trainer.tokens_per_step, nats=nats, elapsed=time.monotonic() - start
            )
            log["validation"].append(row)
            write(out / "log.json", log)
            print(arm, seed, row, flush=True)
        if step == trainer.schedule.steps:
            break
        log["train"].append(dict(step=step + 1, nats=locks.update(stream)))
    # An inference checkpoint contains every parameter, with no optimizer state.
    path = out / "latest.pt"
    torch.save(
        dict(
            net=trainer.net.state_dict(),
            arm=arm,
            seed=seed,
            step=step,
            data_id=trainer.data_id,
            recipe_sha256=log["recipe_sha256"],
        ),
        path,
    )
    write(out / "checkpoint.json", dict(sha256=digest(path)))
    log["finished"] = True
    write(out / "log.json", log)


def restore(data, out, device):
    log = json.loads((out / "log.json").read_text())
    checkpoint = digest(out / "latest.pt")
    if not log["finished"] or checkpoint != json.loads((out / "checkpoint.json").read_text())["sha256"]:
        raise ValueError("checkpoint is not locked")
    trainer, _ = setup(data, log["seed"], device)
    payload = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
    if (
        any(payload[k] != log[k] for k in ("arm", "seed", "data_id", "recipe_sha256"))
        or payload["data_id"] != trainer.data_id
        or payload["step"] != trainer.schedule.steps
    ):
        raise ValueError("checkpoint metadata mismatch")
    trainer.net.load_state_dict(payload["net"])
    trainer.step = payload["step"]
    return trainer, checkpoint


def score(data, out, test, device):
    meta = json.loads((test / "test.json").read_text())
    if (
        meta["source_manifest"] != digest(data / "manifest.json")
        or not meta.get("excluded_test_ids")
        or digest(test / "test.bin") != meta["sha256"]
        or meta["tokens"] != 2097152
    ):
        raise ValueError("invalid test stream")
    tokens = np.memmap(test / "test.bin", dtype="<u2", mode="r")
    if len(tokens) != meta["tokens"]:
        raise ValueError("wrong length")
    trainer, checkpoint = restore(data, out, device)
    losses = test_losses(trainer, tokens)
    losses.tofile(out / "test.losses")
    write(
        out / "test.json",
        dict(
            nats=float(losses.mean(dtype=np.float64)),
            checkpoint=checkpoint,
            dataset=meta["sha256"],
            losses=digest(out / "test.losses"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["train", "test"])
    p.add_argument("--arm", choices=tuple(ARMS), default="A")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--decision", type=Path, default=DEFAULT)
    p.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    p.add_argument("--test", type=Path, default=Path("data/lm50/heldout3"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.phase == "train":
        train(args.data, args.out, args.decision, args.arm, args.seed, args.device)
    else:
        score(args.data, args.out, args.test, args.device)
