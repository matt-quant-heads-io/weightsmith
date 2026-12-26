"""LM50 circuit study. Freeze one recipe, replay it for each seed and compare with two controls."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from wsp.model import LM_50M, Config
from wsp.program import LANGUAGE
from wsp.trainer import Schedule, Trainer

from .agent import SYSTEM
from .circuit_agent import session
from .circuit_tools import CircuitLab
from .circuits import ablate, induction, install, rollout
from .run_lm50 import load_tokens, write
from .score_lm50 import test_losses
from .tools_lm50 import load_tokenizer

BRIEF = (
    SYSTEM.split("How to change weights")[0]
    + """
This is the LM50 induction study. Design ONE reproducible initialization that builds an actual match-and-copy
circuit before training. No pretrained donors. It must depend only on the initial matrices and analytic rules.
The goal is to improve learning on educational English by reusing earlier terms. We test fresh random tokens
A B X C D Y [random gap] A B, plus the same sequence with X and Y swapped. Favor the earlier successor of A B.
Mean paired log odds and fraction where both swaps go the right way are reported. A fixed token bias cannot
solve both. Preserve near-uniform initial predictions on unrelated text. The private test is a fresh 2,097,152
tokens. Development seed 42. The selected program is rerun unchanged on three new random initializations.

Use wsp_peek and wsp_info or wsp_inspect first. Use wsp_program to construct a structured circuit in several
weight matrices at once. The names array must contain every matrix read or written. emb [12288,512],
head [512,12288], L0.wq, L0.wk, L0.wv, L0.wo [512,512] etc. Head h uses columns 64*h:64*h+64
in q,k,v and the matching ROWS in wo. Matrix names have no suffix beyond wq,wk,wv,wo,w1,w2.
Use W['L0.wq'] etc. Distinct channels can hold a token code, a shifted code and a readout signal.
Earlier heads can be pointers to previous positions via a constant embedding channel with phase-shifted Q/K.
RoPE rotates each consecutive coordinate pair j by position*10000**(-2*j/64), j=0..31.
Consider slowly rotating coordinates for content matches across distances. Later heads can match context
stored at the earlier successor and use V and O to copy its identity toward the unembedding.
Inputs to blocks, queries and keys have RMS norm 1 after normalization. Scores are q @ k.T / 8.
Both wo AND the head start at zero. Connect the path to a nonzero readout. Changing Q and K alone has no
effect on logits. Avoid introducing a strong tendency to echo the current token. Use compact vectorized code.

A successful write, rank_update, program, circuit or apply stages a measured candidate (12 trial limit).
Omit parent to start from original or give a parent trial number to build on it. Diagnostics use the latest
successful trial. Inspect wsp_copy at multiple gaps, wsp_activations, and wsp_ablate on a programmed head.
Use wsp_rollout at 25 updates to compare learning on two disposable copies of the same state. Your second
rollout can go up to 100 steps. Feedback only. No future text, validation or test results shown.
Select a trial with both a measured ablation AND a rollout. Favor demonstrable paired copying and minimal
training harm. Report limitations honestly even if results are negative. Call wsp_finish alone.\n"""
    + LANGUAGE
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup(data, seed, device):
    manifest = json.loads((data / "manifest.json").read_text())
    cfg = Config(**LM_50M)
    if (manifest["vocab_size"], manifest["bos"], manifest["eos"], manifest["dtype"]) != (
        cfg.vocab_size,
        0,
        1,
        "<u2",
    ):
        raise ValueError("incompatible vocabulary")
    trainer = Trainer(cfg, Schedule(seed=seed), device, data_id=digest(data / "manifest.json"))
    return trainer, manifest


class Design(CircuitLab):
    def finish(self, trial, rationale):
        result = super().finish(trial, rationale)
        if not (result["rollouts"] and result["ablations"]):
            raise ValueError("choose a trial measured with both wsp_ablate and wsp_rollout")
        if not any(t["kind"] in ("program", "circuit") for t in result["recipe"]):
            raise ValueError("include a structured circuit")
        return result


def design(data, out, device, rollout_fn=None):
    trainer, m = setup(data, 42, device)
    lab = Design(
        trainer,
        load_tokenizer(data, m),
        load_tokens(data, m, "train"),
        load_tokens(data, m, "feedback"),
        rollout_fn=rollout_fn,
    )
    return session(lab, BRIEF, out)


def remote_rollout(data, recipe, steps, device="cuda"):
    trainer, m = setup(data, 42, device)
    candidate = copy.copy(trainer)
    candidate.net = copy.deepcopy(trainer.net)
    install(candidate, recipe)
    result = rollout(
        trainer,
        candidate.net,
        load_tokens(data, m, "train"),
        load_tokens(data, m, "feedback")[: 32 * trainer.cfg.ctx],
        steps,
    )
    result["probe"] = induction(candidate, pairs=32)
    return result


@torch.no_grad()
def conditioned(trainer):
    """Fixed, donor-free control based on Conditioned Initialization for Attention §3.3."""
    from wsp.model import wsp_views

    c = trainer.cfg
    views = wsp_views(trainer.net, c)
    g = torch.Generator().manual_seed(trainer.schedule.seed + 39177)
    for i in range(c.n_layer):
        for h in range(c.n_head):
            hslice = slice(h * c.d_head, (h + 1) * c.d_head)
            for key in ["wq", "wk"]:
                q, r = torch.linalg.qr(torch.randn(c.d_model, c.d_head, generator=g))
                views[f"L{i}.{key}"][:, hslice].copy_(q * torch.sign(torch.diag(r)))
            views[f"L{i}.wv"][:, hslice].copy_(torch.eye(c.d_model, c.d_head))


def match_groups(feedback, ctx):
    """Partition targets by whether a two-token suffix recurs, resetting within each document."""
    ids = feedback.tolist()
    group = np.zeros(len(ids), dtype="uint8")
    seen = {}
    start = 0
    for i, token in enumerate(ids):
        if i % ctx == 0 or ids[i - 1] == 1:
            seen.clear()
            start = i
        if i - start >= 2:
            key = (ids[i - 2], ids[i - 1])
            if key in seen:
                group[i] = 1 if token == seen[key] else 2
            seen[key] = token
    return group


def train(data, out, decision, arm, seed, device):
    trainer, m = setup(data, seed, device)
    stream = load_tokens(data, m, "train")
    validation = load_tokens(data, m, "validation")
    feedback = load_tokens(data, m, "feedback")
    group = match_groups(feedback, trainer.cfg.ctx)
    changes = []
    if arm == "B":
        conditioned(trainer)
    elif arm in ("C", "D"):
        recipe = json.loads(decision.read_text())["recipe"]
        changes = install(trainer, recipe, shuffled=arm == "D")
    elif arm != "A":
        raise ValueError("unknown arm")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    log = dict(
        arm=arm,
        seed=seed,
        data_id=trainer.data_id,
        changes=changes,
        train=[],
        validation=[],
        recipe_sha256=digest(decision) if arm in "CD" else None,
        probes=[],
        finished=False,
    )
    while True:
        step = trainer.step
        if step in (0, 25, 100, 500, 1000, 2400, 3000, 4000):
            loss = test_losses(trainer, feedback)
            by_suffix = {
                k: dict(tokens=int((group == j).sum()), nats=float(loss[group == j].mean(dtype=np.float64)))
                for j, k in enumerate(("novel", "repeat_hit", "repeat_miss"))
            }
            log["probes"].append(
                dict(
                    step=step,
                    feedback=by_suffix,
                    ambiguous=induction(trainer, seed=5081, distance=32, pairs=128, challenge=True),
                    **{f"gap{d}": induction(trainer, seed=9164, distance=d, pairs=128) for d in [4, 32, 96]},
                )
            )
        if step % 100 == 0:
            score = trainer.evaluate(validation)
            if not math.isfinite(score):
                raise FloatingPointError("nonfinite validation loss")
            row = dict(
                step=step, nats=score, tokens=step * trainer.tokens_per_step, elapsed=time.monotonic() - start
            )
            log["validation"].append(row)
            write(out / "log.json", log)
            print(arm, seed, json.dumps(row), flush=True)
        if step == trainer.schedule.steps:
            break
        log["train"].append(dict(step=step + 1, nats=trainer.update(stream)))
    trainer.save(out / "latest.pt")
    write(out / "checkpoint.json", dict(sha256=digest(out / "latest.pt")))
    log["finished"] = True
    write(out / "log.json", log)


def check_heads(data, out, device):
    """Disable each group of programmed heads on fresh seeds without training or reading text."""
    decision = json.loads((out / "decision.json").read_text())
    results = {}
    for seed in range(3):
        trainer, _ = setup(data, seed, device)
        install(trainer, decision["recipe"])
        results[seed] = {}
        for name, layer in (("intact", None), ("no_match", 1), ("no_shift", 0)):
            model = trainer if layer is None else ablate(trainer, layer, list(range(7)))
            results[seed][name] = induction(model, pairs=128, distance=32, seed=9164)
            del model
    write(out / "ablation.json", results)
    return results


def score(data, out, test, device):
    meta = json.loads((test / "test.json").read_text())
    if (
        meta["source_manifest"] != digest(data / "manifest.json")
        or digest(test / "test.bin") != meta["sha256"]
    ):
        raise ValueError("wrong test stream")
    tokens = np.memmap(test / "test.bin", dtype="<u2", mode="r")
    if len(tokens) != 2097152 or len(tokens) != meta["tokens"]:
        raise ValueError("wrong test length")
    log = json.loads((out / "log.json").read_text())
    actual = digest(out / "latest.pt")
    if not log["finished"] or actual != json.loads((out / "checkpoint.json").read_text())["sha256"]:
        raise ValueError("not locked")
    trainer, _ = setup(data, log["seed"], device)
    trainer.restore(out / "latest.pt")
    if trainer.step != trainer.schedule.steps:
        raise ValueError("incomplete training")
    losses = test_losses(trainer, tokens)
    losses.tofile(out / "test.losses")
    write(
        out / "test.json",
        dict(
            nats=float(losses.mean(dtype=np.float64)),
            checkpoint=actual,
            dataset=meta["sha256"],
            losses=digest(out / "test.losses"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["design", "train", "test", "ablate"])
    p.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    p.add_argument("--test", type=Path, default=Path("data/lm50/heldout2"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--arm", choices=list("ABCD"), default="A")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--decision", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.cmd == "design":
        design(args.data, args.out, args.device)
    elif args.cmd == "ablate":
        print(check_heads(args.data, args.out, args.device))
    elif args.cmd == "train":
        if args.arm in "CD" and args.decision is None:
            p.error("C and D require --decision")
        train(args.data, args.out, args.decision, args.arm, args.seed, args.device)
    else:
        score(args.data, args.out, args.test, args.device)
