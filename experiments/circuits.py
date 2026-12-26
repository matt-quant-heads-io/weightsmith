"""Composable patches and matched interventions. Agents receive JSON, never live tensor handles."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from wsp.model import wsp_views
from wsp.program import construct

from .edits import apply


def _indices(bounds, size):
    if bounds is None:
        return slice(None)
    if len(bounds) != 2 or any(type(v) is not int for v in bounds) or not 0 <= bounds[0] < bounds[1] <= size:
        raise ValueError(f"expected a half-open subset of [0,{size})")
    return slice(*bounds)


def _array(x, dest):
    value = torch.as_tensor(x, dtype=dest.dtype, device=dest.device)
    if not torch.isfinite(value).all():
        raise ValueError("nonfinite operand")
    return value


def edit_matrix(weight, edit):
    """Write a rectangle, sparse coordinates or a low rank factorization in x @ W layout."""
    x = weight[_indices(edit.get("rows"), weight.shape[0]), _indices(edit.get("cols"), weight.shape[1])]
    if edit["kind"] == "rank":
        u, v = (_array(edit[k], x) for k in ("left", "right"))
        if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[0] or not 1 <= u.shape[1] <= 64:
            raise ValueError("rank factors must be [rows,rank] and [rank,cols] with rank <= 64")
        if (u.shape[0], v.shape[1]) != x.shape:
            raise ValueError("rank update shape mismatch")
        x.addmm_(u, v, alpha=edit.get("value", 1.0))
    elif edit["kind"] == "write":
        if ("entries" in edit) == ("values" in edit):
            raise ValueError("specify either entries or values")
        if "entries" in edit:
            seen = set()
            for row, col, value in edit["entries"]:
                if (
                    type(row) is not int
                    or type(col) is not int
                    or not 0 <= row < x.shape[0]
                    or not 0 <= col < x.shape[1]
                    or (row, col) in seen
                ):
                    raise ValueError("invalid or duplicate sparse coordinate")
                seen.add((row, col))
                x[row, col] = _array(value, x)
        else:
            values = _array(edit["values"], x)
            if values.ndim and values.shape != x.shape:
                raise ValueError(f"values must be scalar or shape {list(x.shape)}")
            x.copy_(values)
    else:
        raise ValueError("unknown edit kind")


@torch.no_grad()
def install(trainer, recipe, *, shuffled=False, gradients=None):
    """Validate on a private copy. Shuffling permutes each delta while preserving its norm."""
    original = wsp_views(trainer.net, trainer.cfg)
    staged = copy.copy(trainer)
    staged.net = copy.deepcopy(trainer.net)
    views = wsp_views(staged.net, trainer.cfg)
    if not 1 <= len(recipe) <= 16:
        raise ValueError("expected 1 to 16 patches")
    for patch in recipe:
        kind = patch["kind"]
        if kind == "program":
            names = patch["names"]
            if not names or len(set(names)) != len(names):
                raise ValueError("declare a unique list of matrices")
            result = construct(patch["source"], {n: views[n].cpu().numpy() for n in names})
            for name, value in result.items():
                views[name].copy_(torch.from_numpy(value))
        elif kind == "actions":
            apply(staged, patch["actions"], gradients)
        elif kind == "circuit":
            for edit in patch["edits"]:
                if edit["kind"] == "rank":
                    edit = dict(edit)
                    for side in ("left", "right"):
                        if isinstance(edit[side], dict):
                            a, b = _activation_pair(staged, **edit[side]["contrast"])
                            edit[side] = (a - b).reshape(-1, 1) if side == "left" else (a - b).reshape(1, -1)
                edit_matrix(views[edit["name"]], edit)
        else:
            raise ValueError(f"unknown patch {kind}")
    changes = []
    rng = torch.Generator().manual_seed(41027)
    for name, tensor in views.items():
        if torch.equal(tensor, original[name]):
            continue
        delta = tensor - original[name]
        if shuffled:
            order = torch.randperm(delta.numel(), generator=rng, device="cpu").to(delta.device)
            delta = delta.reshape(-1)[order].reshape_as(delta)
            tensor.copy_(original[name] + delta)
        norm = delta.norm().item()
        if not math.isfinite(norm) or not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite update to {name}")
        changes.append(dict(name=name, changed=int(delta.count_nonzero()), delta_norm=norm))
    if not changes:
        raise ValueError("program changed no weights")
    for change in changes:
        name = change["name"]
        original[name].copy_(views[name])
    return changes


@torch.enable_grad()
def rollout(trainer, candidate_net, stream, feedback, steps):
    """Branch with optimizer state and identical RNG. Report only aggregate feedback."""
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("steps must be within 1..100")
    if trainer.step + steps > min(trainer.schedule.steps, len(stream) // trainer.tokens_per_step):
        raise ValueError("rollout exceeds available training stream")
    if candidate_net is trainer.net:
        raise ValueError("stage a candidate first")

    def branch(net):
        devices = [trainer.device] if trainer.amp else []
        with torch.random.fork_rng(devices=devices):
            child = copy.deepcopy(trainer)
            child.net.load_state_dict(net.state_dict())
            scores = {}
            for i in range(1, steps + 1):
                child.update(stream)
                if i in (1, 25, steps):
                    scores[i] = child.evaluate(feedback)
            if not all(map(math.isfinite, scores.values())):
                raise FloatingPointError("rollout diverged")
            return scores

    original, trial = branch(trainer.net), branch(candidate_net)
    return dict(
        from_step=trainer.step,
        training_tokens=2 * steps * trainer.tokens_per_step,
        feedback_tokens=len(feedback),
        measurements=[
            dict(after=i, original=original[i], trial=trial[i], delta_nats=trial[i] - original[i])
            for i in trial
        ],
    )


@torch.no_grad()
def copy_batch(trainer, seed, pairs, distance, *, challenge):
    """Swap X and Y in A B X ... C D Y ... A B using new single-token symbols per pair."""
    c = trainer.cfg
    if challenge and pairs % 2:
        raise ValueError("the counterbalanced challenge needs an even number of pairs")
    if distance < 1 or distance + 9 > c.ctx or c.vocab_size < distance + 10 or not 1 <= pairs <= 512:
        raise ValueError("incompatible copy probe")
    rng = np.random.default_rng(seed)
    pool = np.setdiff1d(np.arange(2, c.vocab_size), [c.bos_id])
    ids = np.array([rng.choice(pool, size=distance + 6, replace=False) for _ in range(pairs)])
    prefix = np.column_stack([np.full(pairs, c.bos_id), ids, ids[:, :2]])
    if challenge:
        # Give the distractor the same final prefix token. Counterbalance the order so
        # neither a one-token match nor always taking the first successor suffices.
        prefix[:, 5] = prefix[:, 2]
        prefix[1::2, 1:7] = prefix[1::2, [4, 5, 6, 1, 2, 3]]
    other = prefix.copy()
    other[:, [3, 6]] = prefix[:, [6, 3]]
    batch = torch.as_tensor(np.concatenate([prefix, other]), device=trainer.device)
    answer = batch[:, 3]
    distractor = batch[:, 6]
    if challenge:
        answer = answer.clone()
        distractor = distractor.clone()
        answer[1::2], distractor[1::2] = batch[1::2, 6], batch[1::2, 3]
    return batch, answer, distractor


@torch.no_grad()
def induction(trainer, seed=2509, pairs=64, distance=12, *, challenge=False):
    """Measure the target against an exchanged continuation on both inputs."""
    batch, answer, distractor = copy_batch(trainer, seed, pairs, distance, challenge=challenge)
    logits = torch.cat([trainer.net(b)[:, -1].float().clone() for b in batch.split(16)])
    indices = torch.arange(len(batch), device=trainer.device)
    margin = logits[indices, answer] - logits[indices, distractor]
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite probe")
    return dict(
        pairs=pairs,
        distance=distance,
        challenge=challenge,
        mean_log_odds=float(margin.mean()),
        both_swaps_correct=float(((margin[:pairs] > 0) & (margin[pairs:] > 0)).float().mean()),
        target_top1=float((logits.argmax(1) == answer).float().mean()),
    )


@torch.no_grad()
def _activation_pair(trainer, first, second, layer):
    if not 0 <= layer < trainer.cfg.n_layer:
        raise ValueError("invalid layer")

    def residual(ids):
        x = trainer.net.emb(torch.tensor([[trainer.cfg.bos_id] + ids], device=trainer.device))
        for block in trainer.net.blocks[: layer + 1]:
            x = block(x)
        return x[0, -1]

    return residual(first), residual(second)


@torch.no_grad()
def contrast(trainer, first, second, layer, start=0, count=16):
    if not 0 <= start < trainer.cfg.d_model:
        raise ValueError("invalid channel")
    a, b = _activation_pair(trainer, first, second, layer)
    d = a - b
    return dict(
        layer=layer,
        cosine=float(F.cosine_similarity(a, b, dim=0)),
        difference_norm=float(d.norm()),
        largest_channels=d.abs().topk(min(8, len(d))).indices.tolist(),
        first=a[start : start + count].tolist(),
        second=b[start : start + count].tolist(),
        difference=d[start : start + count].tolist(),
    )


@torch.no_grad()
def ablate(trainer, layer, heads):
    if not 0 <= layer < trainer.cfg.n_layer or not heads:
        raise ValueError("invalid ablation")
    child = copy.copy(trainer)
    child.net = copy.deepcopy(trainer.net)
    child.muon = child.adam = None
    apply(child, [dict(matrix="wo", layers=[layer], heads=heads, op="scale", value=0.0)])
    return child
