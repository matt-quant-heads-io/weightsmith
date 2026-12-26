"""Compile a vocabulary of directed associations into ordinary LM50 weights.

All edits are data. The resulting student is a plain ByteGPT, including at the
question/answer boundary. The fast development evaluator exploits zeros in it.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from wsp.model import wsp_views

from .arc import NO, SEED, YES, encode
from .induction import setup
from .score_arc import DEFAULT
from .tools_lm50 import load_tokenizer

CAPACITY = 248
DC, SEP, POST, SCORE = 508, 509, 510, 511
ANCHOR = 128.0
RMS = math.sqrt(ANCHOR**2 / 512)
QGAIN, AGAIN = 60.0, 20.0
GATE = 0.57
SCALE = 5.0
LOGIT = 0.2
FIELDS = {"name", "q", "a", "layer", "strength", "mod", "send", "read", "slot"}


def build(data=DEFAULT.parent):
    trainer, m = setup(Path(data), SEED, "cpu")
    tok = load_tokenizer(data, m)
    if encode(tok, "yes") != [YES] or encode(tok, "no") != [NO]:
        raise ValueError("wrong vocabulary")
    return trainer, tok


def pieces(tok, text):
    """One unit per term. Accept a literal token ID or the first BPE of a word."""
    ids = set()
    if not isinstance(text, str) or not text.strip() or len(text) > 720:
        raise ValueError("expected space separated words, * or token IDs")
    for word in text.split():
        if word.startswith("#") and word[1:].isdecimal():
            i = int(word[1:])
        else:
            i = encode(tok, word)[0]
        if not 2 <= i < 12288:
            raise ValueError("reserved or invalid token")
        ids.add(i)
    if len(ids) > 72:
        raise ValueError("use at most 72 distinct BPEs per side")
    return sorted(ids)


def validate(tok, program):
    """Return the effective feature table. A reference follows its source on future revisions."""
    indices = {}
    for slot, rule in program.items():
        if type(slot) is not int or not 1 <= slot <= CAPACITY or not isinstance(rule, dict):
            raise ValueError("invalid slot")
        if set(rule) - FIELDS or {"q", "a", "name", "layer", "strength"} - set(rule):
            missing = sorted({"q", "a", "name", "layer", "strength"} - set(rule))
            extra = sorted(set(rule) - FIELDS)
            raise ValueError(f"invalid circuit {slot}, missing {missing}, unrecognized {extra}")
        if not isinstance(rule["name"], str) or not 1 <= len(rule["name"]) <= 64:
            raise ValueError("invalid name")
        for field, lo, hi in [
            ("layer", 2, 11),
            ("mod", -CAPACITY, CAPACITY),
            ("read", -4, 4),
            ("send", 0, 4),
        ]:
            n = rule.get(field, 0)
            if type(n) is not int or not lo <= n <= hi:
                raise ValueError("invalid " + field)
        beta = rule["strength"]
        if type(beta) not in (float, int) or not 0.05 <= abs(beta) <= 3:
            raise ValueError("use a nonzero strength of magnitude 0.05 through 3")
        for side in ["q", "a"]:
            t = rule[side]
            if t != "*":
                indices[slot, side] = pieces(tok, t)
        mod = rule.get("mod", 0)
        if mod and (abs(mod) not in program or program[abs(mod)]["q"] == "*"):
            raise ValueError("mod must name an existing question feature")
        if rule.get("read") and not any(
            r.get("send") == abs(rule["read"]) and r["layer"] < rule["layer"] for r in program.values()
        ):
            raise ValueError("read requires an earlier layer writing that bus")
    return indices


def patch(tok, program, edits):
    if not isinstance(edits, list) or not 1 <= len(edits) <= 4:
        raise ValueError("submit one to four edits")
    new = program.copy()
    ids = []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("edit must be an object")
        rule = edit.copy()
        if rule.get("remove") is False:
            rule.pop("remove")
        slot = rule.pop("slot", 0)
        if type(slot) is not int or slot < 0:
            raise ValueError("slot is a positive integer or zero to add")
        if not slot:
            slot = next((i for i in range(1, CAPACITY + 1) if i not in new), None)
            if not slot:
                raise ValueError("all slots in use, revise an existing one")
        elif slot not in new:
            raise ValueError("use slot 0 to add")
        if slot in ids:
            raise ValueError("specify each slot only once")
        ids.append(slot)
        if rule == {"remove": True}:
            if slot not in new:
                raise ValueError("missing slot")
            del new[slot]
        else:
            new[slot] = {**new.get(slot, {}), **rule}
    validate(tok, new)
    return new, ids


@torch.no_grad()
def initialize(trainer):
    """Start from the same content-free circuit in both arms. No corpus or pretrained parameters."""
    w = wsp_views(trainer.net, trainer.cfg)
    for v in w.values():
        v.zero_()
    w["emb"][:, DC] = ANCHOR
    w["emb"][1, SEP] = 1.0
    w["L0.wq"][DC, 62] = 1 / ANCHOR * RMS
    w["L0.wk"][SEP, 62] = RMS
    w["L0.wv"][SEP, 0] = RMS
    w["L0.wo"][0, POST] = 1.0
    for head in range(8):
        j = 64 * head + 62
        direction = 1.0 if head < 4 else -1.0
        w["L1.wq"][DC, j] = RMS / ANCHOR
        w["L1.wk"][DC, j] = direction * RMS / ANCHOR
        w["L1.wk"][POST, j] = -2 * direction * RMS
    w["head"][SCORE, YES] = RMS * LOGIT
    return w


def signal(slot, side):
    return slot - 1 + (256 if side == "a" else 0)


def _clear(w, slot, rule):
    for side in ["q", "a"]:
        j = signal(slot, side)
        w["emb"][:, j] = 0
        w["L1.wv"][j, j] = 0
        w["L1.wo"][j, j] = 0
        w["L1.w1"][:, 2 * j : 2 * j + 2] = 0
        w["L1.w2"][2 * j : 2 * j + 2, j] = 0
    i = rule["layer"]
    w[f"L{i}.w1"][:, slot - 1] = 0
    w[f"L{i}.w2"][slot - 1] = 0


def _write(w, slot, rule, indices):
    i = rule["layer"]
    incoming = w[f"L{i}.w1"][:, slot - 1]
    outgoing = w[f"L{i}.w2"][slot - 1]
    bias = -GATE
    for side, gain in [("q", QGAIN), ("a", AGAIN)]:
        if rule[side] == "*":
            bias += 0.5
            continue
        j = signal(slot, side)
        w["emb"][indices[slot, side], j] = 1.0
        w["L1.wv"][j, j] = RMS
        w["L1.wo"][j, j] = gain
        # The residual and these two units implement x - (x_+^2 - (x-1)_+^2)/2.
        w["L1.w1"][j, 2 * j : 2 * j + 2] = RMS
        w["L1.w1"][DC, 2 * j + 1] = -RMS / ANCHOR
        w["L1.w2"][2 * j, j] = -0.5
        w["L1.w2"][2 * j + 1, j] = 0.5
        incoming[j] = RMS
    mod = rule.get("mod", 0)
    if mod:
        incoming[signal(abs(mod), "q")] += math.copysign(RMS, mod)
        if mod > 0:
            bias -= 0.5
    read = rule.get("read", 0)
    if read:
        incoming[503 + abs(read)] += math.copysign(0.5 * RMS, read)
        if read > 0:
            bias -= 0.5
    incoming[DC] += bias * RMS / ANCHOR
    dest = 503 + rule["send"] if rule.get("send") else SCORE
    outgoing[dest] = rule["strength"] * SCALE


@torch.no_grad()
def transition(w, tok, old, new):
    """Remove stale writes before changing layer, word set, or bus."""
    indices = validate(tok, new)
    changed = sorted(i for i in old.keys() | new.keys() if old.get(i) != new.get(i))
    for i in changed:
        if i in old:
            _clear(w, i, old[i])
        if i in new:
            _write(w, i, new[i], indices)


def materialize(tok, w, rules):
    new = {int(k): v for k, v in rules.items()}
    transition(w, tok, {}, new)
    return new


def matrix_window(w, name, row=0, col=0, rows=4, cols=8):
    if (
        name not in w
        or not 0 <= row < w[name].shape[0]
        or not 0 <= col < w[name].shape[1]
        or not 1 <= rows <= 16
        or not 1 <= cols <= 16
    ):
        raise ValueError("invalid weight window")
    v = w[name]
    return dict(
        name=name,
        shape=list(v.shape),
        row=row,
        col=col,
        norm=float(v.norm()),
        values=v[row : row + rows, col : col + cols].tolist(),
    )


class Pool:
    """Specialize causal attention at the final position to the two groups of identical heads.

    Only block zero needs every position. Its sole nonzero key is at SEP.
    Block one is the last attention write, so its answer marker suffices.
    """

    def __init__(self, questions):
        self.q = questions
        self.n = len(questions.sequences)
        lengths = torch.tensor([len(s) for s in questions.sequences])
        sep = torch.tensor([s.index(1) for s in questions.sequences])
        t = torch.arange(int(lengths.max()))[None, :]
        self.mask = t < lengths[:, None]
        self.offsets = lengths.cumsum(0) - lengths
        self.tokens = torch.tensor([k for s in questions.sequences for k in s])
        theta = 10000.0 ** (-62 / 64)
        # RMS normalization of nonzero one-coordinate heads includes float32 epsilon.
        eps = torch.finfo(torch.float32).eps
        self.cos = ((lengths[:, None] - 1 - t) * theta).cos()
        self.sc0 = ((t - sep[:, None]) * theta).cos()
        self.after = (t >= sep[:, None]) & self.mask
        self.lengths = lengths
        self.pos = t
        self.eps = eps

    @torch.inference_mode()
    def forward(self, w, *, diagnostics=False):
        e = w["emb"]
        norm = (e.square().mean(1) + self.eps).sqrt()
        n = torch.ones_like(self.cos)
        n[self.mask] = norm[self.tokens]

        def head(x):
            return x * (x.square() / 64 + self.eps).rsqrt()

        q0 = head(w["L0.wq"][DC, 62] * ANCHOR / n)
        k0 = head(w["L0.wk"][SEP, 62] / norm[1])
        p = (q0 * k0 * self.sc0 / 8).exp()
        post = (
            torch.where(self.after, p / (p + self.pos), 0.0)
            * w["L0.wv"][SEP, 0]
            / norm[1]
            * w["L0.wo"][0, POST]
        )
        norm1 = (n.square() + post.square() / 512).sqrt()
        end = torch.arange(self.n), self.lengths - 1
        x = e[0].expand(self.n, -1).clone()
        x[:, POST] = post[end]
        for lo in (0, 256):
            k = lo + 62
            q1 = head((w["L1.wq"][DC, k] * ANCHOR) / norm1[end])[:, None]
            key = head((w["L1.wk"][DC, k] * ANCHOR + w["L1.wk"][POST, k] * post) / norm1)
            att = (q1 * key * self.cos / 8).masked_fill(~self.mask, float("-inf")).softmax(1)
            sl = slice(lo, lo + CAPACITY)
            pooled = F.embedding_bag(
                self.tokens,
                e[:, sl].contiguous(),
                self.offsets,
                mode="sum",
                per_sample_weights=(att / norm1)[self.mask],
            )
            x[:, sl] += pooled * w["L1.wv"].diagonal()[sl] * w["L1.wo"].diagonal()[sl]
        d = F.rms_norm(x, (512,))
        j = torch.arange(504)
        a = d[:, j] * w["L1.w1"][j, 2 * j]
        b = d[:, j] * w["L1.w1"][j, 2 * j + 1] + d[:, DC, None] * w["L1.w1"][DC, 2 * j + 1]
        x[:, j] += a.relu().square() * w["L1.w2"][2 * j, j] + b.relu().square() * w["L1.w2"][2 * j + 1, j]
        if diagnostics:
            writes = torch.zeros((self.n, CAPACITY))
            features = x.clone()
        for layer in range(2, 12):
            out = w[f"L{layer}.w2"][:CAPACITY, 504:]
            ids = out.ne(0).any(dim=1).nonzero().flatten()
            if len(ids) == 0:
                continue
            hidden = (F.rms_norm(x, (512,)) @ w[f"L{layer}.w1"][:, ids]).relu().square()
            x[:, 504:] += hidden @ out[ids]
            if diagnostics:
                writes[:, ids] = hidden * out[ids].sum(dim=1)
        logits = F.rms_norm(x, (512,)) @ w["head"][:, [YES, NO]]
        values = logits[:, 0] - logits[:, 1]
        if not values.isfinite().all():
            raise ValueError("nonfinite score")
        result = self.q.group(values.numpy())
        return (result, features, writes) if diagnostics else result
