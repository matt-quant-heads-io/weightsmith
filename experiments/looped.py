"""Task-independent recurrent transformer. Receives only integer input symbols and weight matrices."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from wsp.program import construct


def compile_block(source, *, width, hidden, heads, length=81, vocab=10, classes=9):
    if not (
        8 <= width <= 512
        and 1 <= len(hidden) == len(heads) <= 14
        and all(1 <= n <= 4096 for n in hidden)
        and all(0 <= h <= 10 for h in heads)
    ):
        raise ValueError("invalid recurrent block dimensions")
    shapes = dict(emb=(vocab, width), pos=(length, width), head=(width, classes))
    for i, (h, m) in enumerate(zip(heads, hidden, strict=True)):
        prefix = f"L{i}."
        if h:
            for k in ("q", "k", "v"):
                shapes[prefix + k] = (width, h * 16)
            shapes[prefix + "o"] = (h * 16, width)
        shapes.update(
            {
                prefix + "up": (width, m),
                prefix + "b": (m,),
                prefix + "down": (m, width),
                prefix + "c": (width,),
            }
        )
    if sum(int(np.prod(s)) for s in shapes.values()) > 16_000_000:
        raise ValueError("maximum 16M weight slots")
    return construct(source, {k: np.zeros(s, np.float32) for k, s in shapes.items()})


def layers(weights, device):
    """Pack attention matrices once for repeated inference."""
    w = {k: torch.as_tensor(v, device=device) for k, v in weights.items()}
    blocks = []
    for i in range(sum(k.endswith(".up") for k in w)):
        p = f"L{i}."
        qkv = None
        if p + "q" in w:
            qkv = torch.cat([w[p + k] for k in "qkv"], dim=1)
        blocks.append((qkv, w.get(p + "o"), w[p + "up"], w[p + "b"], w[p + "down"], w[p + "c"]))
    return w, blocks


def step(x, blocks):
    for qkv, out, up, b, down, c in blocks:
        if qkv is not None:
            batch, length = x.shape[:2]
            q, k, v = (x @ qkv).reshape(batch, length, 3, -1, 16).unbind(2)
            y = F.scaled_dot_product_attention(*(z.transpose(1, 2) for z in (q, k, v)))
            x = x + y.transpose(1, 2).reshape(batch, length, -1) @ out
        x = x + (F.relu(x @ up + b) @ down + c)
    return x


@torch.no_grad()
def run(weights, tokens, loops, *, device="cpu", timeout=90, stop_on_fixed_point=True):
    """An exact fixed point can be reused for the rest of the prescribed loops."""
    w, blocks = layers(weights, device)
    x = w["emb"][tokens.to(device)] + w["pos"]
    if not 1 <= loops <= 40000:
        raise ValueError("invalid loop count")
    start = time.monotonic()
    for count in range(1, loops + 1):
        previous = x
        x = step(x, blocks)
        if stop_on_fixed_point and torch.equal(previous, x):
            break
        if count < loops and time.monotonic() - start > timeout:
            raise ValueError("trial too slow, reduce loop count or dimensions")
    logits = x @ w["head"]
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite recurrent output")
    return logits.cpu(), count


@torch.inference_mode()
def run_compact(weights, tokens, loops, *, device="cpu", interval=8, timeout=1200, return_nonfinite=False):
    """Remove rows whose entire state exactly repeated in the last step, preserving input order.

    Counts are check times, rounded up to a multiple of interval. A cap hit without
    convergence still returns the actual logits and an explicit False in the third result.
    Only a scorer that explicitly counts nonfinite predictions as failures should opt in
    to receiving these raw outputs.
    """
    if not 1 <= loops <= 40000 or interval < 1 or not len(tokens):
        raise ValueError("invalid loop count, interval or batch")
    w, blocks = layers(weights, device)
    x = w["emb"][tokens.to(device)] + w["pos"]
    ids = torch.arange(len(x), device=device)
    ends = torch.full_like(ids, loops)
    fixed = torch.zeros_like(ids, dtype=torch.bool)
    final = torch.empty_like(x)
    start = time.monotonic()
    for count in range(1, loops + 1):
        previous = x
        x = step(x, blocks)
        if count % interval and count != loops:
            continue
        done = (previous == x).flatten(1).all(1)
        final[ids[done]] = x[done]
        ends[ids[done]] = count
        fixed[ids[done]] = True
        if count == loops:
            final[ids] = x
            break
        ids, x = ids[~done], x[~done]
        if not len(ids):
            break
        if time.monotonic() - start > timeout:
            raise TimeoutError("recurrent batch timed out")
    logits = final @ w["head"]
    if not return_nonfinite and not torch.isfinite(logits).all():
        raise ValueError("nonfinite recurrent output")
    return logits.cpu(), ends.cpu(), fixed.cpu()
