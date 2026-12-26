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


@torch.no_grad()
def run(weights, tokens, loops, *, device="cpu", timeout=90, stop_on_fixed_point=True):
    """An exact fixed point can be reused for the rest of the prescribed loops."""
    w = {k: torch.as_tensor(v, device=device) for k, v in weights.items()}
    x = w["emb"][tokens.to(device)] + w["pos"]
    if not 1 <= loops <= 40000:
        raise ValueError("invalid loop count")
    blocks = []
    for i in range(sum(k.endswith(".up") for k in w)):
        p = f"L{i}."
        qkv = None
        if p + "q" in w:
            qkv = torch.cat([w[p + k] for k in "qkv"], dim=1)
        blocks.append((qkv, w.get(p + "o"), w[p + "up"], w[p + "b"], w[p + "down"], w[p + "c"]))
    start = time.monotonic()
    for count in range(1, loops + 1):
        previous = x
        for qkv, out, up, b, down, c in blocks:
            if qkv is not None:
                batch, length = x.shape[:2]
                q, k, v = (x @ qkv).reshape(batch, length, 3, -1, 16).unbind(2)
                y = F.scaled_dot_product_attention(*(z.transpose(1, 2) for z in (q, k, v)))
                x = x + y.transpose(1, 2).reshape(batch, length, -1) @ out
            x = x + (F.relu(x @ up + b) @ down + c)
        if stop_on_fixed_point and torch.equal(previous, x):
            break
        if count < loops and time.monotonic() - start > timeout:
            raise ValueError("trial too slow, reduce loop count or dimensions")
    logits = x @ w["head"]
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite recurrent output")
    return logits.cpu(), count
