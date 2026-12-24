"""A byte-level transformer whose weights are plain numpy arrays.

Written to be programmed by hand, not trained: every matrix is laid out as
`x @ W` (rows = input features, columns = output features), there are biases,
and normalisation and positional schemes are switches you choose at init.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

BOS = 256
VOCAB = 257


@dataclass
class Config:
    n_layer: int = 4
    d_model: int = 256
    n_head: int = 8
    d_head: int = 32
    d_mlp: int = 1024
    ctx: int = 512
    pos_emb: bool = True   # learned-style absolute position table `pos` [ctx, d_model]
    rope: bool = False     # rotary on q/k (applied after wq/wk)
    norm: bool = False     # pre-RMSNorm on attention/MLP inputs and before the head
    act: str = "relu"      # relu | relu2 | gelu

    def to_json(self):
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s):
        return Config(**json.loads(s))


def param_shapes(c: Config) -> dict[str, tuple[int, ...]]:
    hd = c.n_head * c.d_head
    s = {"emb": (VOCAB, c.d_model)}
    if c.pos_emb:
        s["pos"] = (c.ctx, c.d_model)
    for i in range(c.n_layer):
        p = f"L{i}."
        s.update({
            p + "wq": (c.d_model, hd), p + "wk": (c.d_model, hd), p + "wv": (c.d_model, hd),
            p + "wo": (hd, c.d_model), p + "bo": (c.d_model,),
            p + "w1": (c.d_model, c.d_mlp), p + "b1": (c.d_mlp,),
            p + "w2": (c.d_mlp, c.d_model), p + "b2": (c.d_model,),
        })
    s["head"] = (c.d_model, VOCAB)
    s["head_b"] = (VOCAB,)
    return s


def zeros(c: Config) -> dict[str, np.ndarray]:
    return {k: np.zeros(v, dtype=np.float32) for k, v in param_shapes(c).items()}


def _rope(x):
    T, dh = x.shape[-2], x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
    f = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    c, s = f.cos(), f.sin()
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class Model:
    def __init__(self, cfg: Config, W: dict[str, np.ndarray]):
        self.c = cfg
        self.T = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in W.items()}

    def _act(self, h):
        if self.c.act == "relu":
            return F.relu(h)
        if self.c.act == "relu2":
            return F.relu(h).square()
        return F.gelu(h)

    def _n(self, x):
        return F.rms_norm(x, (x.size(-1),)) if self.c.norm else x

    @torch.no_grad()
    def forward(self, idx: torch.Tensor, trace: bool = False):
        """idx [B, T] int64 -> logits [B, T, VOCAB]. With trace, also residuals and attention."""
        c, P = self.c, self.T
        B, T = idx.shape
        x = P["emb"][idx]
        if c.pos_emb:
            x = x + P["pos"][:T]
        tr = {"resid": [x.clone()], "attn": [], "attn_out": [], "mlp_out": []} if trace else None
        mask = torch.ones(T, T, dtype=torch.bool).tril()
        for i in range(c.n_layer):
            p = f"L{i}."
            h = self._n(x)
            q = (h @ P[p + "wq"]).view(B, T, c.n_head, c.d_head).transpose(1, 2)
            k = (h @ P[p + "wk"]).view(B, T, c.n_head, c.d_head).transpose(1, 2)
            v = (h @ P[p + "wv"]).view(B, T, c.n_head, c.d_head).transpose(1, 2)
            if c.rope:
                q, k = _rope(q), _rope(k)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(c.d_head)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            y = (att @ v).transpose(1, 2).reshape(B, T, c.n_head * c.d_head)
            a_out = y @ P[p + "wo"] + P[p + "bo"]
            x = x + a_out
            m_out = self._act(self._n(x) @ P[p + "w1"] + P[p + "b1"]) @ P[p + "w2"] + P[p + "b2"]
            x = x + m_out
            if trace:
                tr["attn"].append(att)
                tr["attn_out"].append(a_out)
                tr["mlp_out"].append(m_out)
                tr["resid"].append(x.clone())
        logits = self._n(x) @ P["head"] + P["head_b"]
        return (logits, tr) if trace else logits

    def unembed(self, resid):
        return self._n(resid) @ self.T["head"] + self.T["head_b"]


def encode(text: bytes | str, ctx: int) -> torch.Tensor:
    b = text.encode("utf-8") if isinstance(text, str) else text
    b = b[: ctx - 1]
    return torch.tensor([[BOS] + list(b)], dtype=torch.long), b


def bits_per_byte(model: Model, data: np.ndarray, batch: int = 16):
    """Non-overlapping ctx-byte chunks, each opened with BOS (no memory across chunks).

    Returns (bpb, per-byte bits array) so callers can break the loss down.
    """
    ctx = model.c.ctx
    n = (len(data) // ctx) * ctx
    bits = np.empty(n, dtype=np.float32)
    for s in range(0, n, ctx * batch):
        chunk = data[s:min(s + ctx * batch, n)].astype(np.int64).reshape(-1, ctx)
        x = torch.from_numpy(chunk)
        inp = torch.cat([torch.full((len(x), 1), BOS), x[:, :-1]], dim=1)
        logits = model.forward(inp)
        nats = F.cross_entropy(logits.reshape(-1, VOCAB), x.reshape(-1), reduction="none")
        bits[s:s + chunk.size] = (nats / math.log(2)).numpy()
    return float(bits.mean()), bits
