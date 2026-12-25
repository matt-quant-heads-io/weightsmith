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
    qk_norm: bool = False  # RMSNorm each head's q and k (before rope)
    bias: bool = True      # bo, b1, b2, head_b
    vocab_size: int = VOCAB
    bos_id: int = BOS

    def to_json(self):
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s):
        return Config(**json.loads(s))


# The gradient-descent baseline's network (baseline/train.py, preset "cpu"), in harness form.
GD_CPU = dict(n_layer=6, d_model=384, n_head=6, d_head=64, d_mlp=1536, ctx=512,
              pos_emb=False, rope=True, norm=True, act="relu2", qk_norm=True, bias=False)

# Untied embeddings and output, 50,331,648 parameters. BPE IDs 0/1 are BOS/EOS.
LM_50M = dict(GD_CPU, n_layer=12, d_model=512, n_head=8, d_mlp=2048, ctx=1024,
              vocab_size=12288, bos_id=0)


def gd_init(c: "Config", seed: int = 0) -> dict:
    """The exact random weights baseline/train.py starts from with --seed `seed`, in x @ W layout."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gd_train", Path(__file__).resolve().parents[1] / "baseline" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(seed)
    net = mod.ByteGPT(c.n_layer, c.d_model, c.n_head, c.ctx, c.vocab_size)
    return torch_to_wsp(net, c)


def wsp_views(net, c: Config, *, gradients=False) -> dict[str, torch.Tensor]:
    """Borrow ByteGPT parameters or their gradients in the lab's x @ W layout."""
    def view(layer):
        tensor = layer.weight.grad if gradients else layer.weight
        if tensor is None:
            raise ValueError(f"missing training gradient for {layer}")
        return tensor.detach()

    W = {"emb": view(net.emb), "head": view(net.head).T}
    for i, b in enumerate(net.blocks):
        p = f"L{i}."
        W[p + "wq"], W[p + "wk"], W[p + "wv"] = view(b.qkv).T.split(c.d_model, dim=1)
        W[p + "wo"] = view(b.proj).T
        W[p + "w1"] = view(b.fc).T
        W[p + "w2"] = view(b.out).T
    return W


def torch_to_wsp(net, c: Config) -> dict:
    return {k: v.cpu().numpy().astype(np.float32, order="C", copy=True) for k, v in wsp_views(net, c).items()}


def param_shapes(c: Config) -> dict[str, tuple[int, ...]]:
    hd = c.n_head * c.d_head
    s = {"emb": (c.vocab_size, c.d_model)}
    if c.pos_emb:
        s["pos"] = (c.ctx, c.d_model)
    for i in range(c.n_layer):
        p = f"L{i}."
        s.update({
            p + "wq": (c.d_model, hd), p + "wk": (c.d_model, hd), p + "wv": (c.d_model, hd),
            p + "wo": (hd, c.d_model),
            p + "w1": (c.d_model, c.d_mlp),
            p + "w2": (c.d_mlp, c.d_model),
        })
        if c.bias:
            s.update({p + "bo": (c.d_model,), p + "b1": (c.d_mlp,), p + "b2": (c.d_model,)})
    s["head"] = (c.d_model, c.vocab_size)
    if c.bias:
        s["head_b"] = (c.vocab_size,)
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

    def _b(self, name):
        return self.T.get(name, 0.0)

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
            if c.qk_norm:
                q, k = F.rms_norm(q, (c.d_head,)), F.rms_norm(k, (c.d_head,))
            if c.rope:
                q, k = _rope(q), _rope(k)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(c.d_head)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            y = (att @ v).transpose(1, 2).reshape(B, T, c.n_head * c.d_head)
            a_out = y @ P[p + "wo"] + self._b(p + "bo")
            x = x + a_out
            m_out = self._act(self._n(x) @ P[p + "w1"] + self._b(p + "b1")) @ P[p + "w2"] + self._b(p + "b2")
            x = x + m_out
            if trace:
                tr["attn"].append(att)
                tr["attn_out"].append(a_out)
                tr["mlp_out"].append(m_out)
                tr["resid"].append(x.clone())
        logits = self._n(x) @ P["head"] + self._b("head_b")
        return (logits, tr) if trace else logits

    def unembed(self, resid):
        return self._n(resid) @ self.T["head"] + self._b("head_b")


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
