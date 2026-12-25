"""How many gradient steps does it take to beat 200 agents x 73 hours?

Vals AI's hand-built 100M-parameter LM ("Loch Ericht") scores 1.54 bits per byte
on the last 5 MB of enwik8. Francois Chollet replied that the same transformer
would get under 1.50 BPB after ~100-200 Muon updates. This script trains a
byte-level transformer with Muon on enwik8 and records the step at which its
bits per byte crosses the hand-built model's 1.54.

Single file, no dependencies beyond torch + numpy. Runs on CPU, CUDA or MPS.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOCH_ERICHT_BPB = 1.54  # Vals AI, last 5 MB of enwik8
BOS = 256
VOCAB = 257

PRESETS = {
    # ~20M bytes seen; about two hours on 4 CPU cores.
    "cpu": dict(n_layer=6, d_model=384, n_head=6, ctx=512, batch=32, steps=1200),
    # Roughly Chollet's setting: a ~100M transformer for a few hundred steps.
    "100m": dict(n_layer=12, d_model=832, n_head=13, ctx=1024, batch=64, steps=200),
}


# --------------------------------------------------------------------- data

def load_enwik8(path):
    data = np.fromfile(path, dtype=np.uint8)
    assert len(data) == 100_000_000, f"expected enwik8 (1e8 bytes), got {len(data)}"
    # Standard split: 90M train / 5M val / last 5M test (the slice Vals scored).
    return data[:90_000_000], data[90_000_000:95_000_000], data[95_000_000:]


def get_batch(train, batch, ctx, gen):
    ix = torch.randint(len(train) - ctx, (batch,), generator=gen)
    x = torch.stack([torch.from_numpy(train[i:i + ctx].astype(np.int64)) for i in ix.tolist()])
    bos = torch.full((batch, 1), BOS, dtype=torch.long)
    inp = torch.cat([bos, x[:, :-1]], dim=1)  # predict every byte, BOS first
    return inp, x


# -------------------------------------------------------------------- model

class Rotary(nn.Module):
    def __init__(self, dim, max_len):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        f = torch.outer(t, inv)
        self.register_buffer("cos", f.cos()[None, None], persistent=False)
        self.register_buffer("sin", f.sin()[None, None], persistent=False)

    def forward(self, x):
        T = x.shape[-2]
        # Keep Q/K in the same dtype as V under BF16 autocast.
        c, s = self.cos[..., :T, :].to(x.dtype), self.sin[..., :T, :].to(x.dtype)
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, ctx):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.rot = Rotary(d // h, ctx + 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(F.rms_norm(x, (D,))).view(B, T, 3, self.h, D // self.h).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = self.rot(F.rms_norm(q, (q.size(-1),))), self.rot(F.rms_norm(k, (k.size(-1),)))
        y = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + self.out(F.relu(self.fc(F.rms_norm(x, (D,)))).square())
        return x


class ByteGPT(nn.Module):
    def __init__(self, n_layer, d_model, n_head, ctx, vocab_size=VOCAB):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head, ctx) for _ in range(n_layer))
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(F.rms_norm(x, (x.size(-1),))).float()


# -------------------------------------------------------------------- Muon

@torch.no_grad()
def newton_schulz(G, steps=5):
    """Approximately orthogonalise G (Keller Jordan's quintic iteration)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tall else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = newton_schulz(p.grad.add(buf, alpha=g["momentum"]))  # Nesterov
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd, alpha=-g["lr"] * scale)


# --------------------------------------------------------------------- eval

@torch.no_grad()
def bpb(model, data, ctx, device, max_bytes=None, batch=16):
    """Bits per byte over non-overlapping ctx-byte chunks, each opened with BOS.

    Like Vals' protocol (independent 4095-byte chunks), no memory across chunks.
    Shorter chunks than theirs make this a slightly harder test for us.
    """
    model.eval()
    n = len(data) if max_bytes is None else min(max_bytes, len(data))
    n_chunks = n // ctx
    total_bits, total_bytes = 0.0, 0
    for s in range(0, n_chunks, batch):
        ids = range(s, min(s + batch, n_chunks))
        x = torch.stack([torch.from_numpy(data[i * ctx:(i + 1) * ctx].astype(np.int64)) for i in ids])
        inp = torch.cat([torch.full((len(ids), 1), BOS), x[:, :-1]], dim=1).to(device)
        logits = model(inp)
        nats = F.cross_entropy(logits.view(-1, VOCAB), x.to(device).view(-1), reduction="sum")
        total_bits += nats.item() / math.log(2)
        total_bytes += x.numel()
    model.train()
    return total_bits / total_bytes


# -------------------------------------------------------------------- train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/enwik8")
    ap.add_argument("--preset", default="cpu", choices=PRESETS)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--muon_lr", type=float, default=0.03)
    ap.add_argument("--adam_lr", type=float, default=0.008)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cooldown_frac", type=float, default=0.4)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--eval_bytes", type=int, default=262_144, help="bytes of test set for periodic evals")
    ap.add_argument("--final_eval_bytes", type=int, default=None, help="default: the full last 5 MB")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="runs/run.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    for k in ("steps", "batch"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    train, _val, test = load_enwik8(args.data)
    model = ByteGPT(cfg["n_layer"], cfg["d_model"], cfg["n_head"], cfg["ctx"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params/1e6:.1f}M cfg={cfg}")

    matrices = [p for n, p in model.blocks.named_parameters() if p.ndim == 2]
    others = list(model.emb.parameters()) + list(model.head.parameters())
    muon = Muon(matrices, lr=args.muon_lr)
    adam = torch.optim.AdamW(others, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.0)
    base = [(o, [g["lr"] for g in o.param_groups]) for o in (muon, adam)]

    def lr_mult(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        cool_start = cfg["steps"] * (1 - args.cooldown_frac)
        if step < cool_start:
            return 1.0
        return max(0.0, (cfg["steps"] - step) / (cfg["steps"] - cool_start))

    log = dict(cfg=cfg, params=n_params, device=device, args=vars(args), evals=[], train=[])
    tokens_per_step = cfg["batch"] * cfg["ctx"]
    crossed = None
    t0 = time.time()
    for step in range(cfg["steps"] + 1):
        if step % args.eval_every == 0 or step == cfg["steps"]:
            b = bpb(model, test, cfg["ctx"], device, args.eval_bytes)
            el = time.time() - t0
            log["evals"].append(dict(step=step, bpb=b, seconds=el, tokens=step * tokens_per_step))
            if crossed is None and b < LOCH_ERICHT_BPB:
                crossed = step
            print(f"step {step:4d}  test-bpb(first {args.eval_bytes//1024}KB) {b:.3f}  {el/60:5.1f} min", flush=True)
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(log, f, indent=1)
        if step == cfg["steps"]:
            break
        m = lr_mult(step)
        for o, lrs in base:
            for g, lr in zip(o.param_groups, lrs):
                g["lr"] = lr * m
        x, y = get_batch(train, cfg["batch"], cfg["ctx"], gen)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.view(-1, VOCAB), y.to(device).view(-1))
        loss.backward()
        muon.step()
        adam.step()
        model.zero_grad(set_to_none=True)
        log["train"].append(dict(step=step, bpb=loss.item() / math.log(2)))

    train_s = time.time() - t0
    final = bpb(model, test, cfg["ctx"], device, args.final_eval_bytes)
    log.update(final_test_bpb=final, train_seconds=train_s, first_step_below_1_54=crossed)
    print(f"\nfinal test bpb on last {(args.final_eval_bytes or len(test))/1e6:.1f} MB of enwik8: {final:.3f}")
    print(f"hand-built model: {LOCH_ERICHT_BPB}  |  first eval below it: step {crossed}  |  train time {train_s/60:.1f} min")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
