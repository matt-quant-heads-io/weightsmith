"""weightsmith lab: build a language model by writing programs that set its weights.

    python -m wsp.lab init [--n_layer 4 --d_model 256 ...]
    python -m wsp.lab info
    python -m wsp.lab gradients NAME [--row R --col C --rows N --cols N]
    python -m wsp.lab apply FILE -m "what this program does"
    python -m wsp.lab eval [--split dev|test]
    python -m wsp.lab probe "some text"
    python -m wsp.lab lens "some text" --pos 12
    python -m wsp.lab plot attn|weights|loss ...
    python -m wsp.lab peek [--offset N --bytes N]
    python -m wsp.lab history | revert VERSION | build

For hand-programming, `build` replays programs/ from the saved initialisation.
Coached runs also need the trainer's state and training batches.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from . import gradients, rules
from .model import BOS, GD_CPU, VOCAB, Config, Model, bits_per_byte, encode, gd_init, param_shapes, zeros

ROOT = Path(os.environ.get("WSP_ROOT", "."))
LAB = ROOT / "lab"
PROGRAMS = ROOT / "programs"
DATA = Path(os.environ.get("WSP_DATA", ROOT / "data" / "enwik8"))

REFERENCES = [  # bits per byte on the last 5 MB of enwik8
    ("uniform over 256 bytes", 8.00),
    ("gzip -9", 2.82),
    ("bzip2 -9", 2.25),
    ("xz -9e", 2.17),
    ("PPMd order 16 (7-Zip)", 1.85),
    ("Loch Ericht: 200 GPT-Ada agents, 73 h, 100M params", 1.54),
    ("GPT-2 small (trained, 117M)", 1.16),
]

# The provider client authenticates upstream. Generated Python needs none of these.
PROVIDER_KEYS = ("OPENROUTER_API_KEY", "VAST_API_KEY", "VASTAI_API_KEY")

BYTE_CLASSES = [
    ("lowercase a-z", lambda b: 97 <= b <= 122),
    ("uppercase A-Z", lambda b: 65 <= b <= 90),
    ("digit", lambda b: 48 <= b <= 57),
    ("space", lambda b: b == 32),
    ("newline/tab", lambda b: b in (9, 10, 13)),
    ("markup []{}<>|=&;#'*", lambda b: chr(b) in "[]{}<>|=&;#'*"),
    ("other punctuation", lambda b: 33 <= b <= 126),
    ("non-ASCII (UTF-8)", lambda b: b >= 128),
]

torch.set_num_threads(max(1, (os.cpu_count() or 2)))


# ------------------------------------------------------------------ storage

def _cfg() -> Config:
    p = LAB / "config.json"
    if not p.exists():
        sys.exit("no lab yet: run `init` first")
    return Config.from_json(p.read_text())


def _load(path: Path | None = None) -> dict[str, np.ndarray]:
    with np.load(path or LAB / "weights.npz") as z:
        return {k: z[k].copy() for k in z.files}


def _save(W, path: Path | None = None):
    np.savez(path or LAB / "weights.npz", **W)


def _history():
    p = LAB / "history.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def _append_history(row):
    with open(LAB / "history.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _splits():
    data = np.memmap(DATA, dtype=np.uint8, mode="r")
    assert len(data) == 100_000_000, f"{DATA} is not enwik8"
    return {"dev": data[90_000_000:95_000_000], "test": data[95_000_000:]}


# ---------------------------------------------------------------- programs

def _lib(cfg):
    def b(ch: str) -> int:
        return ord(ch) if len(ch) == 1 and ord(ch) < 256 else ch.encode()[0]

    return types.SimpleNamespace(
        BOS=cfg.bos_id, VOCAB=cfg.vocab_size, cfg=cfg,
        b=b,
        bytes_of=lambda s: list(s.encode("utf-8")),
        logit=lambda p: math.log(max(p, 1e-12)),
        rng=lambda seed=0: np.random.default_rng(seed),
        layer=lambda i: f"L{i}.",
        head_slice=lambda h: slice(h * cfg.d_head, (h + 1) * cfg.d_head),
    )


def _run_program(src: str, W, cfg, name="program", *, snapshot=None):
    problems = rules.lint(src)
    if problems:
        raise ValueError("rule check failed:\n  " + "\n  ".join(problems))
    shapes = {k: v.shape for k, v in W.items()}
    ns: dict = {"__name__": f"wsp_program_{name}"}
    exec(compile(src, name, "exec"), ns)
    lib = _lib(cfg)
    if snapshot is not None:
        lib.gradients = snapshot
    ns["program"](W, cfg, lib)
    for k, s in shapes.items():
        if k not in W:
            raise ValueError(f"program deleted parameter {k}")
        W[k] = np.asarray(W[k], dtype=np.float32)
        if W[k].shape != s:
            raise ValueError(f"program changed shape of {k}: {s} -> {W[k].shape}")
        if not np.isfinite(W[k]).all():
            raise ValueError(f"program left non-finite values in {k}")
    extra = set(W) - set(shapes)
    if extra:
        raise ValueError(f"program added unknown parameters {sorted(extra)}")


def _init_weights(cfg, init):
    if init.get("kind", "zeros") == "gd":
        return gd_init(cfg, init.get("seed", 0))
    return zeros(cfg)


def _program_files():
    return sorted(p for p in PROGRAMS.glob("[0-9][0-9][0-9]_*.py"))


# ---------------------------------------------------------------- commands

def cmd_init(a):
    if _program_files() and not a.force:
        sys.exit("programs/ already has programs; pass --force to archive them and start over")
    if a.force and _program_files():
        arch = PROGRAMS / "_archive" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        arch.mkdir(parents=True)
        for p in _program_files():
            shutil.move(p, arch / p.name)
    if a.preset == "gd":
        cfg = Config(**GD_CPU)
    else:
        cfg = Config(n_layer=a.n_layer, d_model=a.d_model, n_head=a.n_head, d_head=a.d_head,
                     d_mlp=a.d_mlp, ctx=a.ctx, pos_emb=not a.no_pos_emb, rope=a.rope,
                     norm=a.norm, act=a.act, qk_norm=a.qk_norm, bias=not a.no_bias)
    n = sum(math.prod(s) for s in param_shapes(cfg).values())
    if n > 100_000_000:
        sys.exit(f"{n:,} parameters is over the 100M budget")
    if LAB.exists():
        shutil.rmtree(LAB)
    (LAB / "ckpt").mkdir(parents=True)
    PROGRAMS.mkdir(exist_ok=True)
    (LAB / "config.json").write_text(cfg.to_json())
    init = {"kind": a.init, "seed": a.seed}
    W = _init_weights(cfg, init)
    _save(W)
    _save(W, LAB / "ckpt" / "v000.npz")
    (PROGRAMS / "config.json").write_text(cfg.to_json())
    (PROGRAMS / "init.json").write_text(json.dumps(init))
    bpb = 8.0 if a.init == "zeros" else _quick_eval(cfg, W, 131_072)
    what = "all weights zero" if a.init == "zeros" else f"the gradient-descent baseline's random init (seed {a.seed})"
    _append_history(dict(version=0, program=None, message=f"init: {what}", dev_bpb=bpb, time=time.time()))
    print(f"initialised {n:,} parameters from {what}; dev bits/byte {bpb:.3f}\n{cfg.to_json()}")


def cmd_info(a):
    cfg, W = _cfg(), _load()
    total = sum(v.size for v in W.values())
    nnz = sum(int(np.count_nonzero(v)) for v in W.values())
    print(f"config: {json.dumps(json.loads(cfg.to_json()))}")
    print(f"parameters: {total:,} ({total/1e6:.2f}M of the 100M budget), nonzero {nnz:,} ({100*nnz/total:.2f}%)")
    print(f"weights are used as x @ W (rows = inputs). Token ids 0-255 are bytes, {BOS} is BOS.")
    n = "rms(.)" if cfg.norm else "(.)"
    print("forward pass:")
    print(f"  x = emb[tok]" + (" + pos[t]" if cfg.pos_emb else ""))
    print(f"  per layer i: h = {n.replace('.', 'x')}; q,k,v = h@wq, h@wk, h@wv split into {cfg.n_head} heads of {cfg.d_head}"
          + ("; q,k = rms(q), rms(k) per head" if cfg.qk_norm else "") + ("; rotary on q,k" if cfg.rope else ""))
    print(f"               att = softmax(q k^T / sqrt({cfg.d_head}), causal); x += (att v) @ wo" + (" + bo" if cfg.bias else ""))
    print(f"               x += {cfg.act}({n.replace('.', 'x')} @ w1" + (" + b1" if cfg.bias else "") + ") @ w2" + (" + b2" if cfg.bias else ""))
    print(f"  logits = {n.replace('.', 'x')} @ head" + (" + head_b" if cfg.bias else ""))
    if cfg.norm:
        print("  rms(v) = v / sqrt(mean(v^2) + eps), no learned gain")
    print(f"{'name':10s} {'shape':>14s} {'nonzero':>10s} {'max|w|':>9s} {'fro':>9s}")
    for k, v in W.items():
        if a.filter and not re.search(a.filter, k):
            continue
        print(f"{k:10s} {str(v.shape):>14s} {np.count_nonzero(v):>10,} {np.abs(v).max():9.3g} {np.linalg.norm(v):9.3g}")


def cmd_gradients(a):
    snapshot = gradients.current(_cfg())
    if snapshot is None:
        sys.exit("Training gradients are only available during a coach pause with --gradients full.")
    try:
        g = snapshot[a.name]
    except KeyError:
        sys.exit(f"unknown parameter {a.name!r}, see wsp_info for names")
    if not (1 <= a.rows <= 16 and 1 <= a.cols <= 16):
        sys.exit("rows and cols must each be between 1 and 16")
    if not (0 <= a.row < g.shape[0] and 0 <= a.col < g.shape[1]):
        sys.exit(f"row and col must start inside {g.shape}")
    window = g[a.row:a.row + a.rows, a.col:a.col + a.cols]
    norm = float(np.linalg.norm(g))
    print(f"Train step {snapshot.step} (zero-based), before the update. Derivative of mean loss in nats.")
    print(f"{a.name} {g.shape} {g.dtype}  Frobenius={norm:.6g}  RMS per element={norm/math.sqrt(g.size):.6g}")
    print(f"lib.gradients[{a.name!r}][{a.row}:{a.row + window.shape[0]}, {a.col}:{a.col + window.shape[1]}]")
    print(np.array2string(window, precision=8, max_line_width=240))


def _quick_eval(cfg, W, nbytes):
    m = Model(cfg, W)
    return bits_per_byte(m, np.asarray(_splits()["dev"][:nbytes]))[0]


def cmd_apply(a):
    cfg, W = _cfg(), _load()
    src = Path(a.file).read_text() if a.file != "-" else sys.stdin.read()
    hist = _history()
    version = hist[-1]["version"] + 1
    try:
        snapshot = gradients.current(cfg)
        _run_program(src, W, cfg, name=a.file, snapshot=snapshot)
    except Exception as e:  # report to the agent, change nothing
        print(f"REJECTED, weights unchanged.\n{type(e).__name__}: {e}")
        sys.exit(1)
    slug = re.sub(r"[^a-z0-9]+", "_", (a.message or Path(a.file).stem).lower()).strip("_")[:40] or "program"
    dest = PROGRAMS / f"{version:03d}_{slug}.py"
    header = f'"""v{version:03d}: {a.message or ""}"""\n'
    dest.write_text(src if src.startswith('"""') else header + src)
    _save(W)
    _save(W, LAB / "ckpt" / f"v{version:03d}.npz")
    t0 = time.time()
    bpb = _quick_eval(cfg, W, a.bytes)
    prev = hist[-1]["dev_bpb"]
    row = dict(version=version, program=dest.name, message=a.message, dev_bpb=bpb, time=time.time())
    if snapshot is not None and snapshot.read:
        row.update(gradient_step=snapshot.step, gradient_names=sorted(snapshot.read))
    _append_history(row)
    print(f"applied as v{version:03d} ({dest.name})")
    print(f"dev bits/byte (first {a.bytes//1024} KB of dev): {bpb:.4f}  (was {prev:.4f}, change {bpb-prev:+.4f})"
          f"  [{time.time()-t0:.1f}s]")


def cmd_eval(a):
    cfg, W = _cfg(), _load()
    data = np.asarray(_splits()[a.split][: a.bytes] if a.bytes else _splits()[a.split])
    t0 = time.time()
    bpb, bits = bits_per_byte(Model(cfg, W), data)
    data = data[: len(bits)]
    print(f"{a.split} bits/byte over {len(bits):,} bytes: {bpb:.4f}  [{time.time()-t0:.1f}s]\n")
    print("where the bits go:")
    print(f"  {'byte class':24s} {'share of bytes':>14s} {'bits/byte':>10s} {'share of loss':>14s}")
    assigned = np.zeros(len(data), dtype=bool)
    for name, fn in BYTE_CLASSES:
        sel = np.array([fn(b) for b in range(256)])[data] & ~assigned
        assigned |= sel
        if sel.any():
            print(f"  {name:24s} {100*sel.mean():13.1f}% {bits[sel].mean():10.3f} {100*bits[sel].sum()/bits.sum():13.1f}%")
    print("\nreferences (last 5 MB of enwik8):")
    for name, v in REFERENCES:
        mark = "  <- you beat this" if bpb < v else ""
        print(f"  {v:5.2f}  {name}{mark}")
    if a.split == "test":
        print("\n(note: test is the final exam. Use dev while iterating.)")


def _fmt(b: int) -> str:
    if b == BOS:
        return "<BOS>"
    c = chr(b)
    return {"\n": "\\n", "\t": "\\t", " ": "␣"}.get(c, c if 32 < b < 127 else f"\\x{b:02x}")


def cmd_probe(a):
    cfg, W = _cfg(), _load()
    idx, raw = encode(a.text, cfg.ctx)
    logits = Model(cfg, W).forward(idx)[0]
    lp = torch.log_softmax(logits, -1)
    print(f"{'pos':>4s} {'ctx':>6s} {'next':>6s} {'bits':>6s}   top-{a.top} predictions (prob)")
    tot = 0.0
    for t in range(len(raw)):
        target = raw[t]
        bits = -lp[t, target].item() / math.log(2)
        tot += bits
        top = lp[t].topk(a.top)
        preds = "  ".join(f"{_fmt(i)}:{math.exp(v):.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
        prev = _fmt(raw[t - 1]) if t else "<BOS>"
        print(f"{t:4d} {prev:>6s} {_fmt(target):>6s} {bits:6.2f}   {preds}")
    print(f"\nmean bits/byte on this text: {tot/len(raw):.3f}")


def cmd_lens(a):
    cfg, W = _cfg(), _load()
    idx, raw = encode(a.text, cfg.ctx)
    m = Model(cfg, W)
    _, tr = m.forward(idx, trace=True)
    # input position t holds raw[t-1] (BOS at 0) and predicts raw[t]; t = len(raw) predicts the next byte
    t = min(a.pos if a.pos >= 0 else len(raw), len(raw))
    shown = raw[max(0, t - 40): t].decode("utf-8", "replace")
    nxt = _fmt(raw[t]) if t < len(raw) else "(next byte)"
    print(f"position {t}: context ends {shown!r}, predicting {nxt}\n")
    print("logit lens (unembed the residual stream after each layer):")
    for i, r in enumerate(tr["resid"]):
        lp = torch.log_softmax(m.unembed(r[0, t]), -1)
        top = lp.topk(5)
        preds = "  ".join(f"{_fmt(j)}:{math.exp(v):.2f}" for v, j in zip(top.values.tolist(), top.indices.tolist()))
        tgt = -lp[raw[t]].item() / math.log(2) if t < len(raw) else float("nan")
        name = "embed" if i == 0 else f"after L{i-1}"
        print(f"  {name:9s} |resid| {r[0, t].norm():8.2f}  bits on target {tgt:6.2f}   {preds}")
    print("\nper layer: |attn out|, |mlp out|, and where each head looks (top 3 source positions: token, weight)")
    inp = idx[0].tolist()
    for i in range(cfg.n_layer):
        print(f"  L{i}: |attn| {tr['attn_out'][i][0, t].norm():.2f}  |mlp| {tr['mlp_out'][i][0, t].norm():.2f}")
        att = tr["attn"][i][0, :, t, : t + 1]
        for h in range(cfg.n_head):
            w, j = att[h].topk(min(3, t + 1))
            looks = ", ".join(f"{jj}:'{_fmt(inp[jj])}' {ww:.2f}" for ww, jj in zip(w.tolist(), j.tolist()))
            print(f"      h{h}: {looks}")


def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg, W = _cfg(), _load()
    out = Path(a.out or LAB / "plots" / f"{a.kind}-{int(time.time()*1000)}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6), dpi=110)
    if a.kind == "weights":
        M = W[a.name]
        M = M[None, :] if M.ndim == 1 else M
        M = M[: a.rows or M.shape[0], : a.cols or M.shape[1]]
        lim = np.abs(M).max() or 1.0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
        ax.set_title(f"{a.name} {W[a.name].shape} (showing {M.shape}), rows = inputs")
        fig.colorbar(im, ax=ax)
    else:
        idx, raw = encode(a.text, cfg.ctx)
        labels = ["BOS"] + [_fmt(b) for b in raw[:-1]]
        m = Model(cfg, W)
        logits, tr = m.forward(idx, trace=True)
        if a.kind == "attn":
            A = tr["attn"][a.layer][0, a.head][: len(raw), : len(raw)].numpy()
            ax.imshow(A, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            n = len(labels)
            if n <= 64:
                ax.set_xticks(range(n), labels, fontsize=7, rotation=90)
                ax.set_yticks(range(n), labels, fontsize=7)
            ax.set_xlabel("source (key) position")
            ax.set_ylabel("query position")
            ax.set_title(f"attention L{a.layer} h{a.head}")
        else:  # loss: bits per position
            lp = torch.log_softmax(logits[0], -1)
            bits = [-lp[t, raw[t]].item() / math.log(2) for t in range(len(raw))]
            ax.bar(range(len(bits)), bits, color="#257de0")
            if len(raw) <= 80:
                ax.set_xticks(range(len(raw)), [_fmt(b) for b in raw], fontsize=7)
            ax.set_ylabel("bits to predict this byte")
            ax.set_title(f"per-byte loss, mean {np.mean(bits):.2f} bits")
    fig.tight_layout()
    fig.savefig(out)
    print(out)


def cmd_peek(a):
    dev = _splits()["dev"]
    s = bytes(dev[a.offset: a.offset + a.bytes]).decode("utf-8", "replace")
    print(f"dev bytes {a.offset}..{a.offset + a.bytes} (read it, don't count it):\n{s}")


def cmd_history(a):
    hist = _history()
    best = min(h["dev_bpb"] for h in hist)
    for h in hist:
        star = " *best" if h["dev_bpb"] == best and h["version"] else ""
        source = f" [gradients from step {h['gradient_step']}]" if "gradient_step" in h else ""
        print(f"v{h['version']:03d}  dev {h['dev_bpb']:.4f}  {h['program'] or '-':40s} {h['message'] or ''}{source}{star}")


def cmd_revert(a):
    v = int(str(a.version).lstrip("v"))
    ck = LAB / "ckpt" / f"v{v:03d}.npz"
    if not ck.exists():
        sys.exit(f"no checkpoint v{v:03d}")
    shutil.copy(ck, LAB / "weights.npz")
    gone = [p for p in _program_files() if int(p.name[:3]) > v]
    if gone:
        dest = PROGRAMS / "_reverted"
        dest.mkdir(exist_ok=True)
        for p in gone:
            shutil.move(p, dest / p.name)
    hist = [h for h in _history() if h["version"] <= v]
    (LAB / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hist))
    for p in (LAB / "ckpt").glob("v*.npz"):
        if int(p.stem[1:]) > v:
            p.unlink()
    print(f"reverted to v{v:03d}; moved {len(gone)} later program(s) to programs/_reverted/")


def cmd_build(a):
    """Rebuild hand-programmed weights from the saved initialisation."""
    cfg = Config.from_json((PROGRAMS / "config.json").read_text())
    ip = PROGRAMS / "init.json"
    W = _init_weights(cfg, json.loads(ip.read_text()) if ip.exists() else {"kind": "zeros"})
    for p in _program_files():
        _run_program(p.read_text(), W, cfg, name=p.name)
        print(f"ran {p.name}")
    if (LAB / "weights.npz").exists():
        cur = _load()
        same = all(np.array_equal(cur[k], W[k]) for k in W)
        print("rebuilt weights", "match" if same else "DIFFER FROM", "lab/weights.npz")
    out = Path(a.out) if a.out else LAB / "built.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    _save(W, out)
    print(f"wrote {out}")


def main(argv=None):
    # Programs may iterate over sets/dicts of strings; fix hash order so `build` is bit-exact.
    if argv is None and (os.environ.get("PYTHONHASHSEED") != "0" or any(k in os.environ for k in PROVIDER_KEYS)):
        env = {k: v for k, v in os.environ.items() if k not in PROVIDER_KEYS}
        os.execve(sys.executable, [sys.executable, "-m", "wsp.lab", *sys.argv[1:]],
                  {**env, "PYTHONHASHSEED": "0"})
    ap = argparse.ArgumentParser(prog="wsp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    for k, v in dict(n_layer=4, d_model=256, n_head=8, d_head=32, d_mlp=1024, ctx=512).items():
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--no_pos_emb", action="store_true")
    p.add_argument("--rope", action="store_true")
    p.add_argument("--norm", action="store_true")
    p.add_argument("--act", default="relu", choices=["relu", "relu2", "gelu"])
    p.add_argument("--qk_norm", action="store_true")
    p.add_argument("--no_bias", action="store_true")
    p.add_argument("--preset", choices=["gd"], help="gd = the gradient-descent baseline's exact network")
    p.add_argument("--init", default="zeros", choices=["zeros", "gd"], help="gd = the baseline's seed-N random weights")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("info"); p.add_argument("--filter")
    p = sub.add_parser("gradients", help="inspect the last training batch during a coach pause")
    p.add_argument("name")
    p.add_argument("--row", type=int, default=0)
    p.add_argument("--col", type=int, default=0)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--cols", type=int, default=8)
    p = sub.add_parser("apply"); p.add_argument("file"); p.add_argument("-m", "--message", default="")
    p.add_argument("--bytes", type=int, default=131_072)
    p = sub.add_parser("eval"); p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--bytes", type=int, default=None)
    p = sub.add_parser("probe"); p.add_argument("text"); p.add_argument("--top", type=int, default=5)
    p = sub.add_parser("lens"); p.add_argument("text"); p.add_argument("--pos", type=int, default=-1)
    p = sub.add_parser("plot"); p.add_argument("kind", choices=["attn", "weights", "loss"])
    p.add_argument("--text", default=""); p.add_argument("--layer", type=int, default=0)
    p.add_argument("--head", type=int, default=0); p.add_argument("--name", default="emb")
    p.add_argument("--rows", type=int); p.add_argument("--cols", type=int); p.add_argument("--out")
    p = sub.add_parser("peek"); p.add_argument("--offset", type=int, default=0)
    p.add_argument("--bytes", type=int, default=1500)
    sub.add_parser("history")
    p = sub.add_parser("revert"); p.add_argument("version")
    p = sub.add_parser("build"); p.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "eval" and a.bytes is None and a.split == "dev":
        a.bytes = 524_288
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
