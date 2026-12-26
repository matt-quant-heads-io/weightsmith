"""Expert-in-the-loop training: an LLM seeds the weights, then steps in every K optimizer steps.

    python coach.py --model openrouter/moonshotai/kimi-k3.1-pro --thinking max

1. The lab is initialised with the gradient-descent baseline's exact network and
   seed-0 random weights. The expert reads a task brief and writes the initial
   weights with the weightsmith tools.
2. Muon/AdamW training runs exactly as baseline/train.py does (same data order,
   learning rates, schedule) in segments of K steps.
3. After each segment the trained weights are committed to the lab and the expert
   gets a training report: train loss per step and by byte class, dev bits/byte,
   per-matrix norms, the plain-Muon run's loss at the same steps, and a loss
   curve. By default the expert can also use the last training batch's gradients.
   Use --gradients norms for the original reports or --no-gradients to hide both.
4. Its edits are copied into the live parameters in place, so the optimizer state
   (Muon momentum, Adam moments) carries on as if nothing happened.

The expert never sees test scores. Hidden test evals every 50 steps use the
same 256 KB slice as baseline/train.py, so the two runs are directly comparable.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("WSP_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT))
from wsp import gradients, lab as L  # noqa: E402
from wsp.model import GD_CPU, Config, Model, bits_per_byte, torch_to_wsp, wsp_views  # noqa: E402

spec = importlib.util.spec_from_file_location("gd_train", ROOT / "baseline" / "train.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

TOOLS = "read,wsp_info,wsp_apply,wsp_eval,wsp_probe,wsp_lens,wsp_plot,wsp_peek,wsp_history,wsp_revert"


# ------------------------------------------------------------- weights glue

def wsp_to_torch_(net, W, c: Config):
    """Copy harness weights into the live torch parameters in place (keeps optimizer state)."""
    with torch.no_grad():
        for name, tensor in wsp_views(net, c).items():
            tensor.copy_(torch.from_numpy(W[name]))


def observe_gradients(net, cfg, stats, step, directory=None):
    """Accumulate squared norms and save raw values only for an upcoming pause."""
    views = wsp_views(net, cfg, gradients=True)
    for name, g in views.items():
        stats[name] += g.square().sum().item()
    if directory is not None:
        gradients.capture(directory, step, views)


CLASS_OF = np.zeros(256, dtype=np.int64)
for b in range(256):
    for ci, (_, fn) in enumerate(L.BYTE_CLASSES):
        if fn(b):
            CLASS_OF[b] = ci
            break
CLASS_NAMES = [n for n, _ in L.BYTE_CLASSES]


# --------------------------------------------------------------------- pi rpc

class Expert:
    def __init__(self, model, thinking, log_path, session=None, gradient_dir=None):
        env = dict(os.environ, WSP_PYTHON=sys.executable)
        env.pop(gradients.ENV, None)
        for key in ("VAST_API_KEY", "VASTAI_API_KEY"):
            env.pop(key, None)
        tools = TOOLS
        if gradient_dir is not None:
            env[gradients.ENV] = str(gradient_dir)
            tools += ",wsp_gradients"
        cmd = ["pi", "--no-mcp", "--no-extensions", "-e", ".pi/extensions/weightsmith.ts",
               "--tools", tools, "--append-system-prompt", "AGENTS.md",
               "--model", model, "--mode", "rpc"] + (["--thinking", thinking] if thinking else []) \
            + (["--session", session] if session else [])
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log_path + ".err", "a"),
                                  text=True, bufsize=1, env=env)
        self.q: queue.Queue = queue.Queue()
        self.log = open(log_path, "a")
        threading.Thread(target=self._read, daemon=True).start()
        self.n = 0

    def _read(self):
        for line in self.p.stdout:
            self.log.write(line)
            self.log.flush()
            try:
                self.q.put(json.loads(line))
            except json.JSONDecodeError:
                pass

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def ask(self, message, images=(), timeout=900):
        """Send a prompt and block until pi settles. Returns (tool_calls, final_text, seconds)."""
        self.n += 1
        while not self.q.empty():
            self.q.get_nowait()
        msg = {"id": f"req-{self.n}", "type": "prompt", "message": message}
        if images:
            msg["images"] = [{"type": "image", "data": d, "mimeType": "image/png"} for d in images]
        self.send(msg)
        t0, calls, text, aborted = time.time(), [], "", False
        while True:
            try:
                e = self.q.get(timeout=5)
            except queue.Empty:
                e = None
            if e is None:
                if self.p.poll() is not None:
                    raise RuntimeError("pi exited")
            elif e.get("type") == "tool_execution_end":
                calls.append(e.get("toolName"))
            elif e.get("type") == "message_end" and e.get("message", {}).get("role") == "assistant":
                t = "".join(c.get("text", "") for c in e["message"]["content"] if c.get("type") == "text")
                if t.strip():
                    text = t
            elif e.get("type") == "agent_settled":
                return calls, text, time.time() - t0
            if not aborted and time.time() - t0 > timeout:
                self.send({"type": "abort"})
                aborted = True
                text += "\n[aborted: intervention time limit]"


# ---------------------------------------------------------------- reporting

def loss_curve_png(log, base_train):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=80)
    st = [r["step"] for r in log["train"]]
    ax.plot(st, [r["bpb"] for r in log["train"]], color="#f47230", lw=1.2, label="this run (train, per step)")
    n = len(st)
    if base_train:
        ax.plot(range(n), [r["bpb"] for r in base_train[:n]], color="#257de0", lw=1.0, alpha=0.8,
                label="plain Muon, same data order (train)")
    for iv in log["interventions"]:
        if iv["kind"] == "segment" and iv["edited"]:
            ax.axvline(iv["step"], color="#999999", lw=0.6, ls=":")
    dv = [(r["step"], r["after_train"]) for r in log["interventions"] if r["kind"] == "segment"]
    if dv:
        ax.plot(*zip(*dv), color="#00b894", marker="o", ms=3, lw=1.2, label="dev bpb at each pause")
    ax.set_ylim(1.2, 8.2 if n < 30 else 5)
    ax.set_xlabel("optimizer step (dotted = you edited weights)")
    ax.set_ylabel("bits per byte")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def report(step, total, seg, lr_mult, seg_log, gstats, w_start, w_now, w_seed, dev_now, dev_class, log, base_train, edit_effect,
           gradient_access):
    lines = [f"## Training pause at step {step} of {total}", ""]
    if edit_effect:
        lines += [edit_effect, ""]
    tl = [r["bpb"] for r in seg_log]
    lines.append(f"Last {seg} steps (LR multiplier now {lr_mult:.2f}; schedule: 10-step warmup, flat, linear cooldown over the last 40% to 0 at step {total}):")
    lines.append("  train bits/byte per step: " + " ".join(f"{x:.3f}" for x in tl))
    if base_train and len(base_train) >= step:
        bl = [r["bpb"] for r in base_train[step - seg:step]]
        lines.append(f"  plain Muon at the same steps (same batches, no expert): mean {np.mean(bl):.3f} vs yours {np.mean(tl):.3f}")
    lines.append(f"  dev bits/byte now (first 128 KB of dev): {dev_now:.4f}")
    prev = [r for r in log["interventions"] if r["kind"] == "segment"]
    if prev:
        lines.append("  dev history at pauses: " + ", ".join(f"s{r['step']}:{r['after_train']:.3f}" for r in prev[-12:]))
    lines.append("")
    lines.append("Train loss by byte class over this segment (bits/byte, share of bytes):")
    for name, bits, share in dev_class:
        lines.append(f"  {name:24s} {bits:6.3f}  {100*share:5.1f}%")
    lines.append("")
    if gradient_access == "full":
        lines.append("wsp_gradients and lib.gradients[name] expose read-only derivatives of mean training loss in nats "
                     f"on batch {step - 1} (zero-based), before the last optimizer update. W includes that update. "
                     "The snapshot stays fixed across edits during this pause.")
    elif gradient_access == "norms":
        lines.append("Only gradient norms are available at this pause.")
    else:
        lines.append("Gradient access is disabled.")
    if gstats is not None:
        lines.append("|grad| is the RMS of per-step Frobenius norms over this segment.")
    lines.append("Weight norm, change during this segment, relative change and change since your seed by matrix")
    grad_header = f" {'|grad|':>9s}" if gstats is not None else ""
    lines.append(f"  {'name':8s}{grad_header} {'|W|':>8s} {'|dW seg|':>9s} {'ratio':>7s} {'|W-seed|':>9s}")
    for k in w_now:
        grad_value = f" {math.sqrt(gstats[k] / seg):9.4f}" if gstats is not None else ""
        wn = float(np.linalg.norm(w_now[k]))
        dw = float(np.linalg.norm(w_now[k] - w_start[k]))
        ds = float(np.linalg.norm(w_now[k] - w_seed[k]))
        lines.append(f"  {k:8s}{grad_value} {wn:8.2f} {dw:9.3f} {dw/(wn+1e-9):7.3f} {ds:9.3f}")
    lines += ["", "The live weights are now the latest version in the lab. Inspect them if useful (wsp_lens, wsp_probe, wsp_plot, wsp_eval), "
              "then either commit weight programs with wsp_apply or change nothing. End your turn to resume training; the optimizer "
              "state (Muon momentum, Adam moments) continues exactly where it was. Keep it brief: a few tool calls at most per pause."]
    return "\n".join(lines)


TASK = """You are the expert in an experiment: a small transformer is trained with gradient descent, and you can set its weights before training and step in every {seg} steps.

THE TASK THE MODEL LEARNS. Next-byte prediction on enwik8: the first 100 MB of an English Wikipedia XML dump (article text with [[links]], {{{{templates}}}}, '''bold''', &amp; / &lt; entities, tables with | and !, some UTF-8). Input is raw bytes 0-255, with BOS=256 at position 0 of each 512-byte chunk. The loss is cross-entropy in bits per byte (8.00 = uniform; gzip 2.82, xz 2.17, PPMd 1.85, a 100M hand-built model 1.54; a plain Muon run of this exact network reaches about 1.51 on this slice after 1,200 steps).

THE NETWORK (call wsp_info for the exact forward pass): 6 layers, d_model 384, 6 heads of 64, d_mlp 1536, RMSNorm with no gain before attention, MLP and head, per-head q/k RMSNorm, rotary positions, relu^2 MLP, no biases, 10.8M parameters. The lab currently holds the standard random init (emb ~ N(0,1), block matrices small uniform, wo / w2 / head zero), at 8.006 bits/byte.

THE TRAINING. {total} steps, batch 32 x 512 bytes from the first 90 MB. Muon (Newton-Schulz orthogonalised Nesterov momentum 0.95, lr 0.03, scaled by sqrt(max(1, rows/cols))) on every block matrix (wq, wk, wv, wo, w1, w2); AdamW (lr 0.008, betas 0.9/0.95, no weight decay) on emb and head. 10-step warmup, flat, then linear cooldown to 0 over the last 40%. Muon updates have a fixed spectral size regardless of gradient scale, so a matrix you set with very large norm will barely move, and one with small norm will be rewritten quickly. Your edits keep the optimizer state.

YOUR JOB NOW (the seed). Write the initial weights with wsp_apply, from your understanding of what a trained byte-level model of this text should contain: e.g. a unigram prior in the head, byte identity in the embedding, previous-byte / induction attention patterns, n-gram MLP features. Think about what will help gradient descent most rather than what scores best before training: a good seed makes useful structure easy to refine and does not lock matrices into shapes training cannot fix. You may keep, rescale or overwrite any random weights. Spend at most about 15 tool calls, then end your turn and training starts. Every {seg} steps you will get a training report and can intervene again (or not). Follow AGENTS.md. No gradients are available for the seed. Each pause will specify what gradient information you may use."""


# ---------------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openrouter/moonshotai/kimi-k3.1-pro")
    ap.add_argument("--thinking", default="max")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--segment", type=int, default=20)
    access = ap.add_mutually_exclusive_group()
    access.add_argument("--gradients", choices=("full", "norms", "off"), nargs="?", const="full",
                        help="expert access to training gradients (default full, or inherit on resume)")
    access.add_argument("--no-gradients", dest="gradients", action="store_const", const="off",
                        help="hide gradient tensors and norms from the expert, keep training unchanged")
    ap.add_argument("--seed_timeout", type=int, default=1800)
    ap.add_argument("--pause_timeout", type=int, default=480)
    ap.add_argument("--image_every", type=int, default=5)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/state.pt after a crash")
    ap.add_argument("--session", help="pi session file to continue (the expert's conversation)")
    ap.add_argument("--replay_seed", type=int, help="crash before any state.pt: lab version holding the seed weights")
    ap.add_argument("--replay_until", type=int, default=0, help="with --replay_seed: pauses up to this step had no edits; replay them without the expert")
    ap.add_argument("--out", default="runs/coach")
    ap.add_argument("--baseline", default="baseline/runs/cpu-10m.json")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    old = None
    if args.resume or args.replay_seed is not None:
        old = json.loads((out / "log.json").read_text())
    if args.gradients is None:
        # Logs from before tensor access had norms only.
        args.gradients = old.get("gradient_access", "norms") if old is not None else "full"
    tmp = tempfile.TemporaryDirectory(prefix="weightsmith-") if args.gradients == "full" else nullcontext()
    with tmp as folder:
        run(args, out, old, Path(folder) / "gradients" if folder else None)


def run(args, out, old, gradient_dir):
    cfg = Config(**GD_CPU)
    fresh = old is None
    if fresh:
        subprocess.run([sys.executable, "-m", "wsp.lab", "init", "--force", "--preset", "gd", "--init", "gd", "--seed", "0"], cwd=ROOT, check=True)
    base = json.load(open(ROOT / args.baseline)) if Path(ROOT / args.baseline).exists() else {}
    base_train = base.get("train", [])

    data = np.memmap(ROOT / "data" / "enwik8", dtype=np.uint8, mode="r")
    train, dev, test = data[:90_000_000], np.asarray(data[90_000_000:90_131_072]), np.asarray(data[95_000_000:95_262_144])

    def save_log():
        json.dump(log, open(out / "log.json", "w"), indent=1)

    expert = Expert(args.model, args.thinking, str(out / "expert_events.jsonl"), session=args.session, gradient_dir=gradient_dir)
    resume_note = ""
    if fresh:
        log = dict(args=vars(args), gradient_access=args.gradients, train=[], hidden_test=[], interventions=[], started=time.time())
        calls, text, secs = expert.ask(TASK.format(seg=args.segment, total=args.steps), timeout=args.seed_timeout)
        W_seed = L._load()
        seed_dev = bits_per_byte(Model(cfg, W_seed), dev)[0]
        log["interventions"].append(dict(kind="seed", step=0, tool_calls=calls, seconds=secs, dev_after=seed_dev, note=text[-2000:]))
        print(f"seed: {len(calls)} tool calls, {secs/60:.1f} min, dev {seed_dev:.4f}", flush=True)
        save_log()
        np.savez(out / "seed_weights.npz", **W_seed)
    else:
        old["gradient_access"] = args.gradients
        resume_note = ("(Note from the operator: the machine running this experiment restarted. Training was restored exactly "
                       "where it was: same weights, optimizer state and data order. Follow the current gradient access setting.)")
        if args.replay_seed is not None:
            W_seed = L._load(L.LAB / "ckpt" / f"v{args.replay_seed:03d}.npz")
            subprocess.run([sys.executable, "-m", "wsp.lab", "revert", str(args.replay_seed)], cwd=ROOT, check=True)
            log = dict(old, train=[], hidden_test=[], interventions=[i for i in old["interventions"] if i["kind"] == "seed"],
                       replayed_until=args.replay_until)
            np.savez(out / "seed_weights.npz", **W_seed)
        else:
            log = old
            W_seed = dict(np.load(out / "seed_weights.npz"))

    # ---- model + optimizers, exactly as baseline/train.py
    torch.manual_seed(0)
    net = T.ByteGPT(cfg.n_layer, cfg.d_model, cfg.n_head, cfg.ctx)
    wsp_to_torch_(net, W_seed, cfg)
    gen = torch.Generator().manual_seed(0)
    matrices = [p for n, p in net.blocks.named_parameters() if p.ndim == 2]
    others = list(net.emb.parameters()) + list(net.head.parameters())
    muon = T.Muon(matrices, lr=0.03)
    adam = torch.optim.AdamW(others, lr=0.008, betas=(0.9, 0.95), weight_decay=0.0)
    opt_base = [(o, [g["lr"] for g in o.param_groups]) for o in (muon, adam)]
    steps, warm, cool = args.steps, 10, 0.4

    def lr_mult(s):
        if s < warm:
            return (s + 1) / warm
        cs = steps * (1 - cool)
        return 1.0 if s < cs else max(0.0, (steps - s) / (steps - cs))

    def hidden_test(s):
        b = T.bpb(net, test, cfg.ctx, "cpu")
        log["hidden_test"].append(dict(step=s, bpb=b, seconds=time.time() - log["started"]))
        print(f"  [hidden] step {s} test(256KB) {b:.3f}", flush=True)

    edit_effect = ""
    step = 0
    if args.resume:
        st = torch.load(out / "state.pt", weights_only=False)
        net.load_state_dict(st["net"])
        muon.load_state_dict(st["muon"])
        adam.load_state_dict(st["adam"])
        gen.set_state(st["gen"])
        step, edit_effect = st["step"], st["edit_effect"]
        print(f"resumed at step {step}", flush=True)
    else:
        hidden_test(0)

    def save_state():
        torch.save(dict(net=net.state_dict(), muon=muon.state_dict(), adam=adam.state_dict(), gen=gen.get_state(),
                        step=step, edit_effect=edit_effect), out / "state.tmp")
        os.replace(out / "state.tmp", out / "state.pt")
        save_log()
    while step < steps:
        w_start = torch_to_wsp(net, cfg)
        seg_end = min(steps, step + args.segment)
        replay = args.replay_seed is not None and seg_end <= args.replay_until
        will_pause = seg_end < steps and not replay
        gstats = {k: 0.0 for k in w_start} if will_pause and args.gradients != "off" else None
        cls_bits = np.zeros(len(CLASS_NAMES))
        cls_n = np.zeros(len(CLASS_NAMES))
        seg_log = []
        while step < seg_end:
            m = lr_mult(step)
            for o, lrs in opt_base:
                for g, lr in zip(o.param_groups, lrs):
                    g["lr"] = lr * m
            x, y = T.get_batch(train, 32, cfg.ctx, gen)
            logits = net(x)
            nats = F.cross_entropy(logits.view(-1, T.VOCAB), y.view(-1), reduction="none")
            loss = nats.mean()
            loss.backward()
            if gstats is not None:
                observe_gradients(net, cfg, gstats, step, gradient_dir if step + 1 == seg_end else None)
            muon.step()
            adam.step()
            net.zero_grad(set_to_none=True)
            cid = torch.from_numpy(CLASS_OF)[y.view(-1)]
            bits = (nats.detach() / math.log(2)).numpy()
            np.add.at(cls_bits, cid.numpy(), bits)
            np.add.at(cls_n, cid.numpy(), 1)
            r = dict(step=step, bpb=loss.item() / math.log(2))
            log["train"].append(r)
            seg_log.append(r)
            step += 1
            if step % 50 == 0:
                hidden_test(step)
        if step >= steps:
            break

        # ---- pause: commit trained weights, report, let the expert act
        W_now = torch_to_wsp(net, cfg)
        dev_now = bits_per_byte(Model(cfg, W_now), dev)[0]
        L._save(W_now)
        v = L._history()[-1]["version"] + 1
        L._save(W_now, L.LAB / "ckpt" / f"v{v:03d}.npz")
        L._append_history(dict(version=v, program=None, message=f"training: Muon steps {step - args.segment}-{step - 1}",
                               dev_bpb=dev_now, time=time.time()))
        tot = cls_n.sum()
        if replay:
            log["interventions"].append(dict(kind="segment", step=step, tool_calls=[], seconds=0, edited=False,
                                             after_train=dev_now, dev_after=dev_now, note="(replayed after restart: no edit, as in the original run)"))
            edit_effect = f"Your last pause (step {step}): you made no edit. Training then continued from there."
            print(f"replayed pause @ {step}: dev {dev_now:.4f}", flush=True)
            save_state()
            continue
        dev_class = [(CLASS_NAMES[i], cls_bits[i] / cls_n[i], cls_n[i] / tot) for i in range(len(CLASS_NAMES)) if cls_n[i]]
        msg = report(step, steps, args.segment, lr_mult(step), seg_log, gstats, w_start, W_now, W_seed, dev_now, dev_class,
                     log, base_train, edit_effect, args.gradients)
        if resume_note:
            msg, resume_note = resume_note + "\n\n" + msg, ""
        # a loss-curve image every `image_every` pauses keeps the context small
        imgs = [loss_curve_png(log, base_train)] if (step // args.segment) % args.image_every == 1 else []
        try:
            calls, text, secs = expert.ask(msg, images=imgs, timeout=args.pause_timeout)
        finally:
            if gradient_dir is not None:
                shutil.rmtree(gradient_dir)
        W_after = L._load()
        edited = any(not np.array_equal(W_after[k], W_now[k]) for k in W_now)
        dev_after = bits_per_byte(Model(cfg, W_after), dev)[0] if edited else dev_now
        if edited:
            wsp_to_torch_(net, W_after, cfg)
        log["interventions"].append(dict(kind="segment", step=step, tool_calls=calls, seconds=secs, edited=edited,
                                         gradient_access=args.gradients,
                                         after_train=dev_now, dev_after=dev_after, note=text[-1500:]))
        edit_effect = (f"Your last pause (step {step}): you {'edited weights, dev ' + f'{dev_now:.4f} -> {dev_after:.4f}' if edited else 'made no edit'}. "
                       f"Training then continued from there.")
        print(f"pause @ {step}: {len(calls)} calls, {secs:.0f}s, edited={edited}, dev {dev_now:.4f} -> {dev_after:.4f}", flush=True)
        save_state()

    W_final = torch_to_wsp(net, cfg)
    L._save(W_final)
    full = T.bpb(net, np.asarray(data[95_000_000:]), cfg.ctx, "cpu")
    log.update(final_test_bpb=full, finished=time.time())
    save_log()
    np.savez(out / "final_weights.npz", **W_final)
    print(f"final test bpb (full 5 MB): {full:.4f}  baseline: {base.get('final_test_bpb')}", flush=True)
    expert.send({"type": "abort"})
    expert.p.terminate()


if __name__ == "__main__":
    main()
