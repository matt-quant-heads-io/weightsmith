"""Check hardware, gradient export, a scoped weight edit and an exact continuation."""

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from wsp import gradients
from wsp.model import Config, LM_50M, wsp_views
from wsp.trainer import Schedule, Trainer


def smoke(device, *, tiny=False):
    cfg = Config(**LM_50M)
    schedule = Schedule()
    if tiny:
        cfg = Config(**dict(LM_50M, n_layer=2, d_model=32, n_head=2, d_head=16, d_mlp=128,
                            vocab_size=512, ctx=16))
        schedule = Schedule(batch=4, microbatch=1, warmup=5)
    trainer = Trainer(cfg, schedule, device, data_id="synthetic")
    params = sum(p.numel() for p in trainer.net.parameters())
    if not tiny and params != 50331648:
        raise ValueError("unexpected parameter count")
    data = np.random.default_rng(0).integers(2, cfg.vocab_size, 16 * trainer.tokens_per_step, dtype=np.uint16)
    validation = data[-trainer.tokens_per_step:]
    initial = trainer.evaluate(validation)
    if abs(initial - math.log(cfg.vocab_size)) > 1e-4:
        raise ValueError("a zero output projection should predict uniformly")
    for _ in range(3):
        trainer.update(data)
    if trainer.amp:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    for _ in range(8):
        trainer.update(data)
    if trainer.amp:
        torch.cuda.synchronize()
    throughput = 8 * trainer.tokens_per_step / (time.monotonic() - t0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        snap = root / "snapshot"
        trainer.update(data, lambda step, views: gradients.capture(snap, step, views))
        g = gradients.Gradients(snap, int((snap / "step").read_text()), cfg)
        if g.step != trainer.step - 1 or len(g) != 2 + 6 * cfg.n_layer:
            raise ValueError("incorrect gradient metadata")
        ckpt = root / "state.pt"
        trainer.save(ckpt)
        before = trainer.evaluate(validation)
        name = "L1.wq"
        weights = wsp_views(trainer.net, cfg)[name]
        original = weights.clone()
        region = slice(cfg.d_head, 2 * cfg.d_head)
        delta = torch.from_numpy(g[name][:, region].copy()).to(device)
        weights[:, region].add_(delta, alpha=-0.01)
        changed = weights != original
        if not changed[:, region].any() or changed.sum() != changed[:, region].sum():
            raise AssertionError("the programmed edit must affect only the selected head")
        after = trainer.evaluate(validation)
        trainer.restore(ckpt)
        if not torch.equal(weights, original):
            raise AssertionError("restoring the checkpoint failed to undo the edit")
        reference = trainer.update(data)
        expected = [p.detach().clone() for p in trainer.net.parameters()]
        trainer.restore(ckpt)
        replay = trainer.update(data)
        if replay != reference or not all(torch.equal(a, b) for a, b in zip(expected, trainer.net.parameters())):
            raise AssertionError("continuation differed after checkpoint restore")
        if not all(math.isfinite(x) for x in (initial, before, after, replay)):
            raise FloatingPointError("non-finite loss")
        return dict(device=torch.cuda.get_device_name() if trainer.amp else "cpu",
                    torch_version=str(torch.__version__), synthetic=True, params=params, vocab=cfg.vocab_size,
                    tokens_per_update=trainer.tokens_per_step, tokens_per_second=round(throughput),
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20) if trainer.amp else None,
                    checkpoint_bytes=ckpt.stat().st_size, gradient_step=g.step, matrices=len(g),
                    changed=int(changed.sum()), exact_restore=True, initial_nats=initial,
                    pre_edit_nats=before, post_edit_nats=after)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--tiny", action="store_true", help="exercise the same path with a small CPU fixture")
    args = ap.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    print("WEIGHTSMITH_SMOKE", json.dumps(smoke(args.device, tiny=args.tiny)), flush=True)
