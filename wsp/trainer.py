"""A single deterministic token stream, with pause points for weight programs."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from baseline.train import ByteGPT, Muon
from .model import Config, wsp_views


@dataclass(frozen=True)
class Schedule:
    steps: int = 4000
    batch: int = 32
    microbatch: int = 8
    warmup: int = 100
    cooldown: float = 0.4
    muon_lr: float = 0.03
    adam_lr: float = 0.003
    seed: int = 0

    def __post_init__(self):
        if min(self.steps, self.batch, self.microbatch) < 1 or self.batch % self.microbatch:
            raise ValueError("use a positive step count and a batch divisible by microbatch")
        if self.warmup < 0 or not 0 < self.cooldown <= 1:
            raise ValueError("invalid warmup or cooldown")

    def multiplier(self, step):
        return min(1., (step + 1) / max(1, self.warmup), (self.steps - step) / (self.steps * self.cooldown))


class Trainer:
    """Own a live model and optimizers. The current update determines the data offset."""

    def __init__(self, cfg: Config, schedule: Schedule, device: str, *, data_id: str):
        if not (cfg.d_head * cfg.n_head == cfg.d_model and cfg.d_head % 2 == 0 and
                cfg.d_mlp == 4 * cfg.d_model and cfg.rope and cfg.norm and cfg.qk_norm and
                cfg.act == "relu2" and not cfg.pos_emb and not cfg.bias):
            raise ValueError("the trainer requires the ByteGPT block configuration")
        if not 0 <= cfg.bos_id < cfg.vocab_size:
            raise ValueError("BOS must belong to the vocabulary")
        self.cfg, self.schedule = cfg, schedule
        self.device = torch.device(device)
        self.amp = self.device.type == "cuda"
        if self.amp and not torch.cuda.is_bf16_supported():
            raise RuntimeError("this experiment requires a BF16-capable GPU")
        self.data_id = data_id
        self.step = 0
        self.tokens_per_step = schedule.batch * cfg.ctx
        torch.manual_seed(schedule.seed)
        self.net = ByteGPT(cfg.n_layer, cfg.d_model, cfg.n_head, cfg.ctx, cfg.vocab_size).to(self.device)
        self.muon = Muon(self.net.blocks.parameters(), lr=schedule.muon_lr)
        self.adam = torch.optim.AdamW([self.net.emb.weight, self.net.head.weight],
                                      lr=schedule.adam_lr, betas=(0.9, 0.95), weight_decay=0.)

    def _batches(self, tokens):
        cfg = self.cfg
        if len(tokens) == 0 or len(tokens) % cfg.ctx:
            raise ValueError("expected a whole number of complete contexts")
        size = self.schedule.microbatch * cfg.ctx
        for start in range(0, len(tokens), size):
            chunk = np.asarray(tokens[start:start + size], dtype=np.int64).reshape(-1, cfg.ctx)
            if chunk.min() < 0 or chunk.max() >= cfg.vocab_size:
                raise ValueError("token id outside vocabulary")
            y = torch.from_numpy(chunk).to(self.device)
            x = torch.empty_like(y)
            x[:, 0], x[:, 1:] = cfg.bos_id, y[:, :-1]
            yield x, y

    def _loss_sum(self, x, y):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            logits = self.net(x)
            return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")

    @torch.no_grad()
    def evaluate(self, tokens):
        """Mean NLL in nats per target, including a possibly smaller final batch."""
        self.net.eval()
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        for x, y in self._batches(tokens):
            total += self._loss_sum(x, y)
        return total.item() / len(tokens)

    def update(self, stream, observe=None):
        """Expose the mean gradient over the entire batch before either optimizer runs."""
        s = self.schedule
        start = self.step * self.tokens_per_step
        end = start + self.tokens_per_step
        if self.step >= s.steps or end > len(stream):
            raise ValueError("schedule or training stream exhausted")
        self.net.train()
        self.net.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for x, y in self._batches(stream[start:end]):
            loss = self._loss_sum(x, y) / self.tokens_per_step
            loss.backward()
            total += loss.detach()
        nats = total.item()
        if not math.isfinite(nats):
            raise FloatingPointError(f"non-finite training loss at update {self.step}")
        if observe is not None:
            observe(self.step, wsp_views(self.net, self.cfg, gradients=True))
        for opt, lr in [(self.muon, s.muon_lr), (self.adam, s.adam_lr)]:
            opt.param_groups[0]["lr"] = lr * s.multiplier(self.step)
            opt.step()
        self.net.zero_grad(set_to_none=True)
        self.step += 1
        return nats

    def save(self, path: Path):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(config=asdict(self.cfg), schedule=asdict(self.schedule), data_id=self.data_id,
                        step=self.step, net=self.net.state_dict(), muon=self.muon.state_dict(),
                        adam=self.adam.state_dict(), rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state(self.device) if self.amp else None), tmp)
        os.replace(tmp, path)

    def restore(self, path: Path):
        # Load to host first so a fork never needs two full optimizer states on the GPU.
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["config"], state["schedule"], state["data_id"]) != (
                asdict(self.cfg), asdict(self.schedule), self.data_id):
            raise ValueError("checkpoint configuration, schedule or data differs")
        self.net.load_state_dict(state["net"])
        self.muon.load_state_dict(state["muon"])
        self.adam.load_state_dict(state["adam"])
        torch.set_rng_state(state["rng"])
        if self.amp and state["gpu_rng"] is not None:
            torch.cuda.set_rng_state(state["gpu_rng"], self.device)
        self.step = state["step"]
