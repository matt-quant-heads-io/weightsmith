"""Keep selected weight regions fixed across both Muon and AdamW updates."""

from __future__ import annotations

import torch

from wsp.model import wsp_views

from .edits import selections


class WeightLocks:
    """Take an immutable snapshot, zero gradients, then project back after each optimizer step.

    Muon's orthogonalization can fill in a zeroed gradient region. Projecting after
    the step also protects against optimizer momentum and decoupled weight decay.
    Locks attach to the live weights. Recreate them after loading a checkpoint.
    """

    def __init__(self, trainer, regions):
        self.trainer = trainer
        views = wsp_views(trainer.net, trainer.cfg)
        self.parts = []
        self.size = 0
        rectangles = {}
        for selection in regions:
            if not isinstance(selection, dict) or not isinstance(selection.get("matrix"), str):
                raise ValueError("each lock needs a matrix name")
            if set(selection) - {"matrix", "layers", "heads", "rows", "cols"}:
                raise ValueError("use weight selectors only")
            for axis in ("rows", "cols"):
                if axis in selection:
                    bounds = selection[axis]
                    if (
                        not isinstance(bounds, (list, tuple))
                        or len(bounds) != 2
                        or any(type(i) is not int for i in bounds)
                    ):
                        raise ValueError("expected a pair of integer bounds")
            for key, region in selections(selection, trainer.cfg):
                w = views[key]
                rect = []
                for s, n in zip(region, w.shape, strict=True):
                    lo = 0 if s.start is None else s.start
                    hi = n if s.stop is None else s.stop
                    if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= n:
                        raise ValueError("invalid lock bounds")
                    rect.append((lo, hi))
                for prev in rectangles.setdefault(key, []):
                    if all(a < d and c < b for (a, b), (c, d) in zip(rect, prev, strict=True)):
                        raise ValueError(f"overlapping locks on {key}")
                rectangles[key].append(rect)
                x = w[region]
                self.parts.append((key, region, x, x.clone()))
                self.size += x.numel()

    @torch.no_grad()
    def mask(self, step, gradients):
        for key, region, _, _ in self.parts:
            gradients[key][region].zero_()

    @torch.no_grad()
    def restore(self):
        for _, _, x, original in self.parts:
            x.copy_(original)

    @torch.no_grad()
    def verify(self):
        for key, _, x, original in self.parts:
            if not torch.equal(x, original):
                raise ValueError(f"protected region changed in {key}")

    def update(self, stream, observe=None):
        if not self.parts:
            return self.trainer.update(stream, observe)

        def inspect_then_mask(step, gradients):
            if observe is not None:
                observe(step, gradients)
            self.mask(step, gradients)

        try:
            return self.trainer.update(stream, inspect_then_mask)
        finally:
            self.restore()
