"""Training gradients shared by the coach and its short-lived lab processes."""

import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .model import param_shapes

ENV = "WSP_GRADIENTS_DIR"


def capture(directory: Path, step: int, views):
    """Stage one pre-update tensor at a time in host memory. Publish the step last."""
    directory.mkdir(mode=0o700)
    for name, tensor in views.items():
        np.save(directory / f"{name}.npy", tensor.cpu().numpy(), allow_pickle=False)
    (directory / "step").write_text(str(step))


class Gradients(Mapping):
    """Read-only training gradients, mapped only when a program requests them."""

    def __init__(self, directory: Path, step: int, cfg):
        if int((directory / "step").read_text()) != step:
            raise ValueError("gradient snapshot does not match the requested step")
        self.step = step
        self._directory = directory
        self._shapes = param_shapes(cfg)
        self.read = set()

    def __len__(self):
        return len(self._shapes)

    def __iter__(self):
        return iter(self._shapes)

    def __getitem__(self, name):
        shape = self._shapes[name]  # Only known parameter names may become paths.
        g = np.load(self._directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if g.shape != shape or g.dtype != np.float32:
            raise ValueError(f"unexpected gradient for {name}: {g.shape}, {g.dtype}")
        self.read.add(name)
        return g


def current(cfg):
    directory = os.environ.get(ENV)
    if directory:
        marker = Path(directory) / "step"
        if marker.is_file():
            return Gradients(marker.parent, int(marker.read_text()), cfg)
    return None
