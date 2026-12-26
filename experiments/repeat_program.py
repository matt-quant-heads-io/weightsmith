"""Repeat the no-feedback LM50 programmer with the original memory format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .feedback_data import ROOT
from .feedback_loop import Session, public, run

SEEDS = tuple(range(77, 82))


class ReplicationSession(Session):
    """Keep the experiment's original response to recall, without newer slot-history fields."""

    def read(self, name, args):
        if name == "wsp_recall":
            return dict(
                slots={s: self.programs[-1].get(s) for s in args.get("slots", [])},
                rounds=[public(self.history[i - 1], self.feedback) for i in args.get("rounds", [])],
            )
        return super().read(name, args)


def check_header(path):
    if json.loads(path.read_text()) != json.loads((ROOT / "control/header.json").read_text()):
        raise ValueError("programmer setup differs from the original experiment")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", type=int, choices=SEEDS, help="id of the corresponding AdamW initialization")
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = args.root / str(args.pair) / "control"
    if (folder / "lock.json").exists():
        p.error("already completed")
    run(ReplicationSession("control"), folder)
    check_header(folder / "header.json")
