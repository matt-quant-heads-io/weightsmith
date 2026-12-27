"""Create an offline teacher comparison. No provider calls or dataset files needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .feedback_replay import rows
from .repeat_train import PAIRS, read
from .teacher_train import ROUNDS
from .teachers import MODELS, ROOT


def pack(root):
    arc = read(root / "arc/scores.json")
    sudoku = read(root / "sudoku/scores.json")
    teachers = {}
    for name in MODELS:
        session = arc["teachers"][name]
        lab = read(root / "sudoku" / name / "attempts.json")
        history = rows(root / "arc" / name / "control/ledger.jsonl")
        header = read(root / "arc" / name / "control/header.json")
        if len(history) != ROUNDS or history[-1]["weights"] != arc["models"][f"program-{name}"]["weights"]:
            raise ValueError("missing or changed edits")
        rating = sudoku.get(name)
        if bool(rating) != (lab["selected"] is not None):
            raise ValueError("inconsistent selection")
        teachers[name] = dict(
            effort=session["profile"]["effort"],
            calls=session["calls"],
            notice=session.get("limit_notice"),
            cost=session["usage"]["cost"],
            seconds=session["seconds"],
            slots=session["slots"],
            curves=[header["initial"]["accuracy"]] + [e["accuracy"] for e in history],
            changes=[
                dict(
                    note=e["note"], layer=e["edits"][0].get("layer"), slot=e["slots"][0], delta=e["delta_pp"]
                )
                for e in history
            ],
            sudoku=None
            if not rating
            else dict(
                exact=rating["exact"], n=rating["puzzles"], fixed=rating["fixed"], nonzero=rating["nonzero"]
            ),
        )
    return dict(
        teachers=teachers,
        summary=arc["metrics"],
        details={k: r["metrics"] for k, r in arc["models"].items()},
        seeds=PAIRS,
    )


def render(data):
    text = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    return Path(__file__).with_suffix(".html").read_text().replace("__MEASUREMENTS__", text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(render(pack(args.root)))
