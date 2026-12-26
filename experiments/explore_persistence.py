"""Build a self-contained local comparison from the public measurements. No server needed."""

import argparse
import json
from pathlib import Path

from .plot_persistence import NAMES


def build(folder, output):
    evidence = json.loads((folder / "evidence.json").read_text())
    scores = json.loads((folder / "scores.json").read_text())
    table = {}
    for seed, arms in evidence.items():
        table[seed] = {}
        for arm, r in arms.items():
            d = dict(
                validation=[x["nats"] for x in r["validation"]],
                train=r["train_means"],
                feedback=[x["feedback"] for x in r["probes"]],
                protected=r["protected"],
            )
            for probe in ("ordinary", "ambiguous"):
                for mode in ("intact", "disabled"):
                    d[probe + "_" + mode] = [p[mode][probe]["both_swaps_correct"] for p in r["probes"]]
            for kind in ("novel", "repeat_hit", "repeat_miss"):
                d[kind] = [p["groups"][kind]["nats"] for p in r["probes"]]
            for field in ("test_nats", "validation_nats", "crossing_tokens"):
                d[field] = scores["seeds"][seed]["arms"][arm][field]
            table[seed][arm] = d
    times = [p["step"] for p in evidence["0"]["A"]["probes"]]
    path = folder / "matcher.json"
    matcher = json.loads(path.read_text()) if path.is_file() else []
    for row in matcher:
        if row["checkpoint"] != evidence[str(row["seed"])]["H"]["test"]["checkpoint"]:
            raise ValueError("mismatched matcher trace")
    data = json.dumps(
        dict(
            entries=table,
            names=NAMES,
            times=times,
            matcher=matcher,
            documents=scores["test"]["documents"],
            tokens=scores["test"]["tokens"],
        ),
        separators=(",", ":"),
        allow_nan=False,
    )
    template = Path(__file__).with_name("persistence_view.html").read_text()
    output.write_text(template.replace("/*MEASUREMENTS*/", data.replace("<", "\\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path("comparison.html"))
    args = parser.parse_args()
    build(args.folder, args.output)
