"""Deterministic split commitments for the two-arm LM50 experiment."""

import hashlib
import json
from pathlib import Path

from .arc import HASHES, records
from .induction import digest

ROOT = Path(__file__).resolve().parents[1] / "runs/2026-12-26-feedback"
DEV = Path("data/arc")
EXT = Path("data/arc-independent")
EXTERNAL = {
    "hard": "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
    "open": "cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3",
}
EXCLUDE = {0, 1, 2, 3, 4, 5, 6, 7, 10, 20}
STEPS = 200


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def heldout(dev=DEV, ext=EXT):
    """Only used for split commitments and scoring. The controller reads validation only."""
    import pyarrow.parquet as pq

    def stem(q):
        return " ".join(q.lower().split())

    seen = {stem(r["question"]) for s in ("validation", "test", "challenge") for r in records(dev, s)}
    easy = records(dev, "train")
    seen.update(stem(easy[i]["question"]) for i in EXCLUDE)

    def unique(rows):
        result = []
        for i, row in enumerate(rows):
            k = stem(row["question"])
            if k not in seen:
                result.append(dict(row, index=i))
                seen.add(k)
        return result

    result = {"easy": unique(easy)}
    for name, code in EXTERNAL.items():
        p = ext / (name + ".parquet")
        if digest(p) != code:
            raise ValueError("unexpected dataset")
        rows = []
        for row in pq.read_table(p).to_pylist():
            choices = row["choices"]
            rows.append(
                dict(
                    id=row["id"],
                    question=row["question" if name == "hard" else "question_stem"],
                    answers=choices["text"],
                    gold=choices["label"].index(row["answerKey"]),
                )
            )
        result[name] = unique(rows)
    return result


def commitment(splits):
    return dict(
        dataset_hashes={**HASHES, **EXTERNAL},
        exclude=sorted(EXCLUDE),
        splits={k: dict(n=len(v), sha256=fingerprint(v)) for k, v in splits.items()},
    )


if __name__ == "__main__":
    print(json.dumps(commitment(heldout()), indent=2))
