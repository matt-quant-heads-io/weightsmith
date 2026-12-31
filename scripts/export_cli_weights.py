"""Build the portable CLI data from the original experiment programs on Linux.

Run from the repository root with python -m scripts.export_cli_weights.
The installed CLI loads numbers only. It never evaluates a downloaded program.
"""

import gzip
import json
from pathlib import Path

import numpy as np
import torch

from experiments.arc import NO, YES, weight_digest
from experiments.feedback_replay import ROOT, locked, sequence
from experiments.science_circuits import build, initialize, transition
from experiments.score_arc import DEFAULT as ARC
from experiments.sudoku_design import base, install
from experiments.sudoku_search import DEFAULT as SUDOKU

OUT = Path(__file__).resolve().parents[1] / "weightsmith_cli" / "assets"


def encode(x):
    return json.dumps(
        x, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def sparse(weights):
    result = {}
    for name, array in weights.items():
        a = np.asarray(array)
        ids = np.flatnonzero(a)
        result[name] = [a.shape, ids.tolist(), a.flat[ids].tolist()]
    return result


def sudoku():
    matrices = install(base(), json.loads(SUDOKU.read_text())["source"])
    assert sum(np.count_nonzero(m) for m in matrices.values()) == 1976
    assert sum(m.size for m in matrices.values()) == 185856
    (OUT / "sudoku.json").write_bytes(encode(sparse(matrices)) + b"\n")


def science():
    # Patches here are differences between *consecutive* checkpoints even
    # when the teacher branched from an earlier edit. Include erased entries.
    trainer, tok = build()
    pack = {
        "tokenizer": json.loads(ARC.with_name("tokenizer.json").read_bytes()),
        "yes": YES,
        "no": NO,
    }
    for mode in ("feedback", "control"):
        final, rows, header = locked(ROOT, mode)
        programs = sequence(tok, rows)
        tensors = initialize(trainer)
        assert weight_digest(trainer) == header["weights"]
        pack["base"] = sparse(tensors)
        views = {name: v.detach().numpy() for name, v in tensors.items()}
        previous = {name: v.copy(order="K") for name, v in views.items()}
        patches = []
        for i, row in enumerate(rows, 1):
            transition(tensors, tok, programs[i - 1], programs[i])
            if weight_digest(trainer) != row["weights"]:
                raise ValueError(f"Checkpoint mismatch at {mode} round {i}")
            patch = {}
            for name, a in views.items():
                old = previous[name]
                if np.array_equal(a, old):
                    continue
                ids = np.flatnonzero(a != old)
                patch[name] = [ids.tolist(), a.flat[ids].tolist()]
                np.copyto(old, a)
            patches.append(patch)
        assert final["weights"] == rows[-1]["weights"]
        pack[mode] = patches
        print(mode, len(patches), "verified checkpoints", flush=True)
    # Omit timestamp and original filename so repeated builds are reproducible.
    with (
        (OUT / "arc.json.gz").open("wb") as dest,
        gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as stream,
    ):
        stream.write(encode(pack))


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    sudoku()
    science()
