"""Verify public teacher results without the raw datasets, a GPU or provider access."""

import csv
import unittest

import torch

from experiments.looped import layers, step
from experiments.repeat_sudoku import ROOT as PREVIOUS
from experiments.repeat_sudoku import hash_weights
from experiments.repeat_train import read
from experiments.teacher_sudoku import compile_selections, designs
from experiments.teachers import MODELS, ROOT

SUDOKU = ROOT / "sudoku"


def read_table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class SudokuTeachers(unittest.TestCase):
    def test_same_heldout_rows_and_cpu_spot_checks(self):
        results = read_table(SUDOKU / "results.csv")
        prior = read_table(PREVIOUS / "results.csv")
        self.assertEqual(len(results), 2048)
        self.assertEqual([r["row"] for r in results], [r["row"] for r in prior])
        scores = read(SUDOKU / "scores.json")
        checks = read(SUDOKU / "cpu.json")
        self.assertEqual(set(scores), set(MODELS))
        for name, v in scores.items():
            self.assertEqual(len(checks[name]), 8)
            for record in checks[name]:
                r = results[record["offset"]]
                self.assertEqual(record["row"], int(r["row"]))
                for field in ("loops", "fixed", "nonfinite", "exact"):
                    self.assertEqual(record[field], int(r[name if field == "exact" else name + "_" + field]))
            self.assertEqual(v["puzzles"], len(results))
            self.assertEqual(v["exact"], sum(int(r[name]) for r in results))
            for k in ("fixed", "nonfinite"):
                self.assertEqual(v[k], sum(int(r[name + "_" + k]) for r in results))
        for a, b in zip(results, prior, strict=True):
            self.assertEqual(a["kimi"], b["run1"])
            for name in ("astra", "opus", "carbon"):
                self.assertEqual(a[name], "1")
                self.assertEqual(a[name + "_loops"], b["published_loops"])

    def test_contradiction_rollback_in_the_five_actual_programs(self):
        lock = read(SUDOKU / "locked.json")
        self.assertEqual(designs(SUDOKU), lock["records"])
        self.assertEqual(len(set(lock["weights"].values())), 5)
        for name, w in compile_selections(SUDOKU):
            self.assertEqual(hash_weights(w), lock["weights"][name])
            _, blocks = layers(w, "cpu")
            # Same never-guessed cell with forced digits 2 and 9 as in test_replication.py.
            x = torch.zeros(1, 1, 128)
            x[0, 0, [1, 8, 20, 114, 122, 123]] = 1
            x[0, 0, [10, 58]] = 5
            x[0, 0, 119] = 34
            z = step(x, blocks[-2:])[0, 0]
            torch.testing.assert_close(z[:11], torch.zeros(11))
            bans = {"kimi": 2, "qwen": 3}.get(name, 0)
            self.assertEqual(z[11:20].tolist(), [1.0] * bans + [0.0] * (9 - bans))
