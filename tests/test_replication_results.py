"""Validate the archived measurements without model calls or external data files."""

import csv
import unittest

from experiments.repeat_sudoku import DEFAULT, N
from experiments.repeat_sudoku import ROOT as SUDOKU
from experiments.repeat_train import read


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class SudokuResults(unittest.TestCase):
    def test_new_puzzles_and_all_denominators(self):
        results = rows(SUDOKU / "results.csv")
        prior = {r["row"] for r in rows(DEFAULT.parent / "results.csv")}
        indices = {r["row"] for r in results}
        self.assertEqual(len(results), N)
        self.assertEqual(len(indices), N)
        self.assertTrue(indices.isdisjoint(prior))
        scores = read(SUDOKU / "scores.json")
        self.assertEqual(scores.keys(), read(SUDOKU / "locked.json")["weights"].keys())
        for name, m in scores.items():
            self.assertEqual(m["puzzles"], N)
            self.assertEqual(m["blanks"], sum(int(r["blanks"]) for r in results))
            self.assertEqual(m["exact"], sum(int(r[name]) for r in results))
            if "fixed" in m:
                for k in ("fixed", "nonfinite"):
                    self.assertEqual(m[k], sum(int(r[name + "_" + k]) for r in results))
                self.assertTrue(
                    all(
                        int(r[name]) <= int(r[name + "_fixed"]) <= 1 - int(r[name + "_nonfinite"])
                        for r in results
                    )
                )
        self.assertTrue(all(r["run1"] == r["run2"] == r["unfinished3"] for r in results))
        self.assertIsNone(read(SUDOKU / "run3/attempts.json")["selected"])

    def test_cpu_replay(self):
        results = rows(SUDOKU / "results.csv")
        cpu = read(SUDOKU / "cpu.json")
        self.assertEqual(len({item["row"] for item in cpu}), 24)
        for item in cpu:
            r = results[item["offset"]]
            self.assertTrue(item["exact"])
            self.assertEqual(int(r["published"]), 1)
            self.assertEqual(int(r["row"]), item["row"])
            self.assertEqual(int(r["published_loops"]), ((item["steps"] + 7) // 8) * 8)
