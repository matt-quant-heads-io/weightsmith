"""Validate the archived measurements without model calls or external data files."""

import csv
import unittest
from collections import defaultdict

import numpy as np

from experiments.feedback_data import ROOT as ORIGINAL
from experiments.qa_train import sha
from experiments.repeat_arc import CONTRASTS, check_training, sources
from experiments.repeat_arc import ROOT as ARC
from experiments.repeat_sudoku import DEFAULT, N
from experiments.repeat_sudoku import ROOT as SUDOKU
from experiments.repeat_train import ARMS, PAIRS, read
from experiments.replication_view import data, render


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


class ArcResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores = read(ARC / "scores.json")

    def test_frozen_programs_and_training(self):
        self.assertEqual(sources(ARC), self.scores["sources"])
        self.assertEqual(sha(ARC / "steps.csv"), self.scores["steps"])
        log = defaultdict(list)
        for r in rows(ARC / "steps.csv"):
            log[int(r["seed"]), r["arm"]].append(
                [int(r["step"]), *[float(r[k]) for k in ("lr", "nats", "grad_norm")]]
            )
        for seed in PAIRS:
            record = self.scores["seeds"][str(seed)]
            info = read(ARC / str(seed) / "control/audit.json")
            self.assertEqual(info["distinct"], 200)
            # The controller stores its development score to six decimal places.
            self.assertEqual(round(info["timing"]["final"], 6), record["programmer"]["last_edit"])
            self.assertEqual(
                record["lock"]["weights"]["program"], self.scores["sources"][str(seed)]["weights"]
            )
            training = {k: dict(v, log=log.pop((seed, k), [])) for k, v in record["models"].items()}
            self.assertEqual(set(ARMS), set(training))
            # Counts and optimizer history are independent of the permutation.
            for k in ARMS:
                check_training(k, seed, training, dict(order=list(range(570))), record["lock"])
        self.assertFalse(log)

    def test_question_alignment_and_means(self):
        self.assertEqual(sha(ARC / "credits.csv"), self.scores["credits"])
        records = rows(ARC / "credits.csv")
        prior = rows(ORIGINAL / "credits.csv")
        self.assertEqual(
            [(r["split"], r["index"]) for r in records if r["split"] != "development"],
            [(r["split"], r["index"]) for r in prior],
        )
        for split, n in (("development", 570), ("easy", 2225), ("hard", 1110), ("open", 498)):
            items = [r for r in records if r["split"] == split]
            self.assertEqual(len(items), n)
            points = {}
            summary = self.scores["splits"][split]
            for name in ARMS:
                points[name] = np.array([[float(r[f"{name}-{i}"]) for r in items] for i in PAIRS])
                per_run = points[name].mean(axis=1)
                metrics = [
                    self.scores["seeds"][str(seed)]["models"][name]["metrics"][split] for seed in PAIRS
                ]
                np.testing.assert_allclose(per_run, [m["accuracy"] for m in metrics])
                self.assertEqual(
                    [m["strict_correct"] for m in metrics], (points[name] == 1).sum(axis=1).tolist()
                )
                expected = summary["methods"][name]
                np.testing.assert_allclose(per_run, expected["values"])
                self.assertAlmostEqual(per_run.mean(), expected["mean"])
                self.assertAlmostEqual(per_run.std(ddof=1), expected["sd"])
            for left, right in CONTRASTS:
                gaps = (points[left] - points[right]).mean(axis=1)
                expected = summary["differences"][left + "-" + right]
                np.testing.assert_allclose(gaps, expected["by_pair"])
                self.assertAlmostEqual(gaps.mean(), expected["difference"])
                self.assertEqual(int((gaps > 0).sum()), expected["positive"])

    def test_offline_view_embeds_the_scores(self):
        self.assertEqual(render(data(ARC.parent)), (ARC.parent / "replay.html").read_text())
