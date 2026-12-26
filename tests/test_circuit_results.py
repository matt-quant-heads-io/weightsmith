"""Check the public results offline, without downloading a corpus or a checkpoint."""

import csv
import json
import unittest

from experiments.circuit_demo import ARTIFACTS
from experiments.induction import digest
from experiments.score_induction import ARMS, aggregate, summarize


class PublishedResults(unittest.TestCase):
    def test_sudoku_recipe_and_ties(self):
        root = ARTIFACTS / "sudoku"
        score = json.loads((root / "test.json").read_text())
        self.assertEqual(score["decision_sha256"], digest(root / "decision.json"))
        self.assertEqual(
            score["blanks"], score["unique_correct"] + score["unique_wrong"] + score["undecided_blanks"]
        )
        self.assertEqual(score["correct_blanks"], score["unique_correct"] + score["uncertain_correct"])

    def test_recompute_paired_results_and_check_controls(self):
        root = ARTIFACTS / "lm50"
        scores = json.loads((root / "scores.json").read_text())
        evidence = json.loads((root / "evidence.json").read_text())
        self.assertEqual(scores["decision_sha256"], digest(root / "decision.json"))
        self.assertEqual(scores["test"]["source_manifest"], digest(root / "manifest.json"))
        self.assertEqual(set(evidence), {"0", "1", "2"})
        for seed, runs in evidence.items():
            tested = {a: runs[a]["test"]["nats"] for a in ARMS}
            self.assertEqual(summarize(runs, tested), scores["seeds"][seed])
            for arm in ARMS:
                self.assertEqual(runs[arm]["test"]["dataset"], scores["test"]["sha256"])
            for edit, control in zip(runs["C"]["changes"], runs["D"]["changes"], strict=True):
                self.assertEqual(edit["name"], control["name"])
                self.assertEqual(edit["changed"], control["changed"])
                self.assertAlmostEqual(edit["delta_norm"] / control["delta_norm"], 1.0, places=5)
        self.assertEqual(aggregate(scores["seeds"].values()), scores["aggregate"])
        with (root / "learning.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3 * 4 * 41)
        for r in rows:
            item = evidence[r["seed"]][r["arm"]]["validation"][int(r["update"]) // 100]
            self.assertEqual(float(r["validation_nats"]), item["nats"])
