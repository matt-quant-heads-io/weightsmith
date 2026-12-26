"""Verify the search program and exact fixed-point optimization without the dataset."""

import csv
import json
import unittest

import numpy as np
import torch

from experiments.induction import digest
from experiments.looped import run, run_compact
from experiments.sudoku_demo import EXAMPLE, parse, solve
from experiments.sudoku_search import DEFAULT, score, valid, variants


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.models = variants(json.loads(DEFAULT.read_text()))
        cls.board = parse(EXAMPLE)
        cls.expected = parse(
            "961584732845372196723619548237156984456897321189423675374265819698741253512938467"
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    def test_solution_requires_rollback(self):
        replay = solve(EXAMPLE, record=True)
        self.assertTrue(replay["solved"])
        self.assertEqual(replay["steps"], 87)
        self.assertTrue(any(f["retry"] for f in replay["frames"]))
        self.assertTrue(torch.equal(parse(replay["digits"]), self.expected))
        for m in ["no_branch", "no_undo"]:
            weights, _ = self.models[m]
            self.assertEqual(sum(int((v != weights[k]).sum()) for k, v in self.models["full"][0].items()), 1)
            y, _ = run(weights, self.board, 150)
            self.assertFalse(torch.equal(y.argmax(-1) + 1, self.expected))
        self.assertFalse(solve(EXAMPLE, loops=2)["solved"])

    def test_batch_reduction_keeps_outputs(self):
        x = torch.cat([self.expected, self.board, self.expected])
        weights, _ = self.models["full"]
        direct, n = run(weights, x, 130)
        compact, ends, done = run_compact(weights, x, 130)
        self.assertEqual(n, 87)
        self.assertEqual(ends.tolist(), [8, 88, 8])
        self.assertTrue(done.all())
        self.assertTrue(torch.equal(compact, direct))
        self.assertTrue(torch.equal(compact.argmax(-1) + 1, self.expected.expand(3, -1)))
        _, _, done = run_compact(weights, x, 4)
        self.assertEqual(done.tolist(), [True, False, True])

    def test_validator_and_ties(self):
        self.assertTrue(valid(self.expected).item())
        cyclic = torch.tensor([[(r + c) % 9 + 1 for r in range(9) for c in range(9)]])
        self.assertFalse(valid(cyclic).item())  # Latin square violates box rule
        with self.assertRaises(ValueError):
            parse("11" + "." * 79)
        y = torch.nn.functional.one_hot(self.expected - 1, num_classes=9).float()
        pos = (self.expected[0] == 1).nonzero()[0].item()
        y[0, pos, 1] = 1
        stats, _ = score(self.board, self.expected, y, torch.tensor([1]), torch.tensor([True]))
        self.assertEqual((stats["solved"], stats["exact"], stats["exact_with_ties"]), (1, 0, 1))

    def test_published_sample_and_program(self):
        root = DEFAULT.parent
        scores = json.loads((root / "scores.json").read_text())
        with (root / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2048)
        ids = np.random.default_rng(740912).choice(422786 - 1024, 1024, replace=False) + 1024
        self.assertEqual([int(r["row"]) for r in rows], list(range(1024)) + ids.tolist())
        for name, (weights, budget) in self.models.items():
            import hashlib

            sha = hashlib.sha256(b"".join(weights[k].tobytes() for k in sorted(weights))).hexdigest()
            self.assertEqual(scores[name]["weights_sha256"], sha)
            self.assertEqual(scores[name]["program_sha256"], digest(DEFAULT))
            self.assertEqual(scores[name]["cap"], budget)
            for split in ("fresh", "prefix"):
                block = [row for row in rows if row["sample"] == split]
                self.assertEqual(sum(int(r[name]) for r in block), scores[name][split]["exact"])
                self.assertEqual(sum(int(r["blanks"]) for r in block), scores[name][split]["blanks"])
                self.assertEqual(max(int(r["loops"]) for r in block), scores["full"][split]["max_loops"])
