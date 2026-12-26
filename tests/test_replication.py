"""Replication safeguards and the failure case observed on a Sudoku development grid."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.looped import layers, step
from experiments.qa_train import batches, multiplier, save, sha
from experiments.repeat_arc import contrast, locks
from experiments.repeat_program import SEEDS
from experiments.repeat_sudoku import ROOT as SUDOKU
from experiments.repeat_sudoku import designs, hash_weights, metrics, score_program
from experiments.repeat_train import ARMS, LR, PAIRS, rate, schedule, start_from


class ReplicationTests(unittest.TestCase):
    def test_same_exposure_and_boundaries(self):
        self.assertEqual(SEEDS, PAIRS)
        order = np.random.default_rng(122).permutation(570).tolist()
        match = schedule(order, "matched")
        self.assertEqual(match, batches(order, "matched"))
        self.assertEqual(schedule(order, "scratch"), batches(order, "scratch"))
        self.assertEqual(schedule(order, "program"), [])
        for b in (3, 16):
            hybrid = schedule(order, f"hybrid{b}")
            self.assertEqual(start_from(f"hybrid{b}"), "program")
            self.assertEqual(start_from(f"restart{b}"), "matched")
            self.assertEqual(hybrid, schedule(order, f"restart{b}"))
            self.assertEqual(len(hybrid), 200)
            self.assertEqual(len(hybrid[0]), b)
            self.assertEqual(match + hybrid, schedule(order, f"continuous{b}"))
            self.assertEqual(sum(map(len, match + hybrid)), 600 + 200 * b)
        self.assertEqual(sum(schedule(order, "continuous3"), []), (order * 3)[:1200])
        self.assertEqual(schedule(order, "hybrid16"), batches(order, "scratch"))
        for i in range(1, 201):
            self.assertAlmostEqual(rate(i, 200), LR * multiplier(i))
        self.assertAlmostEqual(rate(400, 400), 0.1 * LR)
        self.assertAlmostEqual(rate(20, 400), LR)
        self.assertTrue(rate(201, 400) > rate(1, 200))

    def test_locked_before_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            src = p / "sources.json"
            train = p / "train.json"
            save(train, {"order": [1, 2]})
            save(src, {str(i): dict(weights=str(i)) for i in PAIRS})
            for i in PAIRS:
                (p / str(i)).mkdir()
                save(
                    p / str(i) / "locked.json",
                    dict(pair=i, train=sha(train), sources=sha(src), weights={name: str(i) for name in ARMS}),
                )
            self.assertEqual(len(locks(p, p)), 5)
            changed = p / str(PAIRS[1]) / "locked.json"
            record = json.loads(changed.read_text())
            record["weights"].pop("restart3")
            save(changed, record)
            with self.assertRaises(ValueError):
                locks(p, p)
            save(train, {"order": [2, 1]})
            with self.assertRaises(ValueError):
                locks(p, p)

    def test_item_and_run_uncertainty_differ(self):
        x = np.eye(5)
        a = contrast(x, np.zeros_like(x))
        self.assertAlmostEqual(a["difference"], 0.2)
        self.assertEqual(a["positive"], 5)
        a = contrast(np.tile([0, 0, 1, 0, 0], (5, 1)), np.zeros_like(x))
        self.assertAlmostEqual(a["runs_interval"][0], a["runs_interval"][1])
        self.assertGreater(a["question_bootstrap"]["interval"][1], a["runs_interval"][1])
        with self.assertRaises(ValueError):
            contrast(x, x[:3])

    def test_no_tied_or_invalid_sudoku_winners(self):
        y = torch.tensor([[(r * 3 + r // 3 + c) % 9 + 1 for r in range(9) for c in range(9)]])
        good = torch.nn.functional.one_hot(y - 1, 9).float()
        self.assertEqual(metrics(y, y, good)[0]["exact"], 1)
        bad = good.clone()
        bad[0, 0, :] = 0
        self.assertEqual(metrics(y, y, bad)[0]["exact"], 0)

    def test_one_overflow_fails_only_that_puzzle(self):
        y = torch.tensor([[(r * 3 + r // 3 + c) % 9 + 1 for r in range(9) for c in range(9)]] * 2)
        z = torch.nn.functional.one_hot(y - 1, 9).float()
        z[1, 3, 2] = torch.nan
        report, ok, fixed, invalid = score_program(
            torch.zeros_like(y), y, z, torch.tensor([8, 40000]), torch.tensor([True, True])
        )
        self.assertEqual(ok.tolist(), [True, False])
        self.assertEqual(fixed.tolist(), [True, False])
        self.assertEqual(invalid.tolist(), [False, True])
        self.assertEqual(
            (report["exact"], report["puzzles"], report["nonfinite"], report["unique_correct"]), (1, 2, 1, 81)
        )

    def test_unintended_retry_on_a_contradiction(self):
        # Reproduce the critical pre-rollback cell on train row 1, loop 15.
        # It has forced digits 2 and 9 at the top depth. It is not the guessed cell.
        expected = json.loads((SUDOKU / "locked.json").read_text())["weights"]
        checked = []
        for name, w in designs(SUDOKU):
            self.assertEqual(hash_weights(w), expected[name])
            if name == "no_undo":
                continue
            _, blocks = layers(w, "cpu")
            x = torch.zeros(1, 1, 128)
            x[0, 0, [1, 8, 20, 114, 122, 123]] = 1
            x[0, 0, [10, 58]] = 5
            x[0, 0, 119] = 34
            z = step(x, blocks[-2:])[0, 0]
            torch.testing.assert_close(z[:11], torch.zeros(11))
            self.assertEqual(
                z[11:20].tolist(), ([0.0] * 9 if name == "published" else [1.0, 1.0] + [0.0] * 7)
            )
            checked.append(name)
        self.assertEqual(checked, ["published", "run1", "run2", "unfinished3"])
