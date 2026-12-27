"""Verify public teacher results without the raw datasets, a GPU or provider access."""

import csv
import unittest
from collections import Counter
from statistics import mean

import torch

from experiments.looped import layers, step
from experiments.qa_train import sha
from experiments.repeat_sudoku import ROOT as PREVIOUS
from experiments.repeat_sudoku import hash_weights
from experiments.repeat_train import read
from experiments.teacher_arc import NAMES, profile_stats, sources
from experiments.teacher_sudoku import compile_selections, designs
from experiments.teacher_view import pack, render
from experiments.teachers import MODELS, ROOT

SUDOKU = ROOT / "sudoku"
ARC = ROOT / "arc"


def read_table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class ArcTeachers(unittest.TestCase):
    def test_programs_optimizers_and_prompt_change(self):
        report = read(ARC / "scores.json")
        self.assertEqual(sources(ARC), report["sources"])
        self.assertEqual(len(report["models"]), 30)
        self.assertEqual(sha(ARC / "steps.csv"), report["steps"])
        log = read_table(ARC / "steps.csv")
        updates = Counter(r["model"] for r in log)
        self.assertEqual(len(log), 4250)
        for seed, name in NAMES.items():
            stats = profile_stats(ARC, name)
            self.assertEqual(report["teachers"][name], stats)
            if name == "carbon":
                marker = stats["limit_notice"]
                self.assertEqual((marker["first_step"], marker["first_call"]), (8, 40))
            else:
                self.assertIsNone(stats["limit_notice"])
            program = report["models"][f"program-{name}"]
            self.assertEqual(program["weights"], report["sources"][str(seed)]["weights"])
            self.assertEqual(program["updates"], 0)
            control = report["models"][f"matched-{seed}"]
            self.assertEqual((control["updates"], control["examples"]), (50, 150))
            self.assertEqual(updates[f"matched-{seed}"], 50)
            for batch in (3, 16):
                for label, origin in (
                    (f"hybrid{batch}-{name}", program),
                    (f"restart{batch}-{seed}", control),
                ):
                    model = report["models"][label]
                    self.assertEqual(model["start"], origin["weights"])
                    self.assertEqual((updates[label], model["examples"]), (200, 200 * batch))

    def test_questions_credit_and_control_means(self):
        report = read(ARC / "scores.json")
        self.assertEqual(sha(ARC / "credits.csv"), report["credits"])
        credits = read_table(ARC / "credits.csv")
        prior = read_table(PREVIOUS.parent / "arc/credits.csv")
        self.assertEqual(len(credits), 4403)
        dev = [int(r["index"]) for r in credits if r["split"] in ("seen", "unseen_dev")]
        self.assertEqual(sorted(dev), list(range(570)))
        for split, n in dict(seen=150, unseen_dev=420, easy=2225, hard=1110, open=498).items():
            items = [r for r in credits if r["split"] == split]
            self.assertEqual(len(items), n)
            if split in ("easy", "hard", "open"):
                self.assertEqual(
                    [r["index"] for r in items], [r["index"] for r in prior if r["split"] == split]
                )
            accuracy = {}
            for model, data in report["models"].items():
                points = [float(r[model]) for r in items]
                metrics = data["metrics"][split]
                accuracy[model] = mean(points)
                self.assertAlmostEqual(accuracy[model], metrics["accuracy"])
                self.assertEqual(points.count(1), metrics["strict_correct"])
            for phase, group in report["metrics"][split].items():
                baseline = mean(accuracy[f"{group['control']}-{i}"] for i in NAMES)
                self.assertAlmostEqual(baseline, group["mean"])
                for name, res in group["teachers"].items():
                    v = accuracy[f"{phase}-{name}"]
                    self.assertAlmostEqual(v, res["accuracy"])
                    self.assertAlmostEqual(v - baseline, res["vs_control"]["difference"])

    def test_offline_viewer_matches_measurements(self):
        self.assertEqual(render(pack(ROOT)), (ROOT / "replay.html").read_text())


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
