"""Check the published comparison offline, without test data, model downloads or inference."""

import csv
import json
import unittest

import numpy as np

from experiments.feedback_data import ROOT, STEPS
from experiments.feedback_loop import MODES, public
from experiments.feedback_replay import locked, rows
from experiments.qa_train import ARMS, sha
from experiments.score_arc import bootstrap
from experiments.score_feedback import verify


def read_table(path, digest):
    if sha(path) != digest:
        raise ValueError("credit table changed")
    with path.open() as f:
        return list(csv.DictReader(f))


class PublishedFeedbackTests(unittest.TestCase):
    def test_memory_matches_all_accepted_updates(self):
        for arm in MODES:
            _, history, header = locked(ROOT, arm)
            audit = json.loads((ROOT / arm / "audit.json").read_text())
            self.assertEqual(audit["distinct"], STEPS)
            usage = rows(ROOT / arm / "usage.jsonl")
            self.assertEqual(audit["calls"]["wsp_recall"], sum(x["tool"] == "wsp_recall" for x in usage))
            self.assertAlmostEqual(audit["usage"]["cost"], sum(x["cost"] or 0 for x in usage))
            timing = audit["timing"]
            self.assertAlmostEqual(timing["initial"], header["initial"]["accuracy"], places=6)
            self.assertAlmostEqual(timing["final"], history[-1]["accuracy"], places=6)
            self.assertAlmostEqual(
                timing["total_gain_pp"], timing["on_screen_gain_pp"] + timing["other_gain_pp"]
            )
            for i, (edit, result) in enumerate(zip(history, timing["steps"], strict=True), start=1):
                self.assertEqual(result["round"], i)
                self.assertEqual(edit["round"], i)
                self.assertLess(edit["parent"], i)
                view = public(edit, arm == "feedback")
                self.assertEqual(view["edits"], edit["edits"])
                for k in ("delta_pp", "nats", "accuracy", "wins", "regressions", "ties"):
                    self.assertEqual(k in view, arm == "feedback")
                before = header["initial"] if i == 1 else history[i - 2]
                self.assertAlmostEqual(
                    (result["shown_credit"] + result["other_credit"]) / 570,
                    edit["accuracy"] - before["accuracy"],
                    delta=1.01e-6,
                )

    def test_held_out_results_from_per_question_credits(self):
        locks, expected = verify(ROOT)
        scores = json.loads((ROOT / "results.json").read_text())
        trained = json.loads((ROOT / "training.json").read_text())
        self.assertEqual(scores["locks"], locks)
        self.assertEqual(trained["tested"]["locks"], locks)
        self.assertEqual(trained["locked"]["models"], trained["tested"]["models"])
        by_item = read_table(ROOT / "credits.csv", scores["credit_sha256"])
        by_seed = read_table(ROOT / "training-credits.csv", trained["credits"])
        keys = [(r["split"], r["index"]) for r in by_item]
        self.assertEqual(keys, [(r["split"], r["index"]) for r in by_seed])
        self.assertEqual(len(set(keys)), sum(s["n"] for s in expected["splits"].values()))
        self.assertEqual(len(keys), len(set(keys)))
        for split, spec in expected["splits"].items():
            report = scores["splits"][split]

            def points(table, key, split=split, size=spec["n"]):
                p = np.array([float(v[key]) for v in table if v["split"] == split])
                self.assertEqual(p.size, size)
                self.assertTrue(((0 <= p) & (p <= 1)).all())
                return p

            programs = {k: points(by_item, k) for k in report["metrics"]}
            for name, p in programs.items():
                self.assertAlmostEqual(p.mean(), report["metrics"][name]["accuracy"])
            self.assertEqual(
                bootstrap(programs["feedback"] - programs["control"]), report["paired"]["feedback-control"]
            )
            for arm, (batch, _, seeds) in ARMS.items():
                group = trained["groups"][split][arm]
                samples = []
                for seed in seeds:
                    name = f"{arm}-{seed}"
                    rec = trained["runs"][name]
                    self.assertEqual(rec["weights"], trained["locked"]["models"][name])
                    self.assertEqual(rec["examples"], batch * STEPS)
                    self.assertEqual(len(rec["log"]), STEPS)
                    sample = points(by_seed, name)
                    self.assertAlmostEqual(sample.mean(), rec["tests"][split]["accuracy"])
                    samples.append(sample)
                np.testing.assert_allclose(group["per_seed"], np.mean(samples, axis=1))
                mean = np.mean(samples, axis=0)
                self.assertAlmostEqual(mean.mean(), group["accuracy"])
                self.assertEqual(bootstrap(programs["feedback"] - mean), group["paired"]["feedback"])
