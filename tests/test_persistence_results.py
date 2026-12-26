"""Check the published protection study without a provider call or model download."""

import csv
import json
import unittest
from statistics import mean

from experiments.induction import digest
from experiments.persistence import ARMS, DEFAULT, configuration
from experiments.score_induction import aggregate, summarize
from experiments.score_persistence import behavior, check_evidence, contrasts


class PublishedPersistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = DEFAULT.parent

        def read(name):
            return json.loads((cls.root / name).read_text())

        cls.scores = read("scores.json")
        cls.logs = read("evidence.json")
        cls.audit = read("audit.json")
        cls.readout = read("readout.json")
        cls.matcher = read("matcher.json")

    def test_rebuild_results_and_controls(self):
        programs = json.loads(DEFAULT.read_text())
        self.assertEqual(self.scores["decision_sha256"], digest(DEFAULT))
        self.assertEqual(self.scores["test"]["source_manifest"], digest(self.root / "manifest.json"))
        self.assertEqual(set(self.logs), {"0", "1", "2"})
        for seed, runs in self.logs.items():
            check_evidence(runs)
            tested = {a: runs[a]["test"]["nats"] for a in ARMS}
            for a, row in runs.items():
                self.assertEqual(row["regions"], configuration(a, programs)[1])
                self.assertEqual(row["test"]["dataset"], self.scores["test"]["sha256"])
                self.assertEqual(len(row["train_means"]), 40)
            self.assertEqual(
                dict(summarize(runs, tested), effects=contrasts(tested)), self.scores["seeds"][seed]
            )
        self.assertEqual(aggregate(self.scores["seeds"].values(), arms=ARMS), self.scores["aggregate"])
        for key, record in self.scores["paired_test"].items():
            deltas = [s["effects"][key] for s in self.scores["seeds"].values()]
            self.assertAlmostEqual(mean(deltas), record["delta_nats"], places=10)
            self.assertEqual((min(deltas), max(deltas)), (record["seed_low"], record["seed_high"]))
        with (self.root / "behavior.csv").open() as f:
            for row, expected in zip(csv.DictReader(f), behavior(self.logs), strict=True):
                self.assertEqual(row, {k: str(v) for k, v in expected.items()})

    def test_link_diagnostics_to_evaluated_checkpoints(self):
        def keys(rows):
            return {(r["seed"], r["arm"]) for r in rows}

        self.assertEqual(keys(self.audit), {(s, a) for s in range(3) for a in ARMS})
        self.assertEqual(keys(self.readout), {(s, a) for s in range(3) for a in "PH"})
        for row in self.audit + self.readout:
            run = self.logs[str(row["seed"])][row["arm"]]
            self.assertEqual(row["checkpoint"], run["test"]["checkpoint"])
            if "layers" in row:
                for mode, key in (("intact", "layers"), ("disabled", "disabled")):
                    self.assertEqual(len(row[key]), 12)
                    probe = run["probes"][-1][mode][row["probe"]]
                    last = row[key][-1]["all"]
                    self.assertAlmostEqual(last["log_odds"], probe["mean_log_odds"], delta=0.001)
                    for layer in row[key]:
                        self.assertAlmostEqual(
                            layer["all"]["log_odds"],
                            layer["designated"]["log_odds"] + layer["other"]["log_odds"],
                            places=5,
                        )
            else:
                self.assertEqual(row["decision"], self.scores["decision_sha256"])
                self.assertEqual(row["protected"], run["protected"])
                self.assertLessEqual(row["max_abs"], 2e-6)

    def test_matcher_trace_uses_same_model_and_prompts(self):
        self.assertEqual({row["seed"] for row in self.matcher}, {0, 1, 2})
        for row in self.matcher:
            r = self.logs[str(row["seed"])]["H"]
            self.assertEqual(row["checkpoint"], r["test"]["checkpoint"])
            trace = next(t for t in self.readout if t["checkpoint"] == row["checkpoint"])
            self.assertAlmostEqual(
                row["trained"]["designated_margin"], trace["layers"][1]["designated"]["log_odds"], places=6
            )
            # Later blocks and the rest of the readout start silent.
            self.assertAlmostEqual(
                row["initial"]["designated_margin"],
                r["probes"][0]["intact"]["ambiguous"]["mean_log_odds"],
                places=4,
            )
            for when in ("initial", "trained"):
                self.assertEqual(row[when]["prompts"], 256)
                self.assertTrue(0 <= row[when]["mean_target_attention"] <= 1)
                self.assertTrue(0 <= row[when]["correct_location"] <= 1)
