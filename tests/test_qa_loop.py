"""Exercise the ARC feedback boundary, replay and reported paired differences offline."""

import csv
import json
import unittest

import numpy as np
import torch

from experiments.arc import NO, YES, Questions, item, rank, summary
from experiments.induction import digest
from experiments.qa_demo import OPTIONS, QUESTION, evaluate
from experiments.qa_loop import QALab
from experiments.score_arc import (
    DEFAULT,
    baselines,
    bootstrap,
    checkpoint,
    outcomes,
    rotated,
)
from experiments.tools_lm50 import load_tokenizer
from wsp.model import LM_50M, Config
from wsp.trainer import Schedule, Trainer


def load(name):
    return json.loads((DEFAULT.parent / name).read_text())


class QuestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tok = load_tokenizer(DEFAULT.parent, load("manifest.json"))
        cls.rows = [
            dict(question=QUESTION, answers=OPTIONS, gold=0),
            dict(question="Which of these can grow?", answers=["a stone", "a tree", "sand"], gold=1),
        ]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_ties_and_controls(self):
        self.assertEqual(item([1, 3, 3], 2)["credit"], 0.5)
        self.assertFalse(item([1, 3, 3], 1)["strict"])
        self.assertEqual(item([1, 3, 3], 0)["credit"], 0)
        q = Questions(self.tok, self.rows)
        rotated_rows = rotated(self.rows)
        self.assertEqual(rotated_rows[0]["answers"], OPTIONS)
        self.assertEqual(rotated_rows[1]["question"], QUESTION)
        base = baselines(q)
        self.assertEqual(summary(q, base["uniform"])["accuracy"], (0.25 + 1 / 3) / 2)
        rows = list(outcomes("sample", q, dict(base, selected=base["uniform"]), {QUESTION.lower()}))
        self.assertEqual([r["repeated_stem"] for r in rows], [1, 0])
        self.assertNotIn("gold", rows[0])

    def test_feedback_and_program_boundaries(self):
        cfg = Config(**dict(LM_50M, d_model=16, d_head=8, n_head=2, d_mlp=64, n_layer=2, ctx=64))
        trainer = Trainer(cfg, Schedule(seed=2), "cpu", data_id="qa-test")
        lab = QALab(trainer, self.tok, self.rows[:1], Questions(self.tok, self.rows[1:]))
        self.assertFalse({"wsp_eval", "wsp_peek", "wsp_gradients", "wsp_rollout"} & lab.tools.keys())
        with self.assertRaises(ValueError):
            lab.call("wsp_history_unavailable", {})
        patch = dict(name="head", rows=[0, 1], cols=[YES, YES + 1], values=1.0)
        with self.assertRaises(ValueError):
            lab.call("wsp_write", patch)
        result = lab.call("wsp_qa_eval", {})
        self.assertEqual(result["validation"]["accuracy"], 1 / 3)
        self.assertNotIn("question", result["validation"])
        self.assertEqual(lab.call("wsp_qa_example", dict(index=0))["question"], QUESTION)
        lab.call("wsp_inspect", dict(name="head"))
        one = lab.call("wsp_write", patch)
        flow = lab.call("wsp_qa_flow", dict(index=0, choice=0, layer=1))
        self.assertEqual(flow["trial"], one["trial"])
        self.assertEqual(flow["before"], flow["after"])
        with self.assertRaises(ValueError):
            lab.finish(1, "too soon")
        for i in range(2, 6):
            change = lab.call("wsp_write", dict(patch, values=float(i), parent=i - 1))
            self.assertEqual(change["parent"], i - 1)
        with self.assertRaises(ValueError):
            lab.finish(5, "inspect the edited matrix first")
        view = lab.call("wsp_inspect", dict(name="head", col=YES, rows=1, cols=1))
        self.assertEqual(view["window"], [[5.0]])
        self.assertEqual(len(lab.finish(5, "selected")["recipe"]), 5)
        duplicate = lab.call("wsp_write", dict(patch, values=5.0, parent=5))
        self.assertEqual(duplicate["duplicate_of"], 5)
        self.assertEqual(len(lab.unique), 5)
        self.assertEqual(trainer.net.head.weight.count_nonzero().item(), 0)
        self.assertEqual(trainer.step, 0)

    @torch.no_grad()
    def test_replay_matches_standard_forward(self):
        decision = load("decision.json")
        self.assertEqual([r["parent"] for r in decision["trials"]], [None, *range(1, 8)])
        self.assertEqual(decision["first"], decision["recipe"][:1])
        t, _ = checkpoint(DEFAULT.parent, decision, "selected", "cpu")
        self.assertEqual(sum(p.numel() for p in t.net.parameters()), 50331648)
        self.assertEqual(t.step, 0)
        q = Questions(self.tok, self.rows)
        scores = rank(t, q)
        np.testing.assert_allclose(np.concatenate(scores), np.concatenate(rank(t, q, fast=False)), atol=1e-6)
        raw = []
        for ids in q.sequences:
            logits = t.net(torch.tensor([ids]))[0, -1]
            raw.append(float(logits[YES] - logits[NO]))
        np.testing.assert_allclose(np.concatenate(scores), raw, atol=2e-6)
        demo = evaluate(t, self.tok, QUESTION, OPTIONS, 0)
        self.assertEqual(demo["winners"], [OPTIONS[0]])
        self.assertEqual(demo["first_winner_trace"]["wiring"]["connected"]["count"], 113)
        reversed_options = evaluate(t, self.tok, QUESTION, list(reversed(OPTIONS)))
        np.testing.assert_allclose(demo["scores"], reversed_options["scores"][::-1], atol=2e-6)

    def test_frozen_results_and_question_intervals(self):
        scores = load("scores.json")
        self.assertEqual(scores["decision_sha256"], digest(DEFAULT))
        with (DEFAULT.parent / "outcomes.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3548)
        for split, report in scores["splits"].items():
            subset = [r for r in rows if r["split"] == split]
            self.assertEqual(len(subset), report["questions"])
            self.assertEqual([int(r["index"]) for r in subset], list(range(len(subset))))
            chosen = report["metrics"]["selected"]
            self.assertEqual(sum(int(r["selected_tied"]) for r in subset), chosen["ties"])
            self.assertEqual(sum(int(r["selected_strict"]) for r in subset), chosen["strict_correct"])

            def values(name, subset=subset):
                return np.array([float(r[name]) for r in subset])

            for name, stats in report["metrics"].items():
                self.assertAlmostEqual(values(name).mean(), stats["accuracy"])
                if name != "selected":
                    calc = bootstrap(values("selected") - values(name))
                    ref = report["paired"]["selected-" + name]
                    self.assertAlmostEqual(calc["difference"], ref["difference"])
                    np.testing.assert_allclose(calc["interval"], ref["interval"])
