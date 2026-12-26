"""Offline checks for compiled paths, error visibility and replay. No external dataset."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch as replace

import numpy as np
import torch

from experiments.arc import Questions, rank, weight_digest
from experiments.feedback_audit import attribution
from experiments.feedback_loop import Session, run
from experiments.feedback_replay import rows, sequence
from experiments.science_circuits import (
    CAPACITY,
    Pool,
    build,
    initialize,
    matrix_window,
    patch,
    transition,
)
from experiments.score_feedback import compare_paths, dense, report

QUESTIONS = [
    dict(question="Which object gives us heat?", answers=["the sun", "an ice cube", "a leaf"], gold=0),
    dict(
        question="What do the leaves use to capture energy?",
        answers=["water", "light", "soil", "heat"],
        gold=1,
    ),
    dict(question="Does ice give heat?", answers=["the sun", "a leaf", "ice", "heat"], gold=2),
]
R1 = dict(name="solar heat", q="object heat", a="sun", layer=2, strength=1.2)
R2 = dict(name="leaves", q="leaf leaves", a="light", layer=5, strength=1.3)


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.t, cls.tok = build()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def setUp(self):
        self.w = initialize(self.t)
        self.q = Questions(self.tok, QUESTIONS)

    def test_masked_pools_match_the_whole_transformer(self):
        # Subsequent layers read the signal from layer 2 or gate it with another question channel.
        rule1 = dict(R1, send=1)
        rules = [
            rule1,
            R2,
            dict(R1, name="gated", layer=4, read=1),
            dict(R2, name="blocked", mod=-1, strength=-0.4),
        ]
        p, _ = patch(self.tok, {}, rules)
        p[CAPACITY] = dict(name="late", q="heat", a="ice", strength=-0.2, layer=11)
        transition(self.w, self.tok, {}, p)
        vals, features, writes = Pool(self.q).forward(self.w, diagnostics=True)
        self.assertEqual(features.shape, (11, 512))
        self.assertTrue(writes[0, 0] > 0 and writes[0, 2] > 0)
        self.assertTrue(vals[0][0] > vals[0][1])
        self.assertGreater(vals[1][1], 0)
        full = rank(self.t, self.q, fast=False)
        self.assertLess(compare_paths(self.q, full, vals)["max_logit_error"], 1e-4)
        self.assertEqual(compare_paths(self.q, full, dense(self.t, self.q))["different_credits"], 0)
        self.assertEqual(self.t.step, 0)
        self.assertEqual(sum(v.numel() for v in self.t.net.parameters()), 50331648)

    def test_moves_clear_old_layers_and_undeclared_sources_rejected(self):
        p, _ = patch(self.tok, {}, [R1, R2])
        transition(self.w, self.tok, {}, p)
        next_p, _ = patch(self.tok, p, [dict(slot=1, layer=7, a="star"), dict(slot=2, remove=True)])
        transition(self.w, self.tok, p, next_p)
        self.assertEqual(self.w["L2.w1"].count_nonzero().item(), 0)
        self.assertEqual(self.w["L5.w2"].count_nonzero().item(), 0)
        self.assertAlmostEqual(matrix_window(self.w, "L7.w2", 0, 511, 1, 1)["values"][0][0], 6.0)
        key = weight_digest(self.t)
        initialize(self.t)
        transition(self.w, self.tok, {}, next_p)
        self.assertEqual(key, weight_digest(self.t))
        for invalid in [
            dict(R1, read=1),
            dict(R1, mod=-9),
            dict(R1, q="#99999"),
            dict(R1, strength=float("nan")),
            dict(R1, layer=12),
            dict(R1, extra=1),
        ]:
            with self.assertRaises(ValueError):
                patch(self.tok, p, [invalid])

    @replace("experiments.feedback_loop.records", return_value=QUESTIONS)
    def test_no_evaluation_leak_in_control_and_rollback(self, read):
        a = Session("feedback")
        b = Session("control")
        for call in read.call_args_list:
            self.assertEqual(call.args[1], "validation")
        self.assertNotIn("wsp_trace", b.specs)
        with self.assertRaises(ValueError):
            b.read("wsp_trace", dict(index=0, choice=1))
        for s in [a, b]:
            s.step(dict(edits=[R1], note="general"))
            s.step(dict(edits=[R2], note="another"))
            key = weight_digest(s.t)
            with self.assertRaises(ValueError):
                s.step(dict(base=0, edits=[R1], note="repeat"))
            self.assertEqual(weight_digest(s.t), key)
            self.assertEqual(len(s.history), 2)
        left, right = a.view(), b.view()
        self.assertIn("validation", left)
        self.assertEqual(left["last_weights"], right["last_weights"])
        for u, v in zip(left["questions"], right["questions"], strict=True):
            self.assertEqual({k: u[k] for k in v}, v)
            self.assertIn("active_slots", u)
        for k in (
            "accuracy",
            "delta_pp",
            "wins",
            "nats",
            "ties",
            "logits",
            "active_slots",
            "regressions",
            "credit",
            "validation",
        ):
            self.assertNotIn('"' + k + '":', json.dumps(right))
        self.assertIn("signals", a.read("wsp_trace", dict(index=0, choice=0)))
        a.step(dict(base=1, edits=[dict(slot=1, layer=3)], note="branch"))
        self.assertEqual(a.history[-1]["parent"], 1)
        self.assertEqual(len(a.programs[-1]), 1)
        self.assertEqual(a.programs[-1], sequence(a.tok, a.history)[-1])

    @replace("experiments.feedback_loop.records", return_value=QUESTIONS)
    def test_recall_after_restart_and_revision(self, read):
        for arm in ("feedback", "control"):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)

                def reply(body, arm=arm):
                    step = json.loads(body["messages"][1]["content"])["round"]
                    if step == 3 and len(body["messages"]) == 2:
                        name, args = "wsp_recall", dict(slots=[1], rounds=[1])
                    else:
                        if step == 3:
                            memory = json.loads(body["messages"][-1]["content"])
                            self.assertEqual(memory["slot_history"]["1"]["rounds"], [1, 2])
                            self.assertEqual(memory["rounds"][0]["note"], "first")
                            self.assertEqual(memory["slots"]["1"]["strength"], 0.6)
                            for record in [memory["rounds"][0], memory["slot_history"]["1"]["latest"]]:
                                for key in ("accuracy", "delta_pp", "regressions", "nats", "wins"):
                                    self.assertEqual(key in record, arm == "feedback")
                        name = "wsp_patch"
                        edit = [R1, dict(slot=1, strength=0.6), R2][step - 1]
                        args = dict(edits=[edit], note=["first", "revise", "last"][step - 1])
                    call = dict(id="a", function=dict(name=name, arguments=json.dumps(args)))
                    return dict(choices=[dict(message=dict(tool_calls=[call]))])

                run(Session(arm), folder, 2, reply)
                fresh = Session(arm)
                run(fresh, folder, 3, reply)
                self.assertEqual(
                    rows(folder / "recalls.jsonl"), [dict(step=3, attempt=0, slots=[1], rounds=[1])]
                )
                with self.assertRaisesRegex(ValueError, "completed rounds"):
                    fresh.read("wsp_recall", dict(rounds=[4]))

    @replace("experiments.feedback_loop.records", return_value=QUESTIONS)
    def test_repair_and_resume(self, read):
        def reply(body):
            data = json.loads(body["messages"][1]["content"])
            step = data["round"]
            edit = dict(R1 if step == 1 else R2, remove=False)
            if body["tools"][0]["function"]["name"] == "wsp_define":
                args = dict(note="complete", **R2)
                call = dict(id="repair", function=dict(name="wsp_define", arguments=json.dumps(args)))
                return dict(choices=[dict(message=dict(tool_calls=[call]))])
            if step == 2 or len(body["messages"]) == 2:
                edit.pop("name")
            args = dict(note="simple", edits=[edit])
            call = dict(id="first", function=dict(name="wsp_patch", arguments=json.dumps(args)))
            return dict(choices=[dict(message=dict(tool_calls=[call]))])

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run(Session("feedback"), folder, 1, reply)
            run(Session("feedback"), folder, 2, reply)
            self.assertEqual(len(rows(folder / "ledger.jsonl")), 2)
            self.assertEqual(len(rows(folder / "usage.jsonl")), 6)
            with self.assertRaises(ValueError):
                run(Session("control"), folder, 2, reply)

    def test_paired_differences_and_rounding(self):
        perfect = [[float(i == r["gold"]) for i in range(len(r["answers"]))] for r in QUESTIONS]
        all_tie = [[0.000001 * i for i in range(len(r["answers"]))] for r in QUESTIONS]
        stats, pts = report(self.q, dict(feedback=perfect, control=all_tie))
        self.assertEqual(stats["metrics"]["control"]["ties"], 3)
        np.testing.assert_allclose(pts["control"], [1 / 3, 1 / 4, 1 / 4])
        self.assertEqual(stats["paired"]["feedback-control"]["wins"], 3)

    def test_which_questions_improved(self):
        v = np.array([[0.25] * 6, [0.25, 0.25, 0.25, 1.0, 0.5, 0.25], [0.75, 0.25, 0.25, 0.5, 0.5, 0.25]])
        answer = attribution([3, 5, 1, 4, 2, 0], v, [1, 2])
        self.assertAlmostEqual(answer["first_scheduled_before"], 1.75 / 6)
        self.assertAlmostEqual(answer["first_scheduled_after"], 3 / 6)
        self.assertAlmostEqual(answer["on_screen_gain_pp"], 125 / 6)
        self.assertAlmostEqual(answer["other_gain_pp"], -25 / 6)
        self.assertAlmostEqual(answer["total_gain_pp"], 100 / 6)
