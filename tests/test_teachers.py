"""Offline tests for maximum reasoning, isolation and the 50-edit comparison."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from jsonschema import Draft7Validator

from experiments.feedback_loop import brief, run
from experiments.feedback_replay import locked
from experiments.repeat_train import LR, rate
from experiments.teacher_arc import compare
from experiments.teacher_program import (
    TeacherSession,
    completion_for,
    limit_notice,
    make_request,
    notice,
    study,
)
from experiments.teacher_train import ROUNDS, learning_rate, schedule
from experiments.teachers import MODELS, Gateway, resolve, select, settings


class ModelTests(unittest.TestCase):
    def test_pinned_efforts_and_catalog_failures(self):
        expected = {"astra": "max", "opus": "max", "carbon": "high", "qwen": "xhigh", "kimi": "max"}
        for k in MODELS:
            profile = select(k, check=False)
            self.assertEqual(settings(profile)["reasoning"]["effort"], expected[k])
            self.assertEqual(profile["effort"], profile["efforts"][0])
        entry = dict(
            id="vendor/model",
            canonical_slug="vendor/model-v1",
            supported_parameters=["reasoning", "max_tokens", "tool_choice", "tools"],
            reasoning={"supported_efforts": ["xhigh", "high"]},
        )
        self.assertEqual(resolve([entry], entry["id"])["effort"], "xhigh")
        entry["reasoning"]["supported_efforts"] = None
        self.assertEqual(resolve([entry], entry["id"])["effort"], "max")
        entry["reasoning"] = {}
        with self.assertRaises(ValueError):
            resolve([entry], entry["id"])
        with self.assertRaises(ValueError):
            resolve([entry], "unrelated/model")

    def test_tools_keep_continuations_private(self):
        profile = select("carbon", check=False)
        seen = []

        def reply(request, timeout):
            seen.append(request["messages"])
            call = dict(
                id="opaque",
                function=dict(name="wsp_lexicon", arguments="{}"),
                extra_content={"signature": "hidden"},
            )
            message = dict(
                role="assistant",
                tool_calls=[call],
                content=None,
                reasoning_details=[{"type": "test", "data": "hidden"}],
            )
            return dict(
                model=profile["model"],
                usage=dict(cost=0.04, completion_tokens_details={"reasoning_tokens": 50}),
                choices=[dict(message=message, finish_reason="tool_calls")],
            )

        gateway = Gateway(profile, reply)
        body = dict(**settings(profile), messages=[dict(role="user", content="a")])
        first = gateway(body)
        self.assertNotIn("hidden", json.dumps(first))
        self.assertEqual(first["usage"]["reasoning_tokens"], 50)
        history = body["messages"] + [
            first["choices"][0]["message"],
            dict(role="tool", tool_call_id="opaque", content="{}"),
        ]
        gateway(dict(body, messages=history))
        self.assertIn("hidden", json.dumps(seen[-1]))
        gateway(body)
        self.assertEqual(seen[-1], body["messages"])
        with self.assertRaises(ValueError):
            gateway(dict(body, reasoning=dict(effort="low")))
        with self.assertRaises(RuntimeError):
            Gateway(profile, lambda *a, **k: dict(model=MODELS["opus"]))(body)

    def test_token_ceiling_on_initial_repair_and_resumed_calls(self):
        profile = select("carbon", check=False)
        seen = []

        def reply(request, timeout):
            self.assertEqual(request["max_tokens"], 32768)
            self.assertEqual(request["reasoning"], {"effort": "high"})
            seen.append(request["messages"][0]["content"])
            return dict(model=profile["model"], choices=[dict(finish_reason="length")])

        body = dict(**settings(profile), messages=[dict(role="system", content="Original")])
        repair = dict(body, messages=body["messages"] + [dict(role="user", content="Call wsp_define.")])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            completion_for(profile, folder, transport=reply)(body)
            self.assertEqual(seen.pop(), "Original")
            (folder / "ledger.jsonl").write_text('{"round":1}\n')
            (folder / "usage.jsonl").write_text('{"step":1}\n{"step":2}\n')
            start = completion_for(profile, folder, True, reply)
            start(body)
            start(repair)
            completion_for(profile, folder, transport=reply)(body)
            self.assertEqual(seen, ["Original\n" + notice(profile)] * 3)
            self.assertIn("32,768 tokens per API call", seen[0])
            self.assertIn("210 characters", seen[0])
            self.assertEqual(body["messages"][0]["content"], "Original")
            config = limit_notice(profile, folder, [{"step": 1}, {"step": 2}, {"step": 2}])
            self.assertEqual((config["first_call"], config["first_step"]), (3, 2))
            with self.assertRaisesRegex(ValueError, "call log"):
                limit_notice(profile, folder, [{"step": 1}, {"step": 2}, {"step": 3}])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                completion_for(select("opus", check=False), folder)

    def test_short_program_and_locked_resume(self):
        q = [dict(question="What emits light?", answers=["Sun", "Rock"], gold=0)] * 3
        profile = select("qwen", check=False)
        build = make_request(profile)
        with tempfile.TemporaryDirectory() as tmp, patch("experiments.feedback_loop.records", return_value=q):
            path = Path(tmp)
            session = TeacherSession()
            self.assertEqual(session.view()["remaining"], 50)
            self.assertNotIn("validation", session.view())
            schema = Draft7Validator(session.specs["wsp_patch"]["parameters"])
            edit = dict(name="light", q="emits", a="sun", layer=4, strength=1.0)
            self.assertFalse(schema.is_valid(dict(note="test", edits=[edit, edit])))
            self.assertFalse(schema.is_valid(dict(note="test", base=0, edits=[edit])))
            for k in MODELS:
                body = make_request(select(k, check=False))(
                    "control", [dict(role="system", content=brief("control"))], session.specs
                )
                self.assertNotIn("temperature", body)
                self.assertIn("50 rounds", body["messages"][0]["content"])
                self.assertNotIn("round 200", body["messages"][0]["content"])
                self.assertNotIn("wsp_trace", json.dumps(body))

            def respond(body):
                self.assertEqual(body["reasoning"]["effort"], "xhigh")
                args = dict(edits=[edit], note="test")
                fn = dict(name="wsp_patch", arguments=json.dumps(args))
                return dict(
                    choices=[dict(message=dict(tool_calls=[dict(id="one", function=fn)]))],
                    model=profile["model"],
                )

            run(
                session, path / "control", 1, respond, make_request=build, study=study(profile), total_steps=1
            )
            self.assertEqual(locked(path, "control", total_steps=1)[0]["steps"], 1)
            with self.assertRaises(ValueError):
                locked(path, "control")
            with self.assertRaisesRegex(ValueError, "configuration"):
                run(
                    TeacherSession(),
                    path / "control",
                    1,
                    respond,
                    make_request=make_request(select("opus", check=False)),
                    total_steps=1,
                )

    def test_matches_every_presentation(self):
        order = np.random.default_rng(1).permutation(570).tolist()
        self.assertEqual(ROUNDS, 50)
        initial = schedule(order, "matched")
        self.assertEqual(sum(initial, []), order[:150])
        self.assertEqual(schedule(order, "program"), [])
        for b in (3, 16):
            tail = schedule(order, f"hybrid{b}")
            self.assertEqual(tail, schedule(order, f"restart{b}"))
            self.assertEqual(len(tail), 200)
            self.assertEqual(sum(map(len, tail + initial)), 150 + 200 * b)
        self.assertEqual(sum(initial + schedule(order, "hybrid3"), []), (order * 2)[:750])
        self.assertAlmostEqual(learning_rate(5, 50), LR)
        self.assertAlmostEqual(learning_rate(50, 50), LR * 0.1)
        for i in range(1, 201):
            self.assertEqual(learning_rate(i, 200), rate(i, 200))

    def test_question_comparisons_use_five_control_seeds(self):
        scores = {}
        for key in ["program", "hybrid3", "hybrid16"]:
            scores.update({f"{key}-{k}": np.array([1, 0]) if k == "astra" else np.zeros(2) for k in MODELS})
        for key in ["matched", "restart3", "restart16"]:
            scores.update({f"{key}-{n}": np.ones(2) * (n == 77) for n in range(77, 82)})
        report = compare({"easy": scores})["easy"]
        self.assertAlmostEqual(report["program"]["mean"], 0.2)
        self.assertAlmostEqual(report["program"]["teachers"]["astra"]["vs_control"]["difference"], 0.3)
        self.assertAlmostEqual(report["hybrid3"]["teachers"]["astra"]["vs_kimi"]["difference"], 0.5)
        self.assertAlmostEqual(report["hybrid16"]["teachers"]["astra"]["vs_before_training"]["difference"], 0)
