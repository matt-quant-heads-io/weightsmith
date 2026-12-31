"""Offline tests for the actual tool loop, access boundary and worker handoff."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
try:
    import jsonschema
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
except ImportError as exc:
    raise unittest.SkipTest("install experiments/requirements.txt to test LM50 tools") from exc

from experiments import agent, controller, demo_lm50, run_lm50
from experiments.tool_specs import PROTOCOL, specs, validate
from experiments.tools_lm50 import LiveTools, load_tokenizer
from wsp import gradients
from wsp.model import Config, LM_50M, wsp_views
from wsp.trainer import Trainer, Schedule


def reply(*calls):
    tools = [dict(id=f"call_{i}", type="function", function=dict(name=name, arguments=json.dumps(params)))
             for i, (name, params) in enumerate(calls)]
    return dict(model=agent.MODEL, choices=[dict(finish_reason="tool_calls",
                message=dict(tool_calls=tools, reasoning="private reason", content=None))],
                usage=dict(cost=0.01, total_tokens=100))


class LM50ToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = Config(**dict(LM_50M, d_model=16, n_layer=2, n_head=2, d_head=8, ctx=16,
                                 d_mlp=64, vocab_size=258))
        alphabet = ["<|bos|>", "<|eos|>"] + sorted(pre_tokenizers.ByteLevel.alphabet())
        self.tok = Tokenizer(models.BPE(vocab={v: i for i, v in enumerate(alphabet)}, merges=[]))
        self.tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tok.decoder = decoders.ByteLevel()
        self.train = np.asarray(self.tok.encode("Ice melts at 0 C" * 16).ids, dtype="<u2")
        self.feedback = np.asarray(self.tok.encode("Water and steam." * 8).ids, dtype="<u2")
        self.trainer = Trainer(self.cfg, Schedule(batch=2, microbatch=1), "cpu", data_id="sample")
        self.net = self.trainer.net
        self.views = wsp_views(self.net, self.cfg)
        self.action = dict(matrix="head", op="add_embedding", value=0.01)
        self.obs = dict(matrices={"L1.wq": [0.77, 1., 2.]}, first_update=1, recent_nats=[3.], mean_nats=3.)
        self.log = dict(train=[dict(step=1, nats=4., validation="do not leak")], interventions=[],
                        validation=[dict(step=1, nats=2.0)], test="private")

    def lab(self, mode="seed", **kwargs):
        return LiveTools(self.trainer, self.tok, self.train, self.feedback, mode=mode, **kwargs)

    def snapshot(self):
        path = self.root / "snap"
        self.trainer.update(self.train, lambda step, views: gradients.capture(path, step, views))
        return gradients.Gradients(path, 0, self.cfg)

    def test_tokenizer_and_access_boundary(self):
        path = self.root / "tokenizer.json"
        self.tok.save(str(path))
        manifest = dict(tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), vocab_size=258, bos=0, eos=1)
        self.assertEqual(load_tokenizer(self.root, manifest).get_vocab_size(), 258)
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash"):
            load_tokenizer(self.root, manifest)
        lab = self.lab(train_curve=self.log["train"])
        self.assertEqual(lab.call("wsp_peek", dict(split="train", count=3))["text"], "Ice")
        self.assertEqual(lab.call("wsp_peek", dict(split="feedback", count=5))["text"], "Water")
        self.assertIn("error", lab.call("wsp_peek", dict(split="train", offset=32)))
        ids = lab.call("wsp_tokens", dict(text="Ice"))["ids"]
        self.assertEqual(lab.call("wsp_tokens", dict(ids=[0]+ids))["text"], "<|bos|>Ice")
        self.assertNotIn("validation", str(lab.call("wsp_curves", {})))
        for forbidden in ["test", "validation", "../validation.bin"]:
            for method in ["wsp_peek", "wsp_eval"]:
                self.assertIn("error", lab.call(method, dict(split=forbidden)))
        for name, params in [("wsp_gradients", dict(name="head")), ("__getattribute__", {}),
                             ("wsp_info", dict(path="test")), ("wsp_tokens", dict(ids=[258])),
                             ("wsp_inspect", dict(name="L0.wv", rows=17)),
                             ("wsp_apply", dict(actions=[dict(self.action, op="subtract_gradient")]))]:
            self.assertIn("error", lab.call(name, params))

    def test_actual_probe_trace_attention_and_loss(self):
        self.trainer.update(self.train)
        lab = self.lab(mode="norms")
        ref = self.trainer.evaluate(self.feedback[:64])
        score = lab.call("wsp_eval", {})
        self.assertAlmostEqual(score["nats"], ref, places=5)
        self.assertEqual(sum(x["count"] for x in score["by_class"].values()), 64)
        text = "Water"
        probe = lab.call("wsp_probe", dict(text=text))
        lens = lab.call("wsp_lens", dict(text=text))
        self.assertEqual(probe["next"][0][0], lens["layers"][-1]["top"][0][0])
        self.assertAlmostEqual(probe["next"][0][2], lens["layers"][-1]["top"][0][2], places=6)
        self.assertEqual(lens["sources"][0], "<|bos|>")
        self.assertEqual(len(lens["layers"]), 2)
        attn = lab.call("wsp_plot", dict(kind="attn", layer=1, head=0, text=text))["attention"]
        np.testing.assert_allclose(np.sum(attn, axis=1), 1, atol=1e-6)
        self.assertEqual(np.triu(attn, k=1).sum(), 0.)
        self.assertEqual(lab.call("wsp_plot", dict(kind="loss", text=text))["nats"], probe["nats_per_token"])
        self.assertEqual(len(lab.call("wsp_plot", dict(kind="weights", name="head"))["rms_grid"]), 12)
        self.assertEqual(len(lab.call("wsp_info", dict(layer=1))["matrices"]), 6)
        self.assertEqual(len(lab.call("wsp_inspect", dict(name="L1.wo"))["head_norms"]), 2)

    def test_reversible_non_cumulative_trials_and_failed_edit(self):
        lab = self.lab()
        before = deepcopy(self.net.state_dict())
        trial = lab.call("wsp_apply", dict(actions=[self.action]))
        self.assertAlmostEqual(trial["before"], math.log(258), places=5)
        self.assertEqual(trial["weights"], "trial")
        self.assertTrue(self.net.training)
        self.assertGreater(lab.call("wsp_inspect", dict(name="head"))["norm"], 0.)
        again = lab.call("wsp_apply", dict(actions=[self.action]))
        self.assertEqual(again["after"], trial["after"])
        bad = lab.call("wsp_apply", dict(actions=[dict(self.action, cols=[0, 259])]))
        self.assertIn("error", bad)
        self.assertEqual(lab.actions, [self.action])
        self.assertIn("budget", lab.call("wsp_apply", dict(actions=[self.action]))["error"])
        lab.call("wsp_revert", {})
        self.assertEqual(lab.call("wsp_inspect", dict(name="head"))["norm"], 0.)
        self.assertEqual(lab.actions, [])
        for key, weight in self.net.state_dict().items():
            self.assertTrue(torch.equal(weight, before[key]))
        self.assertFalse(self.trainer.adam.state)
        self.assertFalse(self.trainer.muon.state)

    def test_gradient_windows_only_when_enabled(self):
        snapshot = self.snapshot()
        for mode in ("norms", "none"):
            lab = self.lab(mode)
            self.assertIn("error", lab.call("wsp_gradients", dict(name="head")))
            self.assertNotIn("subtract_sign", str(lab.tools))
            with self.assertRaises(ValueError):
                self.lab(mode, snapshot=snapshot)
        lab = self.lab("full", snapshot=snapshot)
        g = lab.call("wsp_gradients", dict(name="head", row=2, col=7, rows=2, cols=3))
        self.assertEqual(g["window"], snapshot["head"][2:4, 7:10].tolist())
        self.assertEqual(g["pre_update"], 1)
        self.assertEqual(snapshot.read, {"head"})
        self.trainer.step += 1
        with self.assertRaisesRegex(ValueError, "stale"):
            self.lab("full", snapshot=snapshot)

    def test_no_gradient_report_and_rejected_unmeasured_commit(self):
        self.trainer.step = 1
        run_lm50.write(self.root / "response-1.json", dict(actions=[self.action]))
        with self.assertRaisesRegex(ValueError, "staged"):
            run_lm50.intervention(self.root, self.trainer, self.feedback, self.obs, None, "none",
                                  interactive=(self.tok, self.train, self.log))
        obs = controller.read(self.root / "request-1.json")
        self.assertEqual(obs["matrices"]["L1.wq"], [1., 2.])
        self.assertNotIn("gradient_windows", obs)
        self.assertNotIn("wsp_gradients", str(agent.request_body(obs)))
        self.assertEqual(self.views["head"].norm().item(), 0.)

    def test_controller_and_worker_commit_only_measured_program(self):
        snapshot = self.snapshot()
        previous = self.views["head"].clone()
        step = self.trainer.step
        arm = self.root / "D"
        arm.mkdir()
        run_lm50.write(self.root / "seed.json", dict(actions=[], rationale="uniform"))
        edit = dict(matrix="head", op="subtract_gradient", value=0.1, cols=[1, 20])
        responses = iter([
            reply(("wsp_peek", dict(split="train")), ("wsp_info", dict(layer=1)), ("wsp_history", {})),
            reply(("wsp_curves", {}), ("wsp_gradients", dict(name="L1.wk"))),
            reply(("wsp_apply", dict(actions=[edit]))),
            reply(("wsp_finish", dict(commit=True, rationale="measured"))),
        ])

        def fake_completion(body, **kwargs):
            self.assertEqual(body["tool_choice"], "required")
            self.assertNotIn("do not leak", str(body))
            self.assertNotIn("private reason", str(body))
            return next(responses)

        original = agent.decide
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(run_lm50.intervention, arm, self.trainer, self.feedback,
                                 self.obs, snapshot, "full", interactive=(self.tok, self.train, self.log))
            try:
                for _ in range(100):
                    if (arm / "request-1.json").exists():
                        break
                    if future.done():
                        future.result()
                    time.sleep(0.02)
                req = controller.read(arm / "request-1.json")
                self.assertEqual(req["protocol"], PROTOCOL)
                self.assertNotIn("gradient_windows", req)
                with patch.object(agent, "decide", side_effect=lambda *a, **kw: original(
                        *a, **kw, completion=fake_completion)):
                    decision = controller.answer(self.root, "D", step, req)
                self.assertFalse(decision["failed"])
                self.assertEqual(decision["actions"], [edit])
                self.assertAlmostEqual(decision["usage"]["cost"], 0.04)
                self.assertEqual(decision["calls"], 7)
                self.assertEqual(controller.answer(self.root, "D", step, req), decision)
                run_lm50.write(arm / "response-1.json", decision)
            finally:
                if not (arm / "response-1.json").exists():
                    run_lm50.write(arm / "response-1.json", dict(actions=[]))
            result = future.result(timeout=5)
        self.assertEqual(result["tool_gradient_reads"], ["L1.wk", "head"])
        self.assertEqual(result["gradient_reads"], ["head"])
        previous[:, 1:20].add_(torch.from_numpy(snapshot["head"][:, 1:20].copy()), alpha=-0.1)
        self.assertTrue(torch.equal(self.views["head"], previous))
        self.assertEqual(self.trainer.step, 1)
        self.assertNotIn("private reason", (arm / "trace-1.json").read_text())

    def test_rejected_finish_and_failed_generation_are_distinct_from_pass(self):
        lab = self.lab("norms")
        finish = reply(("wsp_finish", dict(commit=False, rationale="No measured advantage.")))
        sequence = iter([finish, reply(("wsp_info", {}), ("wsp_peek", dict(split="feedback"))), finish,
                         reply(("wsp_apply", dict(actions=[self.action]))), finish])
        path = self.root / "trace.json"
        passed = agent.decide(dict(mode="norms"), [], lab.call, trace_path=path,
                              completion=lambda *a, **kw: next(sequence))
        self.assertFalse(passed["failed"])
        self.assertEqual(passed["turns"], 5)
        self.assertIn("measure a candidate", path.read_text())
        self.assertIn("inspect data", path.read_text())
        failure = agent.decide(dict(mode="norms"), [], lab.call, trace_path=path,
                               completion=lambda *a, **kw: {"choices": []})
        self.assertTrue(failure["failed"])
        self.assertEqual(failure["actions"], [])

    def test_prompt_examples_use_the_actual_schema_in_each_mode(self):
        for mode in ("seed", "none", "norms", "full"):
            body = agent.request_body(None if mode == "seed" else dict(mode=mode))
            prompt = "\n".join(m["content"] for m in body["messages"])
            calls = re.findall(r"\b(wsp_\w+)\((\{.*?\})\)", prompt)
            self.assertGreaterEqual(len(calls), 6)
            for name, raw in calls:
                validate(specs(mode), name, json.loads(raw))
            self.assertEqual("wsp_gradients" in prompt, mode == "full")
            self.assertEqual("subtract_unit_gradient" in prompt, mode == "full")
            self.assertIn("wsp_finish", prompt)
            self.assertIn("commit", prompt)

    def test_full_mode_requires_inspection_and_successful_trial_before_pass(self):
        lab = self.lab("full", snapshot=self.snapshot())
        trial = reply(("wsp_apply", dict(actions=[self.action])))
        finish = reply(("wsp_finish", dict(commit=False, rationale="The trial did not help.")))
        sequence = iter([trial, reply(("wsp_peek", dict(split="train")), ("wsp_inspect", dict(name="head"))),
                         trial, reply(("wsp_gradients", dict(name="head"))),
                         reply(("wsp_apply", dict(actions=[dict(self.action, cols=[0, 259])]))),
                         finish, trial, reply(("wsp_revert", {})), finish])
        path = self.root / "trace.json"
        decision = agent.decide(dict(mode="full"), [], lab.call, trace_path=path,
                                completion=lambda *a, **kw: next(sequence))
        self.assertIn("inspect data with wsp_peek", path.read_text())
        self.assertIn("inspect a training gradient", path.read_text())
        self.assertIn("measure a candidate", path.read_text())
        self.assertEqual(lab.trials, 2)
        self.assertIs(lab.current, lab.base)
        self.assertFalse(decision["failed"])
        self.assertEqual(decision["actions"], [])

    def test_demo_end_to_end_without_private_files_or_provider(self):
        path = self.root / "tokenizer.json"
        self.tok.save(str(path))
        manifest = dict(tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), vocab_size=258,
                        bos=0, eos=1, splits={})
        for split, ids in [("train", self.train), ("feedback", self.feedback)]:
            ids.tofile(self.root / (split + ".bin"))
            manifest["splits"][split] = dict(tokens=len(ids), sha256=hashlib.sha256(ids).hexdigest())
        run_lm50.write(self.root / "manifest.json", manifest)
        for mod in (agent, demo_lm50):
            self.enterContext(patch.object(mod, "LM_50M", asdict(self.cfg)))
            self.enterContext(patch.object(mod, "Schedule", return_value=self.trainer.schedule))
        inspect = reply(("wsp_info", dict(layer=0)), ("wsp_peek", dict(split="train")))
        trial = reply(("wsp_apply", dict(actions=[self.action])))
        choose = reply(("wsp_finish", dict(commit=True, rationale="trial")))
        skip = reply(("wsp_finish", dict(commit=False, rationale="pass")))
        responses = iter([inspect, trial, choose, inspect, trial, skip])
        decide = agent.decide
        self.enterContext(patch.object(agent, "decide", side_effect=lambda *a, **kw: decide(
            *a, **kw, completion=lambda *args, **kwargs: next(responses))))
        root = self.root / "demo"
        result = demo_lm50.demo(self.root, root, no_gradients=True)
        self.assertFalse(result["failed"])
        self.assertEqual(result["after"], result["before"])
        self.assertFalse((root / "D/g-1").exists())
        self.assertEqual(controller.read(root / "prompts/seed.json"), agent.request_body())
        self.assertIn("wsp_apply", (root / "prompts/seed.txt").read_text())
        self.assertNotIn("wsp_gradients", (root / "prompts/D-1.json").read_text())

    def test_advanced_diagnostics_are_private_and_reversible(self):
        self.trainer.update(self.train)
        original = deepcopy(self.net.state_dict())
        lab = self.lab(mode="none")
        probe = dict(prompt="Ice", target=" melts")
        for name, args in [
            ("search_weights", dict(matrix="L0.wq", axis="row", limit=2)),
            ("rank_layers", dict(layers=[0, 1])),
            ("ablate", dict(matrix="L1.w2", neurons=[1, 2])),
            ("activation_patch", dict(**probe, source="Water", channels=[0, 3], layer=0)),
            ("trace_error", probe),
            ("find_features", dict(pairs=[dict(positive="Ice", negative="Fire")], layer=0)),
            ("svd", dict(matrix="L0.wq", rows=[0, 3], k=1)),
            ("compare", {}),
        ]:
            with self.subTest(tool=name):
                result = lab.call("wsp_" + name, args)
                self.assertNotIn("error", result)
                self.assertEqual(result["weights"], "original")
                self.assertIn("error", lab.call("wsp_" + name, dict(args, split="test")))
        self.assertEqual(result["changed"], 0)
        self.assertEqual(lab.trials, 0)
        self.assertTrue(self.net.training)
        for name, value in self.net.state_dict().items():
            self.assertTrue(torch.equal(value, original[name]))

    def test_structured_edit_replay_and_trial_budget(self):
        from experiments.edits import apply

        lab = self.lab()
        original = self.views["L1.wq"].clone()
        params = dict(source=dict(matrix="L0.wq", heads=[0]), destination=dict(matrix="L1.wq", heads=[1]))
        copied = lab.call("wsp_copy_circuit", params)
        self.assertEqual(copied["weights"], "trial")
        self.assertTrue(
            torch.equal(wsp_views(lab.current.net, self.cfg)["L1.wq"][:, 8:], self.views["L0.wq"][:, :8])
        )
        self.assertEqual(lab.call("wsp_compare", {})["changed_tensors"], 1)
        invalid = lab.call("wsp_copy_circuit", dict(params, destination=dict(matrix="L1.wk", heads=[1])))
        self.assertIn("error", invalid)
        self.assertEqual(lab.actions[0]["op"], "copy")
        factors = dict(
            matrix="L1.wq", rows=[1, 3], cols=[4, 6], left=[[1], [-2]], right=[[0.1, 0.5]], value=0.4
        )
        result = lab.call("wsp_low_rank_update", factors)
        self.assertEqual(result["trials_left"], 0)
        self.assertTrue(torch.equal(original, self.views["L1.wq"]))
        self.assertIn("budget", lab.call("wsp_low_rank_update", factors)["error"])
        apply(self.trainer, lab.actions)
        expected = original.clone()
        expected[1:3, 4:6] += torch.tensor([[0.04, 0.2], [-0.08, -0.4]])
        torch.testing.assert_close(self.views["L1.wq"], expected)
        self.assertTrue(torch.equal(self.views["L1.wq"], wsp_views(lab.current.net, self.cfg)["L1.wq"]))

    def test_parallel_controller_stages_only_measured_winner(self):
        lab = self.lab(mode="none")
        candidates = [[dict(self.action, value=v)] for v in (0.01, 0.0, -0.01)]
        calls = iter(
            [
                reply(("wsp_parallel_trials", dict(candidates=candidates))),
                reply(("wsp_peek", dict(split="train")), ("wsp_inspect", dict(name="head"))),
                reply(("wsp_parallel_trials", dict(candidates=candidates))),
                reply(("wsp_finish", dict(commit=True, rationale="Lowest measured loss."))),
            ]
        )
        path = self.root / "batch.json"
        decision = agent.decide(
            dict(mode="none"), [], lab.call, trace_path=path, completion=lambda *a, **kw: next(calls)
        )
        self.assertFalse(decision["failed"])
        self.assertIn("inspect data with wsp_peek", path.read_text())
        self.assertEqual(lab.trials, 3)
        independent = [self.lab().call("wsp_apply", dict(actions=actions))["after"] for actions in candidates]
        self.assertEqual(lab.actions, candidates[int(np.argmin(independent))])
        self.assertEqual(decision["actions"], lab.actions)
        self.assertTrue(torch.equal(self.views["head"], torch.zeros_like(self.views["head"])))
        self.assertIn("budget", lab.call("wsp_parallel_trials", dict(candidates=candidates))["error"])

    def test_subset_uses_only_permitted_snapshot(self):
        name = "wsp_optimize_subset"
        args = dict(matrix="head", cols=[1, 4], lr=0.05)
        for mode in ("none", "norms", "seed"):
            lab = self.lab(mode)
            self.assertNotIn(name, lab.tools)
            self.assertIn("error", lab.call(name, args))
            self.assertIn(
                "error",
                lab.call(
                    "wsp_parallel_trials",
                    dict(
                        candidates=[[dict(matrix="head", op="subtract_gradient", value=0.01)], [self.action]]
                    ),
                ),
            )
        snapshot = self.snapshot()
        lab = self.lab("full", snapshot=snapshot)
        self.assertIn("error", lab.call(name, dict(args, steps=2)))
        self.assertEqual(lab.call(name, args)["weights"], "trial")
        expected = self.views["head"].clone()
        expected[:, 1:4] -= 0.05 * torch.from_numpy(snapshot["head"][:, 1:4].copy())
        torch.testing.assert_close(wsp_views(lab.current.net, self.cfg)["head"], expected)
        self.assertEqual(lab.actions, [dict(matrix="head", cols=[1, 4], op="subtract_gradient", value=0.05)])
