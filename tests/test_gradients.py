"""Synthetic fixtures only. No dataset, training steps, or model provider."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import torch

import coach
from wsp import gradients, lab
from wsp.model import Config, param_shapes, torch_to_wsp, zeros


class GradientTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.directory = root / "gradients"
        self.enterContext(patch.dict(os.environ, {gradients.ENV: str(self.directory)}))
        self.enterContext(patch.object(lab, "LAB", root / "lab"))
        self.enterContext(patch.object(lab, "PROGRAMS", root / "programs"))
        (lab.LAB / "ckpt").mkdir(parents=True)
        lab.PROGRAMS.mkdir()
        self.cfg = Config(n_layer=2, d_model=8, n_head=2, d_head=4, d_mlp=32, ctx=8, pos_emb=False, bias=False)
        (lab.LAB / "config.json").write_text(self.cfg.to_json())
        self.net = coach.T.ByteGPT(2, 8, 2, 8)
        for i, p in enumerate(self.net.parameters()):
            p.grad = torch.arange(p.numel(), dtype=p.dtype).reshape_as(p) + 10000 * i
        self.stats = dict.fromkeys(param_shapes(self.cfg), 0.0)

    def test_views_and_pre_update_snapshot(self):
        # The first observation contributes to segment stats but creates no files.
        coach.observe_gradients(self.net, self.cfg, self.stats, 18)
        self.assertIsNone(gradients.current(self.cfg))
        coach.observe_gradients(self.net, self.cfg, self.stats, 19, self.directory)
        snapshot = gradients.current(self.cfg)
        self.assertEqual(snapshot.step, 19)
        self.assertEqual(set(snapshot), set(param_shapes(self.cfg)))
        expected = {"emb": self.net.emb.weight.grad, "head": self.net.head.weight.grad.T}
        for i, block in enumerate(self.net.blocks):
            q, k, v = block.qkv.weight.grad.chunk(3)
            for suffix, raw in zip(("wq", "wk", "wv", "wo", "w1", "w2"),
                                   (q, k, v, block.proj.weight.grad, block.fc.weight.grad, block.out.weight.grad)):
                expected[f"L{i}.{suffix}"] = raw.T
        self.net.zero_grad(set_to_none=True)
        for key, raw in expected.items():
            np.testing.assert_array_equal(snapshot[key], raw.numpy())
            self.assertAlmostEqual(self.stats[key] / (2 * raw.square().sum().item()), 1.0, places=5)
        with self.assertRaises(ValueError):
            snapshot["emb"][0, 0] = 10
        with self.assertRaises(KeyError):
            snapshot["../emb"]
        with self.assertRaisesRegex(ValueError, "missing training gradient"):
            coach.observe_gradients(self.net, self.cfg, self.stats, 20)

    def test_program_edits_only_selected_heads_and_records_sources(self):
        coach.observe_gradients(self.net, self.cfg, self.stats, 19, self.directory)
        lab._save(zeros(self.cfg))
        lab._append_history(dict(version=0, dev_bpb=8.0))
        src = """def program(W, cfg, lib):
    for i in range(cfg.n_layer):
        key = lib.layer(i) + 'wv'
        s = lib.head_slice(1)
        W[key][:, s] -= lib.gradients[key][:, s]
"""
        with patch.object(lab, "_quick_eval", return_value=7.0), patch("sys.stdin", io.StringIO(src)), redirect_stdout(io.StringIO()):
            lab.main(["apply", "-"])
        expected = zeros(self.cfg)
        for i, block in enumerate(self.net.blocks):
            expected[f"L{i}.wv"][:, 4:] = -block.qkv.weight.grad.numpy()[20:24].T
        coach.wsp_to_torch_(self.net, lab._load(), self.cfg)
        for name, w in torch_to_wsp(self.net, self.cfg).items():
            np.testing.assert_array_equal(w, expected[name])
        row = lab._history()[-1]
        self.assertEqual(row["gradient_step"], 19)
        self.assertEqual(row["gradient_names"], ["L0.wv", "L1.wv"])
        # Ordinary program replay never borrows a live coaching snapshot.
        with self.assertRaisesRegex(AttributeError, "gradients"):
            lab._run_program(src, zeros(self.cfg), self.cfg)

    def test_bounded_window_and_no_access_outside_pause(self):
        with self.assertRaisesRegex(SystemExit, "only available"):
            lab.main(["gradients", "head"])
        coach.observe_gradients(self.net, self.cfg, self.stats, 19, self.directory)
        with redirect_stdout(io.StringIO()) as output:
            lab.main(["gradients", "emb", "--row", "1", "--col", "5", "--rows", "1", "--cols", "2"])
        self.assertIn("step 19", output.getvalue())
        self.assertIn("[1:2, 5:7]", output.getvalue())
        self.assertIn("[[13. 14.]]", output.getvalue())
        for extra in (["--rows", "17"], ["--col", "-1"], ["--row", "257"]):
            with self.assertRaises(SystemExit):
                lab.main(["gradients", "emb", *extra])
        del os.environ[gradients.ENV]
        self.assertIsNone(gradients.current(self.cfg))

    def test_pause_report_respects_access(self):
        w = {"dummy": np.ones((1, 2))}
        for mode in ("full", "norms", "off"):
            stats = {"dummy": 4.0} if mode != "off" else None
            text = coach.report(1, 2, 1, 0.1, [{"bpb": 5.0}], stats, w, w, w, 4.0, [],
                                {"interventions": []}, [], "", mode)
            self.assertEqual("|grad|" in text, mode != "off")
            self.assertEqual("wsp_gradients" in text, mode == "full")
            self.assertIn("dev bits/byte", text)

    def test_program_cli_strips_credentials_even_with_a_fixed_hash_seed(self):
        settings = dict.fromkeys(lab.PROVIDER_KEYS, "dummy")
        with patch.dict(os.environ, {**settings, "PYTHONHASHSEED": "0"}), \
                patch.object(lab.os, "execve", side_effect=SystemExit) as launch:
            with self.assertRaises(SystemExit):
                lab.main()
            child = launch.call_args.args[2]
            self.assertTrue(set(settings).isdisjoint(child))
            self.assertEqual(child["PYTHONHASHSEED"], "0")
            self.assertEqual(child[gradients.ENV], str(self.directory))

    def test_expert_drops_inherited_snapshot_and_tool_unless_enabled(self):
        with patch.object(coach.subprocess, "Popen") as start, patch("builtins.open", mock_open()), \
                patch.dict(os.environ, dict.fromkeys(lab.PROVIDER_KEYS, "dummy")), \
                patch.object(coach.threading, "Thread"):
            for directory in (None, self.directory.parent / "fresh"):
                coach.Expert("unused", None, "unused", gradient_dir=directory)
                cmd = start.call_args.args[0]
                env = start.call_args.kwargs["env"]
                self.assertNotIn("VAST_API_KEY", env)
                self.assertNotIn("VASTAI_API_KEY", env)
                self.assertEqual(env["OPENROUTER_API_KEY"], "dummy")
                tools = cmd[cmd.index("--tools") + 1].split(",")
                self.assertEqual("wsp_gradients" in tools, directory is not None)
                self.assertEqual(env.get(gradients.ENV), str(directory) if directory else None)

    def test_cli_default_and_resume_policy(self):
        out = self.directory.parent
        with patch.object(coach, "run") as run:
            def resolve(*flags):
                with patch("sys.argv", ["coach.py", "--out", str(out), *flags]):
                    coach.main()
                args, _, _, directory = run.call_args.args
                self.assertEqual(directory is not None, args.gradients == "full")
                if directory:
                    self.assertFalse(directory.parent.exists())
                return args.gradients

            self.assertEqual(resolve(), "full")
            self.assertEqual(resolve("--no-gradients"), "off")
            self.assertEqual(resolve("--gradients", "norms"), "norms")
            (out / "log.json").write_text("{}")
            self.assertEqual(resolve("--resume"), "norms")
            (out / "log.json").write_text(json.dumps({"gradient_access": "off"}))
            self.assertEqual(resolve("--resume"), "off")
            self.assertEqual(resolve("--resume", "--gradients", "full"), "full")


if __name__ == "__main__":
    unittest.main()
