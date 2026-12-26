"""CPU conformance checks. No provider or dataset access."""

import copy
import math
import unittest

import numpy as np
import torch

from experiments.circuit_tools import CircuitLab
from experiments.circuits import induction, install, rollout
from experiments.induction import conditioned, match_groups
from experiments.looped import compile_block, run
from experiments.sudoku import readout_scores, scores
from wsp.model import LM_50M, Config, wsp_views
from wsp.program import construct
from wsp.trainer import Schedule, Trainer


class ProgramTests(unittest.TestCase):
    def test_child_rejects_unapproved_operations_and_nonfinite(self):
        inputs = dict(a=np.zeros((4, 4)))
        for source in [
            "import os",
            'open("secret")',
            'np.load("file")',
            "W.__class__",
            'W["a"] = np.ones(5)',
            'W["a"][0,0] = 1e500',
            'W["new"] = W["a"]',
        ]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                construct(source, inputs)
        self.assertFalse(inputs["a"].any())

    def test_reduction_methods_in_child(self):
        w = construct("a=W['x']\na[:,0]=a.mean(axis=1)\na[1,:]=a.sum(axis=0)", {"x": np.eye(2)})
        np.testing.assert_allclose(w["x"], [[0.5, 0], [1, 1]])

    def test_match_groups(self):
        stream = np.array([3, 4, 7, 3, 4, 7, 3, 4, 2, 1, 3, 4, 7, 3, 4, 7, 3, 4, 7, 3, 4, 7])
        self.assertEqual(np.flatnonzero(match_groups(stream, 16) == 1).tolist(), [5, 6, 7, 15, 21])
        self.assertEqual(np.flatnonzero(match_groups(stream, 16) == 2).tolist(), [8])

    def test_tie_break_does_not_count_as_forced_digit(self):
        q = torch.tensor([[0, 0, 1], [0, 0, 1]])
        answer = torch.tensor([[1, 2, 1], [2, 1, 1]])
        logits = torch.tensor([[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
        s = readout_scores(q, answer, logits)
        self.assertEqual((s["unique_correct"], s["unique_wrong"], s["undecided_blanks"]), (1, 1, 2))
        self.assertEqual((s["solved"], s["exact_with_ties"], s["uncertain_correct"]), (1, 1, 1))

    def test_recurrent_attention(self):
        w = compile_block(
            """W['emb'][1,0]=1
W['L0.v'][0,0]=1
W['L0.o'][0,1]=2
W['head'][1,0]=1""",
            width=8,
            hidden=[4],
            heads=[1],
            length=2,
            vocab=2,
            classes=2,
        )
        x = torch.tensor([[1, 0]])
        got, count = run(w, x, 2)
        self.assertEqual(count, 2)
        torch.testing.assert_close(got, torch.tensor([[[2.0, 0.0], [2.0, 0.0]]]))
        w["L0.v"][:] = 0
        early, n = run(w, x, 5)
        full, _ = run(w, x, 5, stop_on_fixed_point=False)
        self.assertEqual(n, 1)
        self.assertTrue(torch.equal(early, full))
        self.assertEqual(scores(x, torch.tensor([[1, 1]]), torch.tensor([[1, 0]]))["solved"], 0)


class CircuitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def setUp(self):
        self.cfg = Config(
            **dict(LM_50M, d_model=16, n_head=2, d_head=8, d_mlp=64, n_layer=2, ctx=32, vocab_size=96)
        )
        self.a = Trainer(self.cfg, Schedule(batch=2, microbatch=1), "cpu", data_id="fixture")
        self.tokens = np.arange(1024, dtype="<u2") % 96
        self.lab = CircuitLab(self.a, None, self.tokens, self.tokens)
        self.keys = dict(names=["emb", "head"], source="W['head'][:]=0.001*W['emb'].T")

    def test_explicit_program_and_access(self):
        self.assertTrue(
            set(
                [
                    "wsp_program",
                    "wsp_circuit",
                    "wsp_write",
                    "wsp_rank_update",
                    "wsp_rollout",
                    "wsp_activations",
                    "wsp_ablate",
                ]
            )
            <= self.lab.tools.keys()
        )
        self.assertNotIn("wsp_gradients", self.lab.tools)
        with self.assertRaises(ValueError):
            self.lab.call("wsp_peek", dict(split="test"))
        a = self.lab.call("wsp_program", self.keys)
        self.assertEqual(a["trial"], 1)
        self.assertEqual(a["candidate"]["copy"]["both_swaps_correct"], 0)
        clone = copy.deepcopy(self.a)
        install(clone, self.lab.finish(1, "ok")["recipe"])
        self.assertTrue(torch.equal(clone.net.head.weight, self.lab.diag.current.net.head.weight))
        self.assertEqual(self.a.net.head.weight.count_nonzero(), 0)
        with self.assertRaises(ValueError):
            self.lab.call("wsp_program", dict(self.keys, source="import sys"))
        self.assertEqual(self.lab.active, 1)
        self.lab.call("wsp_revert", {})
        self.assertIs(self.lab.diag.current, self.a)

    def test_write_rank_atomicity(self):
        self.lab.call("wsp_write", dict(name="head", entries=[[0, 5, 2.25]]))
        self.lab.call(
            "wsp_rank_update",
            dict(name="head", rows=[0, 2], cols=[5, 7], left=[[1], [2]], right=[[3.0, 4.0]], parent=1),
        )
        w = self.lab.diag.current.net.head.weight
        torch.testing.assert_close(w.T[:2, 5:7], torch.tensor([[5.25, 4], [6, 8.0]]))
        before = w.detach().clone()
        with self.assertRaises(ValueError):
            self.lab.call(
                "wsp_circuit",
                dict(
                    edits=[
                        dict(kind="write", name="head", values=0.1),
                        dict(kind="write", name="L1.wq", entries=[[16, 1, 1]]),
                    ]
                ),
            )
        self.assertTrue(torch.equal(self.lab.diag.current.net.head.weight, before))

    def test_swap_ablation_and_contrast(self):
        self.lab.call(
            "wsp_circuit",
            dict(
                edits=[
                    dict(kind="write", name="L0.wo", entries=[[0, 1, 2.5]]),
                    dict(kind="write", name="L1.wo", entries=[[0, 9, 1.0]]),
                ]
            ),
        )
        self.assertAlmostEqual(self.lab.call("wsp_copy", {})["mean_log_odds"], 0.0)
        self.lab.diag.encode = lambda s: [int(s)]
        r = self.lab.call("wsp_activations", dict(first="2", second="5", layer=1))
        self.assertGreater(r["difference_norm"], 0)
        s = self.lab.call("wsp_ablate", dict(layer=0, heads=[0]))
        self.assertAlmostEqual(s["disabled"]["nats"], math.log(96), places=5)
        self.assertEqual(self.lab.diag.current.net.blocks[0].proj.weight[1, 0].item(), 2.5)

    def test_matched_rollout_preserves_state(self):
        self.a.update(self.tokens)
        twin = copy.deepcopy(self.a)
        rng = torch.get_rng_state()
        before = self.a.muon.state_dict()["state"][0]["buf"].clone()
        r = rollout(self.a, twin.net, self.tokens, self.tokens[:64], 3)
        self.assertTrue(all(x["delta_nats"] == 0 for x in r["measurements"]))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(before, self.a.muon.state_dict()["state"][0]["buf"]))
        self.assertEqual(self.a.step, 1)
        self.assertEqual(self.a.update(self.tokens), twin.update(self.tokens))
        for x, y in zip(self.a.net.parameters(), twin.net.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_two_token_challenge_detects_one_token_shortcut(self):
        class CopyLast(torch.nn.Module):
            def forward(inner, ids):
                # Pick the first successor whose preceding token matches the query.
                pick = torch.where(ids[:, 2] == ids[:, -1], ids[:, 3], ids[:, 6])
                return torch.nn.functional.one_hot(pick[:, None], num_classes=96).float()

        self.a.net = CopyLast()
        self.assertEqual(induction(self.a)["both_swaps_correct"], 1.0)
        self.assertEqual(induction(self.a, challenge=True)["both_swaps_correct"], 0.5)

    def test_controls(self):
        other = copy.deepcopy(self.a)
        recipe = [dict(kind="program", **self.keys)]
        a, b = install(self.a, recipe), install(other, recipe, shuffled=True)
        self.assertAlmostEqual(a[0]["delta_norm"], b[0]["delta_norm"], places=5)
        self.assertFalse(torch.equal(self.a.net.head.weight, other.net.head.weight))
        conditioned(self.a)
        q = wsp_views(self.a.net, self.cfg)["L1.wq"][:, :8]
        torch.testing.assert_close(q.T @ q, torch.eye(8), atol=1e-6, rtol=1e-5)

    def test_controller_requires_evidence_and_recovers_from_rejection(self):
        import json
        import tempfile
        from pathlib import Path
        from experiments.induction import Design
        from experiments.circuit_agent import session

        lab = Design(self.a, None, self.tokens, self.tokens)
        calls = iter(
            [
                ("wsp_program", self.keys),
                ("wsp_finish", dict(trial=1, rationale="premature")),
                ("wsp_ablate", dict(layer=0, heads=[0])),
                ("wsp_rollout", dict(steps=1)),
                ("wsp_finish", dict(trial=1, rationale="done")),
            ]
        )

        def complete(body, timeout):
            op, args = next(calls)
            fn = dict(name=op, arguments=json.dumps(args))
            invocation = dict(id=str(len(body["messages"])), type="function", function=fn)
            return dict(choices=[dict(message=dict(tool_calls=[invocation]))])

        with tempfile.TemporaryDirectory() as tmp:
            d = session(lab, "Test", Path(tmp), turns=5, completion=complete)
            trace = json.loads((Path(tmp) / "trace.json").read_text())
            self.assertEqual(d["rationale"], "done")
            self.assertTrue(d["ablations"])
            self.assertTrue(d["rollouts"])
            self.assertIn("error", json.loads(trace["messages"][5]["content"]))
            with self.assertRaises(FileExistsError):
                session(lab, "Test", Path(tmp), completion=complete)

    def test_replay_uses_actual_activation_on_new_seed(self):
        self.lab.diag.encode = lambda s: [int(s)]
        self.lab.call("wsp_write", dict(name="L1.wo", values=0.0002))
        r = self.lab.call("wsp_activations", dict(first="4", second="9", layer=0, count=2))
        args = dict(name="head", cols=[5, 6], left=dict(difference=r["id"]), right=[[0.1]])
        with self.assertRaisesRegex(ValueError, "parent"):
            self.lab.call("wsp_rank_update", args)
        row = self.lab.call("wsp_rank_update", dict(args, parent=1))
        other = Trainer(self.cfg, Schedule(batch=2, microbatch=1, seed=7), "cpu", data_id="fixture")
        install(other, self.lab.finish(row["trial"], "ok")["recipe"])
        w = other.net.emb.weight
        torch.testing.assert_close(other.net.head.weight[5], 0.1 * (w[4] - w[9]))
        self.assertFalse(torch.equal(self.lab.diag.current.net.head.weight, other.net.head.weight))


class ScoringTests(unittest.TestCase):
    def test_goal_at_boundary_failure_and_no_crossing(self):
        from experiments.score_induction import aggregate, summarize

        def curve(offset):
            return [dict(step=i, tokens=i * 32768, nats=8 - (i + offset) / 1000) for i in range(0, 4001, 100)]

        logs = {a: dict(validation=curve(d)) for a, d in zip("ABCD", [0, 600, 600, -1500], strict=True)}
        logs["B"]["validation"][-1]["nats"] = 5
        s = summarize(logs, dict(A=4, B=5, C=3, D=7))
        self.assertEqual(s["arms"]["C"]["crossing_tokens"], 2400 * 32768)
        self.assertEqual(s["arms"]["C"]["test_delta"], -1)
        self.assertTrue(s["arms"]["C"]["goal_met"])
        self.assertFalse(s["arms"]["B"]["goal_met"])
        self.assertFalse(s["arms"]["D"]["goal_met"])
        self.assertIsNone(aggregate([s, s])["D"]["fraction_saved_vs_A"])
        self.assertEqual(aggregate([s, s])["C"]["goal_met"], 2)

    def test_reject_tampered_measurement(self):
        import tempfile
        from pathlib import Path

        from experiments.run_lm50 import write
        from experiments.score_induction import digest, read_arm

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = dict(
                seed=0,
                arm="C",
                data_id="abc",
                finished=True,
                recipe_sha256="selected",
                train=[dict(step=i, nats=4.0) for i in range(1, 4001)],
            )
            write(root / "log.json", log)
            (root / "latest.pt").write_bytes(b"sample")
            sha = digest(root / "latest.pt")
            write(root / "checkpoint.json", dict(sha256=sha))
            np.array([1, 3], dtype="<f4").tofile(root / "test.losses")
            write(
                root / "test.json",
                dict(checkpoint=sha, nats=2.0, dataset="test", losses=digest(root / "test.losses")),
            )
            meta = dict(tokens=2, source_manifest="abc", sha256="test")
            read_arm(root, 0, "C", meta, {"selected"})
            with self.assertRaisesRegex(ValueError, "wrong decision"):
                read_arm(root, 0, "C", meta, {"other"})
            (root / "test.losses").write_bytes(b"bad loss")
            with self.assertRaisesRegex(ValueError, "test data"):
                read_arm(root, 0, "C", meta, {"selected"})
