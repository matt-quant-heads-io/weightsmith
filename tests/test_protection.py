"""Exercise optimizer projection and probe controls on small CPU models."""

import copy
import unittest

import numpy as np
import torch

from experiments.persistence import ARMS, configuration, mute_matching_heads
from experiments.protection import WeightLocks
from experiments.score_persistence import contrasts
from wsp.model import LM_50M, Config, wsp_views
from wsp.trainer import Schedule, Trainer


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        cfg = Config(
            **dict(LM_50M, n_layer=2, n_head=2, d_model=16, d_head=8, d_mlp=64, vocab_size=96, ctx=32)
        )
        self.t = Trainer(cfg, Schedule(batch=2, microbatch=1), "cpu", data_id="test")
        self.data = np.arange(1024, dtype="<u2") % 96
        for _ in range(3):
            self.t.update(self.data)
        self.w = wsp_views(self.t.net, cfg)
        self.spec = [
            dict(matrix="head", rows=[4, 9], cols=[1, 18]),
            dict(matrix="wk", heads=[1]),
            dict(matrix="w2", layers=[1]),
        ]

    def test_lock_with_live_momentum_and_mixed_selectors(self):
        locks = WeightLocks(self.t, self.spec)
        self.assertEqual(locks.size, 5 * 17 + 2 * 8 * 16 + 64 * 16)
        before = {k: v.clone() for k, v in self.w.items()}
        seen = []

        def observer(step, grad):
            seen.append((step, grad["head"][4:9, 1:18].norm().item()))

        locks.update(self.data, observer)
        locks.update(self.data, observer)
        locks.verify()
        self.assertEqual([s for s, _ in seen], [3, 4])
        self.assertTrue(all(v > 0 for _, v in seen))
        for name in ["L1.w2", "L0.wk", "L1.wk", "head"]:
            selected = {"wk": (slice(None), slice(8, None)), "head": (slice(4, 9), slice(1, 18))}.get(
                name.split(".")[-1], slice(None)
            )
            self.assertTrue(torch.equal(before[name][selected], self.w[name][selected]))
        for name in ["L0.wk", "L1.wk", "head", "L0.w2"]:
            self.assertFalse(torch.equal(before[name], self.w[name]))
        self.w["L0.wk"][3, 10] += 1
        with self.assertRaisesRegex(ValueError, "protected region"):
            locks.verify()
        locks.restore()
        locks.verify()

    def test_empty_lock_preserves_exact_replay(self):
        other = copy.deepcopy(self.t)
        self.assertEqual(WeightLocks(self.t, []).update(self.data), other.update(self.data))
        for x, y in zip(self.t.net.parameters(), other.net.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_malformed_overlapping_or_invalid_masks(self):
        for spec in [
            [{}],
            [None],
            [dict(matrix="emb", rows=[1])],
            [dict(matrix="wq", cols=[0, 17])],
            [dict(matrix="wk", heads=[1]), dict(matrix="wk", layers=[1])],
            [dict(matrix="head", rows=[-1, 3])],
            [dict(matrix="wo", heads=[2])],
        ]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                WeightLocks(self.t, spec)

    def test_probe_restores_weights_even_if_it_fails(self):
        original = self.w["L1.wo"].clone()
        with self.assertRaisesRegex(RuntimeError, "test"):
            with mute_matching_heads(self.t, "H"):
                self.assertEqual(self.w["L1.wo"][:8].count_nonzero(), 0)
                self.assertTrue(torch.equal(original[8:], self.w["L1.wo"][8:]))
                raise RuntimeError("test")
        self.assertTrue(torch.equal(original, self.w["L1.wo"]))

    def test_readout_decomposition_recovers_the_real_logits(self):
        from experiments.circuits import copy_batch, induction
        from experiments.trace_persistence import trace

        batch, answer, other = copy_batch(self.t, 42, 16, 12, challenge=True)
        rows = trace(self.t, batch, answer, other, slice(4, 8))
        reference = induction(self.t, seed=42, pairs=16, distance=12, challenge=True)
        self.assertAlmostEqual(rows[-1]["all"]["log_odds"], reference["mean_log_odds"], places=6)
        self.assertEqual(rows[-1]["all"]["both_swaps"], reference["both_swaps_correct"])
        for row in rows:
            self.assertAlmostEqual(
                row["all"]["log_odds"], row["designated"]["log_odds"] + row["other"]["log_odds"], places=6
            )

    def test_matched_interventions_and_effects(self):
        recipes = {k: [k] for k in ["base", "long", "gate", "original"]}
        arms = {k: configuration(k, recipes) for k in ARMS}
        self.assertEqual(arms["K"][0], arms["P"][0])
        self.assertEqual(arms["H"][0], arms["U"][0])
        for a in "SLGH":
            self.assertEqual(arms[a][1], arms["S"][1])
        values = {a: 0.0 for a in ARMS}
        values.update(S=2, L=3, G=4, H=5)
        c = contrasts(values)
        self.assertEqual((c["long_main"], c["gate_main"], c["interaction"]), (1.0, 2.0, 0.0))

    def test_replay_gate_and_protected_channels_through_an_update(self):
        import json

        from experiments.circuits import copy_batch, induction, install
        from experiments.persistence import DEFAULT
        from experiments.persistence_design import validate_patch
        from experiments.trace_matcher import measure

        cfg = Config(**dict(LM_50M, n_layer=2, vocab_size=96, ctx=64))
        t = Trainer(cfg, Schedule(batch=2, microbatch=1), "cpu", data_id="test")
        programs = json.loads(DEFAULT.read_text())
        recipe, regions = configuration("H", programs)
        install(t, recipe)
        locks = WeightLocks(t, regions)
        self.assertEqual(locks.size, 5_094_048 - (12288 - 96) * (193 + 96))
        # Input is already normalized here. Channel 48 represents the constant.
        w = wsp_views(t.net, cfg)
        x = torch.zeros(1, 512)
        x[:, 48] = 1.0
        x[:, 97:102] = torch.tensor([-1.0, -0.02, 0.0, 0.02, 1.0])
        y = (x @ w["L1.w1"][:, :96]).relu().square() @ w["L1.w2"][:96]
        expected = torch.zeros_like(y)
        expected[0, 145] = -1.0
        expected[0, 149] = 1.0
        torch.testing.assert_close(y, expected)

        def challenge():
            return induction(t, seed=11862, distance=32, pairs=32, challenge=True)["both_swaps_correct"]

        prompts = copy_batch(t, 11862, 32, 32, challenge=True)
        path = measure(t, *prompts)
        self.assertGreater(path["correct_location"], 0.9)
        self.assertAlmostEqual(
            path["designated_margin"],
            induction(t, seed=11862, pairs=32, distance=32, challenge=True)["mean_log_odds"],
            places=5,
        )
        self.assertGreater(challenge(), 0.85)
        with mute_matching_heads(t, "H"):
            self.assertEqual(challenge(), 0.0)
        locks.update(self.data)
        locks.verify()
        original = copy.deepcopy(t)
        w["L1.wq"][1, 64] += 1.0
        with self.assertRaisesRegex(ValueError, "outside protected region"):
            validate_patch(original, t, "long")
        w["L1.w2"][1, 193] += 1.0
        with self.assertRaisesRegex(ValueError, "write only"):
            validate_patch(original, t, "gate")
