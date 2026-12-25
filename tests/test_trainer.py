import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from baseline.train import ByteGPT
from experiments.smoke_lm50 import smoke
from wsp.model import Config, LM_50M, param_shapes, wsp_views
from wsp.trainer import Schedule, Trainer


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(**dict(LM_50M, n_layer=2, d_model=16, n_head=2, d_head=8, d_mlp=64, ctx=8))
        self.data = np.arange(32, dtype=np.uint16) * 375
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_default_and_50m_shapes(self):
        with torch.device("meta"):
            self.assertEqual(ByteGPT(1, 8, 2, 8).head.weight.shape[0], 257)
            c = Config(**LM_50M)
            net = ByteGPT(c.n_layer, c.d_model, c.n_head, c.ctx, c.vocab_size)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 50331648)
        self.assertEqual({k: tuple(v.shape) for k, v in wsp_views(net, c).items()}, param_shapes(c))

    def test_mean_gradient_unaffected_by_microbatch_size(self):
        def observed(microbatch):
            t = Trainer(self.cfg, Schedule(batch=4, microbatch=microbatch), "cpu", data_id="sample")
            with torch.no_grad():
                t.net.head.weight.normal_(0., 0.01)
                for block in t.net.blocks:
                    block.proj.weight.normal_(0., 0.01)
            obs = {}
            nll = t.evaluate(self.data)
            loss = t.update(self.data, lambda i, views: obs.update({k: g.clone() for k, g in views.items()}))
            self.assertAlmostEqual(loss, nll, places=5)
            self.assertTrue(all(p.grad is None for p in t.net.parameters()))
            return obs

        whole, accumulated = observed(4), observed(1)
        for k in whole:
            torch.testing.assert_close(whole[k], accumulated[k], atol=1e-6, rtol=1e-5)

    def test_rejects_changed_data_and_invalid_targets(self):
        s = Schedule(batch=4, microbatch=2)
        trainer = Trainer(self.cfg, s, "cpu", data_id="training-set")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            trainer.save(path)
            with self.assertRaisesRegex(ValueError, "data differs"):
                Trainer(self.cfg, s, "cpu", data_id="other").restore(path)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            trainer.update(self.data[:-1])
        self.data[-1] = self.cfg.vocab_size
        with self.assertRaisesRegex(ValueError, "outside vocabulary"):
            trainer.update(self.data)
        self.assertEqual(trainer.step, 0)

    def test_synthetic_edit_and_exact_optimizer_replay(self):
        report = smoke("cpu", tiny=True)
        self.assertTrue(report["exact_restore"])
        self.assertGreater(report["changed"], 0)
