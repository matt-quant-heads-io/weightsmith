import unittest

import numpy as np
import torch

from experiments.edits import apply
from wsp.model import Config, LM_50M, wsp_views
from wsp.trainer import Schedule, Trainer


class EditTests(unittest.TestCase):
    def setUp(self):
        cfg = Config(**dict(LM_50M, d_model=16, d_mlp=64, n_head=2, d_head=8,
                            vocab_size=300, n_layer=3, ctx=8))
        self.trainer = Trainer(cfg, Schedule(), "cpu", data_id="test")
        self.views = wsp_views(self.trainer.net, cfg)

    def test_multiple_blocks_and_head_axes(self):
        before = {k: v.clone() for k, v in self.views.items()}
        acts = [dict(matrix=m, heads=[1], layers=[0, 2], op="add", value=2.) for m in ("wv", "wo")]
        changes = apply(self.trainer, acts)
        self.assertEqual(len(changes), 4)
        for k, original in before.items():
            if k in ("L0.wv", "L2.wv"):
                original[:, 8:] += 2.
            if k in ("L0.wo", "L2.wo"):
                original[8:] += 2.
            torch.testing.assert_close(self.views[k], original, rtol=0, atol=0)

    def test_failed_program_is_atomic_and_cannot_read_unavailable_gradients(self):
        before = self.views["head"].clone()
        first = dict(matrix="head", op="add_embedding", value=0.1)
        grad = dict(matrix="head", op="subtract_gradient", value=0.01)
        with self.assertRaisesRegex(ValueError, "cannot access gradients"):
            apply(self.trainer, [first, grad])
        self.assertTrue(torch.equal(before, self.views["head"]))
        with self.assertRaisesRegex(ValueError, "outside parameter"):
            apply(self.trainer, [first, dict(grad, rows=[0, 17])])
        self.assertTrue(torch.equal(before, self.views["head"]))

    def test_gradient_updates_only_the_token_columns(self):
        g = np.ones((16, 300), dtype=np.float32)
        g[:, 256:] = 2
        apply(self.trainer, [dict(matrix="head", cols=[256, 300], op="subtract_gradient", value=0.5)],
              {"head": g})
        self.assertEqual(self.views["head"][:, :256].count_nonzero().item(), 0)
        self.assertTrue((self.views["head"][:, 256:] == -1).all())
