"""Conventional QA baselines, including signal at the first step and identical example order."""

import math
import unittest

import torch
import torch.nn.functional as F

from experiments.qa_train import (
    NO,
    STEPS,
    YES,
    batches,
    initial,
    loss,
    multiplier,
    predict,
)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    def test_identical_three_question_order_and_fixed_schedule(self):
        order = list(range(569, -1, -1))
        groups = batches(order, "matched")
        self.assertEqual(len(groups), 200)
        for i, group in enumerate(groups):
            self.assertEqual(group, [order[(3 * i + j) % 570] for j in range(3)])
        self.assertEqual(batches(order, "scratch"), batches(order, "pretrained"))
        self.assertEqual(len(batches(order, "scratch")[0]), 16)
        self.assertAlmostEqual(multiplier(20), 1.0)
        self.assertAlmostEqual(multiplier(STEPS), 0.1)

    def test_gradient_nonzero_and_first_step_improves(self):
        data = dict(
            sequences=[[0, 42, 1, k, 0] for k in (45, 39, 88)]
            + [[0, 29, 30, 1, k, 0] for k in (26, 53, 57, 72)],
            index=[0, 3, 7],
            gold=[2, 1],
        )
        net = initial(74, "cpu")
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
        before = loss(net, data, [0, 1], "cpu")
        self.assertAlmostEqual(float(before.detach()), math.log(12) / 2, places=5)
        before.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        self.assertGreater(float(norm), 1e-3)
        opt.step()
        with torch.no_grad():
            scores = predict(net, data, "cpu", batch=4)
            direct = []
            for s in data["sequences"]:
                z = net(torch.tensor([s]))[0, -1]
                direct.append(float(z[YES] - z[NO]))
            torch.testing.assert_close(
                torch.tensor(scores[0] + scores[1]), torch.tensor(direct), atol=2e-5, rtol=1e-4
            )
            after = loss(net, data, [0, 1], "cpu")
            self.assertLess(float(after), float(before))
            self.assertAlmostEqual(
                float(after),
                sum(
                    float(F.cross_entropy(torch.tensor([v]), torch.tensor([k])))
                    for v, k in zip(scores, data["gold"], strict=True)
                )
                / 2,
                places=5,
            )
