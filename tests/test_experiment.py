import hashlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import run_lm50 as run
from experiments.score_lm50 import validation_summary
from wsp.model import LM_50M
from wsp.trainer import Schedule


class ExperimentTests(unittest.TestCase):
    def test_matched_training_branches_and_access(self):
        """No-op coaches reproduce the seed-only path after a fork at 250."""
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(tmp)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(5)
        config = dict(LM_50M, d_model=8, n_head=1, d_head=8, d_mlp=32, ctx=4,
                      n_layer=1, vocab_size=36)
        self.enterContext(patch.object(run, 'LM_50M', config))
        self.enterContext(patch.object(run, 'PAUSES', (250,)))
        self.enterContext(patch.object(run, 'Schedule', return_value=Schedule(steps=500, batch=1, microbatch=1)))
        splits = {}
        for name, count in [('train', 2000), ('validation', 12), ('feedback', 8)]:
            x = rng.integers(1, config['vocab_size'], size=count, dtype='<u2')
            x.tofile(root/(name+'.bin'))
            splits[name] = dict(tokens=len(x), sha256=hashlib.sha256(x).hexdigest())
        run.write(root/'manifest.json', dict(vocab_size=36, bos=0, eos=1, dtype='<u2', splits=splits))
        run.write(root/'seed.json', dict(actions=[dict(matrix="head", op="add_embedding", value=0.004)]))
        logs = {}

        def accept(path, report):
            original(path, report)
            if path.name == "request-250.json":
                original(path.parent/'response-250.json', dict(actions=[]))

        original = run.write
        with patch.object(run, 'write', accept), redirect_stdout(io.StringIO()):
            for arm in "ABCD":
                run.run(Namespace(arm=arm, out=root, data=root, device="cpu", report_only=True, no_gradients=False))
                logs[arm] = json.loads((root/arm/'log.json').read_text())

        self.assertNotEqual(logs['A']['train'], logs['B']['train'])
        for arm in "CD":
            self.assertEqual(logs[arm]['train'], logs['B']['train'])
            obs = json.loads((root/arm/'request-250.json').read_text())
            self.assertEqual("gradient_windows" in obs, arm == 'D')
            self.assertNotIn('validation', obs)
            self.assertNotIn('test', obs)
            self.assertEqual(obs['step'], 250)
            self.assertEqual(logs[arm]['interventions'][0]['changes'], [])
            self.assertEqual(logs[arm]['interventions'][0]['gradient_reads'], [])

    def test_scoring_uses_first_crossing_and_handles_non_crossing(self):
        def curve(speed):
            return dict(validation=[dict(step=i, tokens=i*32768, nats=8-i*speed/1000)
                                    for i in range(0, 4001, 100)])
        result = validation_summary(dict(A=curve(1), B=curve(0.5), D=curve(1.27)))
        self.assertEqual(result['arms']['A']['crossing_tokens'], 3000 * 32768)
        self.assertIsNone(result['arms']['B']['fraction_saved_vs_A'])
        self.assertAlmostEqual(result['arms']['D']['fraction_saved_vs_A'], 0.2)
