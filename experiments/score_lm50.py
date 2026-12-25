"""Score locked runs on the withheld token stream and compute paired comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .run_lm50 import load_tokens, write
from wsp.model import Config, LM_50M
from wsp.trainer import Schedule, Trainer


def validation_summary(logs):
    """A fixed three-observation target. Never extrapolate a missing crossing."""
    reference = {r['step']: r['nats'] for r in logs['A']['validation']}
    target = sum(reference[i] for i in (2800, 2900, 3000)) / 3
    scores = {}
    for arm, log in logs.items():
        rows = log['validation']
        if [r['step'] for r in rows] != list(range(0, 4001, 100)):
            raise ValueError(f'incomplete validation curve for {arm}')
        if any(not math.isfinite(r['nats']) or r['tokens'] != r['step'] * 32768 for r in rows):
            raise ValueError('invalid measurement')
        first = next((rows[i]['tokens'] for i in range(2, len(rows))
                      if sum(r['nats'] for r in rows[i-2:i+1])/3 <= target), None)
        scores[arm] = dict(crossing_tokens=first, validation_nats=rows[-1]['nats'],
                           validation_perplexity=math.exp(rows[-1]['nats']))
    for row in scores.values():
        first = row['crossing_tokens']
        row['fraction_saved_vs_A'] = None if first is None else 1 - first/scores['A']['crossing_tokens']
    return dict(target_nats=target, arms=scores)


@torch.inference_mode()
def test_losses(trainer, data):
    values = []
    trainer.net.eval()
    for x, y in trainer._batches(data):
        logits = trainer.net(x)
        nats = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        values.append(nats.cpu().numpy())
    return np.concatenate(values)


def paired_interval(loss_diff, tokens):
    """Resample documents together, including the final truncated document."""
    starts = np.r_[0, np.flatnonzero(tokens[:-1] == 1) + 1]
    totals = np.add.reduceat(loss_diff.astype(np.float64), starts)
    sizes = np.diff(np.r_[starts, len(tokens)])
    rng = np.random.default_rng(0)
    means = []
    for _ in range(20):
        ids = rng.integers(len(sizes), size=(100, len(sizes)))
        means.extend(totals[ids].sum(axis=1) / sizes[ids].sum(axis=1))
    return dict(delta_nats=totals.sum()/len(tokens),
                document_bootstrap_95=np.quantile(means, [0.025, 0.975]).tolist())


def score(root, data, device):
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    data_id = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    logs = {}
    for arm in "ABCD":
        log = json.loads((root/arm/'log.json').read_text())
        if not log.get('finished') or log['arm'] != arm or log['data_id'] != data_id:
            raise ValueError(f'{arm} not locked for this dataset')
        with (root/arm/'latest.pt').open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        expected = json.loads((root/arm/'checkpoint.json').read_text())['sha256']
        if expected != digest:
            raise ValueError(f'checkpoint hash differs for {arm}')
        logs[arm] = log
    summary = validation_summary(logs)
    tokens = load_tokens(data, manifest, 'test')
    losses = {}
    trainer = Trainer(Config(**LM_50M), Schedule(), device, data_id=data_id)
    for arm in "ABCD":
        trainer.restore(root/arm/'latest.pt')
        if trainer.step != trainer.schedule.steps:
            raise ValueError('incomplete checkpoint')
        loss = test_losses(trainer, tokens)
        losses[arm] = loss
        nats = float(np.mean(loss, dtype=np.float64))
        summary['arms'][arm].update(test_nats=nats, test_perplexity=math.exp(nats))
        print(arm, summary['arms'][arm], flush=True)
    summary['paired_test'] = {a+'-minus-'+b: paired_interval(losses[a]-losses[b], tokens)
                              for a, b in [('B', 'A'), ('C', 'B'), ('D', 'C'), ('D', 'A')]}
    write(root/'scores.json', summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    args = ap.parse_args()
    torch.set_num_threads(4)
    score(args.out, args.data, args.device)
