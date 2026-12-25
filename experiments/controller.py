"""Answer a remote trainer's request files through a shared experiment directory.

The controller holds the OpenRouter key. Only typed calls and decisions go to the worker.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import agent, agent_v1
from .edits import apply
from .run_lm50 import PAUSES, write
from .tool_rpc import RemoteTools
from .tool_specs import PROTOCOL
from wsp.model import Config, LM_50M, wsp_views
from wsp.trainer import Schedule, Trainer


def read(path):
    return json.loads(path.read_text())


def context(root, arm, step):
    seed = read(root / 'seed.json')
    history = [dict(actions=seed['actions'], rationale=seed['rationale'])]
    for prior in PAUSES:
        if prior >= step:
            break
        decision = read(root / arm / f'response-{prior}.json')
        edit = read(root / arm / f'edit-{prior}.json')
        history.append(dict(step=prior, actions=decision['actions'], rationale=decision['rationale'],
                            before=edit['before'], after=edit['after']))
    return history


def legacy_answer(request, history):
    """Validate against a disposable model without access to the private evaluation stream."""
    decision = None
    failures = []
    for _ in range(2):
        try:
            decision = agent_v1.decide(request, history)
            break
        except (ValueError, KeyError, OSError) as e:
            failures.append(type(e).__name__)
            time.sleep(3)
    if decision is None:
        return dict(actions=[], rationale='No valid response after two attempts.', failed=True, errors=failures)
    if failures:
        decision['errors'] = failures
    mock = Trainer(Config(**LM_50M), Schedule(), 'cpu', data_id='shape-check')
    grads = None
    if request['mode'] == 'full':
        grads = {key: np.zeros(tuple(p.shape), np.float32)
                 for key, p in wsp_views(mock.net, mock.cfg).items()}
    try:
        apply(mock, decision['actions'], grads)
    except (KeyError, ValueError, TypeError, OverflowError, RuntimeError) as e:
        decision.update(rejected_actions=decision['actions'], actions=[], failed=True, reason=type(e).__name__)
    return decision


def answer(root, arm, step, request, *, report_only=False, no_gradients=False):
    mode = "none" if no_gradients else ("full" if arm == "D" else "norms")
    if request["step"] != step or request["mode"] != mode:
        raise ValueError("wrong step or gradient access mode")
    keys = {"step", "mode", "feedback", "matrices", "first_update", "mean_nats", "recent_nats"}
    if not report_only:
        keys.add("protocol")
        if request.get("protocol") != PROTOCOL:
            raise ValueError("worker is using a different coaching protocol")
    elif mode == "full":
        keys.add("gradient_windows")
    if request.keys() != keys:
        raise ValueError("unexpected agent observation fields")
    history = context(root, arm, step)
    if report_only:
        return legacy_answer(request, history)
    trace = root / arm / f"trace-{step}.json"
    if trace.exists():
        # A restart may occur after the decision was logged but before delivery.
        saved = read(trace)
        if "decision" in saved:
            return saved["decision"]
        return dict(actions=[], failed=True, rationale="Interrupted tool session.")
    try:
        return agent.decide(request, history, RemoteTools(root / arm, step), trace_path=trace)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(actions=[], failed=True, rationale=f"Tool session failed ({type(exc).__name__}).")


def serve(root: Path, arm: str, timeout: float, *, report_only=False, no_gradients=False):
    deadline = time.monotonic() + timeout
    for step in PAUSES:
        path = root / arm / f'response-{step}.json'
        if path.exists():
            continue
        request_path = root / arm / f'request-{step}.json'
        while not request_path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f'no request at step {step}')
            time.sleep(3)
        decision = answer(root, arm, step, read(request_path),
                          report_only=report_only, no_gradients=no_gradients)
        write(path, decision)
        print(arm, step, len(decision['actions']), 'actions', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=('C', 'D'))
    parser.add_argument('--timeout', type=float, default=14400)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--report-only', action="store_true", help="original fixed-report protocol")
    options.add_argument('--no-gradients', action="store_true", help="expect no gradient feedback")
    args = parser.parse_args()
    torch.set_num_threads(2)
    serve(args.out, args.arm, args.timeout, report_only=args.report_only, no_gradients=args.no_gradients)
