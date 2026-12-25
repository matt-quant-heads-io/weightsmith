"""Run the interactive LM50 seed and one coaching pause on a trusted CPU host."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import torch

from wsp.gradients import Gradients
from wsp.model import Config, LM_50M
from wsp.trainer import Schedule, Trainer
from .agent import seed_session
from .controller import answer, read
from .edits import apply
from .export_prompts import export
from .run_lm50 import Segment, intervention, load_tokens, write
from .tools_lm50 import load_tokenizer


def demo(data, root, no_gradients=False):
    """Exercise both sides of the worker protocol without reading either private split."""
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    seed_session(data, root / "seed.json")
    manifest = read(data / "manifest.json")
    tokenizer = load_tokenizer(data, manifest)
    train, feedback = (load_tokens(data, manifest, s) for s in ("train", "feedback"))
    data_id = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
    trainer = Trainer(Config(**LM_50M), Schedule(), "cpu", data_id=data_id)
    seed = read(root / "seed.json")
    apply(trainer, seed["actions"])
    arm = root / "D"
    arm.mkdir()
    segment = Segment(trainer, arm / "g-1", 1, not no_gradients)
    print("Running one student update on the CPU", flush=True)
    loss = trainer.update(train, segment.observe)
    log = dict(train=[dict(step=1, nats=loss)], interventions=[])
    report = segment.report(trainer, log)
    snapshot = None if no_gradients else Gradients(arm / "g-1", 0, trainer.cfg)
    mode = "none" if no_gradients else "full"
    print("Scoring the full feedback split and opening the coaching session", flush=True)
    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(intervention, arm, trainer, feedback, report, snapshot, mode,
                             interactive=(tokenizer, train, log))
        while not (arm / "request-1.json").exists():
            if worker.done():
                worker.result()
                raise RuntimeError("worker ended before opening a pause")
            time.sleep(0.1)
        try:
            decision = answer(root, "D", 1, read(arm / "request-1.json"), no_gradients=no_gradients)
            write(arm / "response-1.json", decision)
        finally:
            if not (arm / "response-1.json").exists():
                write(arm / "response-1.json", dict(actions=[], failed=True))
        result = worker.result()
    export(root)
    if decision.get("failed"):
        raise RuntimeError(decision["rationale"])
    print("Full feedback NLL", result["before"], "to", result["after"])
    print("See", root / "prompts.md")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-gradients", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    demo(args.data, args.out, args.no_gradients)
