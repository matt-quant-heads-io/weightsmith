"""Run one matched arm of the token-efficiency experiment on a single GPU."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiments.edits import apply
from wsp import gradients
from wsp.model import Config, LM_50M, wsp_views
from wsp.trainer import Schedule, Trainer

PAUSES = (250, 500, 1000, 2000, 3000)


def write(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False) + "\n")
    os.replace(tmp, path)


def load_tokens(root, manifest, split):
    info = manifest["splits"][split]
    stream = np.memmap(root / f"{split}.bin", mode="r", dtype="<u2")
    if len(stream) != info["tokens"] or hashlib.sha256(stream).hexdigest() != info["sha256"]:
        raise ValueError(f"manifest mismatch in {split}")
    return stream


def intervention(root, trainer, feedback, observation, snapshot, mode, *, interactive=None):
    """Pause the optimizer, service bounded tool requests, then commit one program or pass."""
    step = trainer.step
    obs = dict(observation, step=step, mode=mode, feedback=trainer.evaluate(feedback))
    if mode == "none":
        obs["matrices"] = {key: values[1:] for key, values in obs["matrices"].items()}
    if interactive is not None:
        from .tool_rpc import service
        from .tool_specs import PROTOCOL
        from .tools_lm50 import LiveTools
        obs["protocol"] = PROTOCOL
        tok, train, log = interactive
        curve = log["interventions"] + [dict(step=step, before=obs["feedback"])]
        lab = LiveTools(trainer, tok, train, feedback, mode=mode, snapshot=snapshot,
                        train_curve=log["train"], feedback_curve=curve)
    elif snapshot is not None:
        # Legacy comparison supplied small automatic gradient windows.
        obs['gradient_windows'] = {key: snapshot[key][:2, :4].tolist() for key in snapshot}
        snapshot.read.clear()  # Track program reads separately from the automatic windows.
    write(root / f"request-{step}.json", obs)
    path = root / f"response-{step}.json"
    deadline = time.monotonic() + 1200
    print(f"Waiting for agent at {step}", flush=True)
    if interactive is not None:
        service(root, step, lab, deadline)
    else:
        while not path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"agent timed out at update {step}")
            time.sleep(2)
    decision = json.loads(path.read_text())
    if interactive is not None:
        if decision["actions"] and decision["actions"] != lab.actions:
            raise ValueError("only a measured, currently staged program can be committed")
        del lab
    tool_reads = []
    if snapshot is not None:
        tool_reads = sorted(snapshot.read)
        snapshot.read.clear()
    changes = apply(trainer, decision["actions"], snapshot)
    after = trainer.evaluate(feedback) if changes else obs["feedback"]
    result = dict(step=step, before=obs["feedback"], after=after, changes=changes,
                  gradient_reads=sorted(snapshot.read) if snapshot is not None else [],
                  tool_gradient_reads=tool_reads, failed=decision.get("failed", False))
    write(root / f"edit-{step}.json", result)
    return result


class Segment:
    def __init__(self, trainer, directory, stop, capture):
        self.dir, self.stop, self.capture = directory, stop, capture
        self.origin = {k: v.clone() for k, v in wsp_views(trainer.net, trainer.cfg).items()}
        self.norms = torch.zeros(len(self.origin), device=trainer.device)
        self.n = 0

    def observe(self, step, views):
        self.norms += torch.stack([g.norm() for g in views.values()]).square()
        self.n += 1
        if step + 1 == self.stop and self.capture:
            gradients.capture(self.dir, step, views)

    def report(self, trainer, log):
        stats = {}
        rms = (self.norms / self.n).sqrt().tolist()
        current = wsp_views(trainer.net, trainer.cfg)
        for i, (k, v) in enumerate(current.items()):
            stats[k] = [rms[i], v.norm().item(), (v-self.origin[k]).norm().item()]
        losses = [x["nats"] for x in log["train"][-self.n:]]
        return dict(matrices=stats, first_update=trainer.step-self.n+1, mean_nats=np.mean(losses).item(),
                    recent_nats=losses[-20:])


def run(args):
    arm = args.arm
    root = args.out / arm
    root.mkdir(parents=True, exist_ok=False)
    cfg = Config(**LM_50M)
    schedule = Schedule()
    manifest = json.loads((args.data / "manifest.json").read_text())
    if (manifest['vocab_size'], manifest['bos'], manifest['eos'], manifest['dtype']) != (cfg.vocab_size, 0, 1, "<u2"):
        raise ValueError("incorrect tokenizer")
    streams = {k: load_tokens(args.data, manifest, k) for k in ("train", "feedback", "validation")}
    train, feedback, validation = streams["train"], streams["feedback"], streams["validation"]
    data_id = hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest()
    trainer = Trainer(cfg, schedule, args.device, data_id=data_id)
    start = time.monotonic()
    log = dict(arm=arm, data_id=data_id, seed=schedule.seed, train=[], validation=[], interventions=[])
    coached = arm in ("C", "D")
    mode = "none" if args.no_gradients else ("full" if arm == "D" else "norms")
    interactive = None
    if coached and not args.report_only:
        from .tools_lm50 import load_tokenizer
        interactive = (load_tokenizer(args.data, manifest), train, log)
    if coached:
        fork = args.out / "B"
        trainer.restore(fork / "fork.pt")
        prior = json.loads((fork / "fork-log.json").read_text())
        log.update(train=prior["train"], validation=prior["validation"], seed_program=prior["seed_program"])
        info = json.loads((fork / "fork-report.json").read_text())
        first = PAUSES[0]
        g = gradients.Gradients(fork / f"g-{first}", first-1, cfg) if mode == "full" else None
        log["interventions"].append(intervention(root, trainer, feedback, info, g, mode, interactive=interactive))
    elif arm == "B":
        program = json.loads((args.out / "seed.json").read_text())
        log["seed_program"] = program
        apply(trainer, program["actions"])
    print("START", arm, trainer.step, sum(p.numel() for p in trainer.net.parameters()), flush=True)

    def record_validation():
        score = trainer.evaluate(validation)
        if not math.isfinite(score):
            raise FloatingPointError("nonfinite validation loss")
        item = dict(step=trainer.step, nats=score, tokens=trainer.step * trainer.tokens_per_step,
                    elapsed=time.monotonic()-start)
        log["validation"].append(item)
        write(root / "log.json", log)
        print(arm, json.dumps(item), flush=True)

    if not trainer.step:
        record_validation()
    for stop in (*PAUSES, schedule.steps):
        if stop <= trainer.step:
            continue
        tracking = (coached and stop in PAUSES) or (arm == "B" and stop == PAUSES[0])
        gpath = root / f"g-{stop}"
        seg = Segment(trainer, gpath, stop, arm == "B" or mode == "full") if tracking else None
        while trainer.step < stop:
            nats = trainer.update(train, seg.observe if seg else None)
            log["train"].append(dict(step=trainer.step, nats=nats))
            if trainer.step % 100 == 0:
                record_validation()
            if trainer.step % 500 == 0:
                trainer.save(root / "latest.pt")
        if seg is None:
            continue
        info = seg.report(trainer, log)
        if arm == "B":
            trainer.save(root / "fork.pt")
            write(root / "fork-log.json", log)
            write(root / "fork-report.json", info)
        else:
            g = gradients.Gradients(gpath, stop-1, cfg) if mode == "full" else None
            log["interventions"].append(intervention(root, trainer, feedback, info, g, mode, interactive=interactive))
    final = root / "latest.pt"
    if trainer.step % 500:
        trainer.save(final)
    with final.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    write(root / "checkpoint.json", dict(size=final.stat().st_size, sha256=digest))
    log["finished"] = True
    write(root / "log.json", log)
    print("FINISHED", arm, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices="ABCD", required=True)
    parser.add_argument("--report-only", action="store_true", help="replay the original fixed-report protocol")
    parser.add_argument("--no-gradients", action="store_true", help="hide gradient norms and tensors from the coach")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.no_gradients and (args.report_only or args.arm not in "CD"):
        parser.error("--no-gradients applies to interactive C and D")
    run(args)
