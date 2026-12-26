"""Verify maximum-effort teacher sessions, freeze models, and score reserved questions locally."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from jsonschema import Draft7Validator

from .arc import Questions, records
from .feedback_data import DEV
from .feedback_data import ROOT as ORIGINAL
from .feedback_loop import rounded
from .feedback_replay import locked, rows
from .qa_train import save, sha
from .repeat_arc import check_training, evaluation, locks, train_packet, write_table
from .repeat_train import PAIRS, read
from .science_circuits import build
from .score_arc import bootstrap
from .score_feedback import credits
from .score_qa_train import stats
from .teacher_program import TeacherSession, instructions, limit_notice, study
from .teacher_train import ARMS, ROUNDS, learning_rate, schedule
from .teachers import MODELS, ROOT, select, settings

NAMES = dict(zip(PAIRS, MODELS, strict=True))


def check_session(programs, name):
    """Require the same curriculum and real model, at the correct effort, in every history."""
    root = programs / name
    profile = select(name, check=False)
    lock, history, header = locked(root, "control", total_steps=ROUNDS)
    ref = read(ORIGINAL / "control/header.json")
    for key in ("initial", "weights", "plan", "splits", "schedule"):
        if header[key] != ref[key]:
            raise ValueError("wrong initial conditions")
    req = header["opening"]
    if header["study"] != study(profile) or any(req.get(k) != v for k, v in settings(profile).items()):
        raise ValueError("wrong profile or study")
    expected_prompt = instructions(ref["opening"]["messages"][0]["content"])
    if req["messages"] != [dict(role="system", content=expected_prompt)]:
        raise ValueError("changed programming instructions")
    seen = rows(root / "control/usage.jsonl")
    if any(x["model"] not in (profile["model"], profile["canonical"]) for x in seen):
        raise ValueError("mismatched provider model")
    steps = [x["step"] for x in seen]
    if set(steps) != set(range(1, ROUNDS + 1)) or steps != sorted(steps):
        raise ValueError("missing call records")
    limit_notice(profile, root / "control", seen)
    for j, row in enumerate(history, 1):
        if row["round"] != j or row["parent"] != j - 1 or len(row["edits"]) != 1 or len(row["changed"]) != 1:
            raise ValueError("each step must change one circuit")
    return lock, history, header, seen


def sources(programs):
    result = {}
    for seed, name in NAMES.items():
        lock, _, _, _ = check_session(programs, name)
        p = programs / name / "control"
        result[str(seed)] = dict(
            teacher=name, weights=lock["weights"], decision=sha(p / "lock.json"), calls=sha(p / "usage.jsonl")
        )
        if (p / "limit_notice.json").exists():
            result[str(seed)]["limit_notice"] = sha(p / "limit_notice.json")
    return result


def replay(programs, name):
    lock, history, header, _ = check_session(programs, name)
    session = TeacherSession()
    if header["opening"]["tools"] != [
        dict(type="function", function=spec) for spec in session.specs.values()
    ]:
        raise ValueError("wrong tools")
    validator = Draft7Validator(session.specs["wsp_patch"]["parameters"])
    for row in history:
        args = dict(edits=row["edits"], note=row["note"])
        validator.validate(args)
        if session.step(args) != row:
            raise ValueError("development replay mismatch")
    if {str(k): v for k, v in session.programs[-1].items()} != lock["program"]:
        raise ValueError("wrong terminal program")
    return session


def prepare(programs, data):
    data.mkdir(exist_ok=True, parents=True)
    src = sources(programs)
    save(data / "sources.json", src)
    for seed, name in NAMES.items():
        s = replay(programs, name)
        if seed == PAIRS[0]:
            save(data / "train.json", train_packet(s.q))
        np.savez_compressed(
            data / f"program-{seed}.npz", **{k: v.detach().numpy() for k, v in s.t.net.state_dict().items()}
        )
        print("verified", name, len(s.history), flush=True)
        del s


def sealed(programs, data, out):
    if sources(programs) != read(data / "sources.json"):
        raise ValueError("source mismatch")
    frozen = locks(data, out, arms=ARMS)
    _, tok = build()
    packet, qs = evaluation(frozen, tok)
    dev = Questions(tok, records(DEV, "validation"))
    if train_packet(dev) != read(data / "train.json"):
        raise ValueError("training inputs differ")
    return packet, qs, dev, tok


def profile_stats(programs, name):
    lock, history, _, usage = check_session(programs, name)
    profile = select(name, check=False)
    return dict(
        profile=profile,
        limit_notice=limit_notice(profile, programs / name / "control", usage),
        calls=len(usage),
        tools=Counter((r["tool"] or "no_tool") for r in usage),
        slots=len(lock["program"]),
        revised=sum(any("slot" in e and e["slot"] != 0 for e in r["edits"]) for r in history),
        seconds=sum(r["seconds"] for r in usage),
        usage={
            k: sum(x.get(k) or 0 for x in usage)
            for k in ("cost", "prompt_tokens", "completion_tokens", "reasoning_tokens")
        },
    )


def compare(points):
    """Bootstrap paired questions. Never pool different teachers as if they were seeds."""
    comparisons = {}
    for split, values in points.items():
        results = {}
        for kind, control in (("program", "matched"), ("hybrid3", "restart3"), ("hybrid16", "restart16")):
            controls = np.stack([values[f"{control}-{seed}"] for seed in PAIRS])
            mean_control = controls.mean(axis=0)
            summary = dict(
                control=control,
                mean=float(mean_control.mean()),
                sd=float(controls.mean(axis=1).std(ddof=1)),
                teachers={},
            )
            for name in MODELS:
                x = values[f"{kind}-{name}"]
                paired = dict(accuracy=float(x.mean()), vs_control=bootstrap(x - mean_control))
                if name != "kimi":
                    paired["vs_kimi"] = bootstrap(x - values[f"{kind}-kimi"])
                if kind != "program":
                    paired["vs_before_training"] = bootstrap(x - values[f"program-{name}"])
                summary["teachers"][name] = paired
            results[kind] = summary
        comparisons[split] = results
    return comparisons


def score(programs, data, out, dest):
    packet, qs, dev, tok = sealed(programs, data, out)
    if packet != read(data / "test.json"):
        raise ValueError("different evaluation inputs")
    train = read(data / "train.json")
    idx = train["order"]
    groups = {"seen": idx[: 3 * ROUNDS], "unseen_dev": idx[3 * ROUNDS :]}
    questions = {k: Questions(tok, [dev.rows[i] for i in indices]) for k, indices in groups.items()}
    questions.update(qs)
    details = {}
    points = {k: {} for k in questions}
    log = []
    for seed, name in NAMES.items():
        folder = out / str(seed)
        lock = read(folder / "locked.json")
        pred = read(folder / "predictions.json")
        if (
            pred["locks"] != packet["locks"]
            or pred["test"] != sha(data / "test.json")
            or set(pred["scores"]) != set(ARMS)
        ):
            raise ValueError("wrong evaluation")
        training = {arm: read(folder / f"{arm}.json") for arm in ARMS}
        for arm, r in training.items():
            check_training(
                arm,
                seed,
                training,
                train,
                lock,
                make_batches=schedule,
                lr_at=learning_rate,
                initial_arm="matched",
            )
            label = f"{arm}-{name}" if arm.startswith(("program", "hybrid")) else f"{arm}-{seed}"
            metrics = {}
            for split, q in questions.items():
                vals = (
                    [r["development"][i] for i in groups[split]]
                    if split in groups
                    else pred["scores"][arm][split]
                )
                metrics[split] = stats(q, vals)
                points[split][label] = credits(q, rounded(vals))
            details[label] = dict(
                **{k: v for k, v in r.items() if k not in ("log", "development")}, metrics=metrics
            )
            for step, lr, nats, norm in r["log"]:
                log.append(dict(model=label, step=step, lr=lr, nats=nats, grad_norm=norm))
        print("checked", name, flush=True)
    items = []
    for split, q in questions.items():
        for j, row in enumerate(q.rows):
            index = groups[split][j] if split in groups else row["index"]
            items.append(dict(split=split, index=index, **{k: float(v[j]) for k, v in points[split].items()}))
    dest.mkdir(exist_ok=True, parents=True)
    write_table(dest / "credits.csv", items)
    write_table(dest / "steps.csv", log)
    result = dict(
        sources=sources(programs),
        test=sha(data / "test.json"),
        locks=packet["locks"],
        teachers={k: profile_stats(programs, k) for k in MODELS},
        models=details,
        metrics=compare(points),
        steps=sha(dest / "steps.csv"),
        credits=sha(dest / "credits.csv"),
    )
    (dest / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "seal", "score"))
    cli.add_argument("--programs", type=Path, default=ROOT / "arc")
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--dest", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    out = args.out or args.data
    if args.phase == "prepare":
        prepare(args.programs, args.data)
    if args.phase == "seal":
        packet, _, _, _ = sealed(args.programs, args.data, out)
        save(args.data / "test.json", packet)
    if args.phase == "score":
        results = score(args.programs, args.data, out, args.dest or out / "report")
        for k, v in results["metrics"]["easy"].items():
            print(k, {t: round(100 * m["accuracy"], 2) for t, m in v["teachers"].items()})
