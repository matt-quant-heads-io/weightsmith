"""Rebuild the development experience, without contacting the teacher or loading final questions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .arc import weight_digest
from .feedback_data import DEV, ROOT, STEPS, fingerprint
from .feedback_loop import MODES, Session, comp, save
from .feedback_replay import locked, rows


def show_round(root, mode, number, dev=DEV):
    """Reconstruct the opening view for a given round including the three development questions."""
    if not 1 <= number <= STEPS:
        raise ValueError("invalid round")
    s = Session(mode, dev)
    folder = root / mode
    header = json.loads((folder / "header.json").read_text())
    history = rows(folder / "ledger.jsonl")
    if number > len(history) + 1:
        raise ValueError("not reached yet")
    if fingerprint(s.order) != header["schedule"]:
        raise ValueError("schedule changed")
    for row in history[: number - 1]:
        result = s.step(dict(base=row["parent"], edits=row["edits"], note=row["note"]))
        if result != row:
            raise ValueError("development replay mismatch")
    return {
        **header["opening"],
        "messages": header["opening"]["messages"] + [dict(role="user", content=comp(s.view()))],
    }


def attribution(order, credits, history):
    """Partition each student-to-student change by whether a question was on screen."""
    # A branch can start at an earlier state. Here the comparison is chronological,
    # so that the step deltas telescope to the total gain on the development set.
    n = len(order)
    if n % 3 or len(history) * 3 < n:
        raise ValueError("need complete passes in triples")
    v = np.array(credits, dtype=np.float64)
    if v.shape != (len(history) + 1, n):
        raise ValueError("mismatched credit trajectories")
    first = []
    immediately_after = []
    per_step = []
    for k in range(len(history)):
        ids = [order[(3 * k + j) % n] for j in range(3)]
        if 3 * k < n:
            first.extend(v[k, ids])
            immediately_after.extend(v[k + 1, ids])
        delta = v[k + 1] - v[k]
        here = delta[ids].sum()
        elsewhere = delta.sum() - here
        per_step.append(
            dict(
                round=k + 1,
                shown_credit=float(here),
                other_credit=float(elsewhere),
                touched_elsewhere=int(np.count_nonzero(delta) - np.count_nonzero(delta[ids])),
            )
        )
    change = float((v[-1] - v[0]).mean() * 100)
    shown = float(sum(p["shown_credit"] for p in per_step) * 100 / n)
    return dict(
        initial=float(v[0].mean()),
        first_scheduled_before=float(np.mean(first)),
        first_scheduled_after=float(np.mean(immediately_after)),
        final=float(v[-1].mean()),
        total_gain_pp=change,
        on_screen_gain_pp=shown,
        other_gain_pp=change - shown,
        steps=per_step,
    )


def audit(root, mode, dev=DEV):
    _, history, header = locked(root, mode)
    s = Session(mode, dev)
    if weight_digest(s.t) != header["weights"] or fingerprint(s.order) != header["schedule"]:
        raise ValueError("unmatched start")
    edits = Counter()
    changes = []
    for row in history:
        j = row["round"]
        result = s.step(dict(base=row["parent"], edits=row["edits"], note=row["note"]))
        if result != row:
            raise ValueError("mismatch in round " + str(j))
        previous = s.programs[-2]
        current = s.programs[-1]
        edits["branches"] += int(row["parent"] != j - 1)
        totals = Counter()
        for slot in row["changed"]:
            if slot not in previous:
                totals["added"] += 1
            elif slot not in current:
                totals["removed"] += 1
            else:
                totals["revised"] += 1
        edits.update(totals)
        changes.append(dict(round=j, **totals))
    log = rows(root / mode / "usage.jsonl")
    calls = Counter(x["tool"] or "no_tool" for x in log)
    layers = Counter(r["layer"] for r in s.programs[-1].values())
    matrices = {k: int(v.count_nonzero()) for k, v in s.w.items() if v.count_nonzero()}
    totals = {
        k: sum(x[k] or 0 for x in log) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
    }
    return dict(
        changes=edits,
        distinct=len(s.fingerprints) - 1,
        rounds_with_revision=sum("revised" in c for c in changes),
        layers=layers,
        slot_count=len(s.programs[-1]),
        negative=sum(r["strength"] < 0 for r in s.programs[-1].values()),
        conditional=sum(any(r.get(k) for k in ("send", "read", "mod")) for r in s.programs[-1].values()),
        affected_tokens=int(s.w["emb"][:, :504].ne(0).any(1).sum()),
        matrices=matrices,
        calls=calls,
        usage=totals,
        timing=attribution(s.order, s.credits, history),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dev", type=Path, default=DEV)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm", choices=MODES, required=True)
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = (
        show_round(args.root, args.arm, args.round, args.dev)
        if args.round
        else audit(args.root, args.arm, args.dev)
    )
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        save(args.out, data)
    else:
        if args.round:
            data["messages"][-1]["content"] = json.loads(data["messages"][-1]["content"])
        print(json.dumps(data, indent=2, ensure_ascii=False))
