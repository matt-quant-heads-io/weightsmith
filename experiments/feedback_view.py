"""Build an offline comparison of the two histories using recorded weights and measurements."""

import argparse
import json
from pathlib import Path

from .feedback_data import ROOT
from .feedback_loop import MODES
from .feedback_replay import locked, sequence
from .science_circuits import build, initialize, pieces, signal, transition


def frames(tok, w, log):
    programs = sequence(tok, log)
    result = []
    for i, r in enumerate(log, 1):
        last, p = programs[i - 1], programs[i]
        transition(w, tok, last, p)
        slots = []
        for k in r["slots"]:
            if k not in p:
                slots.append(dict(id=k, name=last[k]["name"], removed=True))
                continue
            v = p[k]

            def words(side, v=v):
                text = v[side]
                if text == "*":
                    return []
                return [dict(token=x, row=pieces(tok, x)[0]) for x in text.split()]

            col = 504 + v["send"] - 1 if v.get("send") else 511
            outs = w[f"L{v['layer']}.w2"]
            slots.append(
                dict(
                    id=k,
                    name=v["name"],
                    layer=v["layer"],
                    q=words("q"),
                    a=words("a"),
                    strength=v["strength"],
                    qcol=signal(k, "q"),
                    acol=signal(k, "a"),
                    to=col,
                    value=float(outs[k - 1, col]),
                    revision=k in last,
                    mod=v.get("mod"),
                    read=v.get("read"),
                )
            )
        result.append(
            dict(
                round=i,
                slots=slots,
                note=r["note"],
                accuracy=r["accuracy"],
                strict=r["strict_correct"] / 570,
                loss=r["nats"],
                delta=r["delta_pp"],
                ties=r["ties"],
                wins=r["wins"],
                regressions=r["regressions"],
                parent=r["parent"],
                digest=r["weights"][:12],
            )
        )
    transition(w, tok, programs[-1], {})
    return result


def compact_results(scores):
    out = []
    for name, split in scores["splits"].items():
        m = split["metrics"]
        pair = split["paired"]["feedback-control"]
        out.append(
            dict(
                name=name,
                n=m["control"]["n"],
                feedback=m["feedback"]["accuracy"],
                control=m["control"]["accuracy"],
                feedback_strict=m["feedback"]["strict_correct"] / m["feedback"]["n"],
                control_strict=m["control"]["strict_correct"] / m["control"]["n"],
                previous=m["previous"]["accuracy"],
                gap=pair["difference"],
                interval=pair["interval"],
            )
        )
    return out


def render(logs, test, training=None, audits=None):
    t, tok = build()
    w = initialize(t)
    data = {arm: frames(tok, w, log) for arm, log in logs.items()}
    data["test"] = compact_results(test) if test else []
    data["steps"] = min(map(len, logs.values()))
    if training:
        for x in data["test"]:
            groups = training["groups"][x["name"]]
            x["training"] = {
                arm: dict(accuracy=m["accuracy"], values=m["per_seed"]) for arm, m in groups.items()
            }
    if audits:
        for arm, audit in audits.items():
            for r, attribution in zip(data[arm], audit["timing"]["steps"], strict=True):
                r["shown"] = attribution["shown_credit"]
                r["other"] = attribution["other_credit"]
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    return Path(__file__).with_name("feedback_view.html").read_text().replace("__SESSION__", payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    history = {mode: locked(args.root, mode)[1] for mode in MODES}
    training = json.loads((args.root / "training.json").read_text())
    audits = {arm: json.loads((args.root / arm / "audit.json").read_text()) for arm in MODES}
    text = render(history, json.loads((args.root / "results.json").read_text()), training, audits)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(text)
