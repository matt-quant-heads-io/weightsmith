"""Run the frozen Kimi ARC program on a question, offline on CPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .arc import SEED, Questions, rank
from .induction import digest
from .qa_flow import trace
from .score_arc import DEFAULT, checkpoint
from .tools_lm50 import load_tokenizer

QUESTION = "Which source gives Earth most of its light and heat?"
OPTIONS = ["the sun", "the soil", "a muscle", "a magnet"]


def evaluate(trainer, tok, question, options, trace_layer=None):
    row = dict(question=question, answers=options, gold=None)
    q = Questions(tok, [row])
    scores = rank(trainer, q)[0]
    winners = [i for i, s in enumerate(scores) if s == max(scores)]
    result = dict(
        question=question, options=list(options), scores=scores, winners=[options[i] for i in winners]
    )
    if trace_layer is not None:
        result["first_winner_trace"] = trace(trainer, q.sequences[winners[0]], trace_layer)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("choices", nargs="*")
    parser.add_argument(
        "--trial", type=int, choices=range(1, 9), default=8, help="Replay this many linked edits."
    )
    parser.add_argument(
        "--trace", type=int, choices=range(12), help="Inspect a block on the first winning option."
    )
    parser.add_argument("--save", type=Path, help="Save the full student state on CPU.")
    args = parser.parse_args()
    if args.question is not None and len(args.choices) < 2:
        parser.error("supply a question and at least two choices, or omit both for the built-in example")
    torch.set_num_threads(3)
    data = DEFAULT.parent
    tok = load_tokenizer(data, json.loads((data / "manifest.json").read_text()))
    locked = json.loads(DEFAULT.read_text())
    # The published session is a linear chain. A new session can branch, so this
    # replay intentionally uses only the bundled decision.
    locked["recipe"] = locked["recipe"][: args.trial]
    student, meta = checkpoint(data, locked, "selected", "cpu")
    result = evaluate(student, tok, args.question or QUESTION, args.choices or OPTIONS, args.trace)
    print(json.dumps(dict(trial=args.trial, **result), indent=2, ensure_ascii=False))
    if args.save:
        args.save.parent.mkdir(exist_ok=True, parents=True)
        torch.save(
            dict(
                net=student.net.state_dict(),
                seed=SEED,
                config=asdict(student.cfg),
                decision_sha256=digest(DEFAULT),
                trial=args.trial,
                weights=meta["weights"],
            ),
            args.save,
        )


if __name__ == "__main__":
    main()
