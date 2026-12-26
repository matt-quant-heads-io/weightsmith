"""One max-effort programmer, same LM50 curriculum and no outcome feedback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .feedback_loop import request, run, save
from .feedback_replay import rows
from .induction import digest
from .repeat_program import ReplicationSession
from .teacher_train import ROUNDS
from .teachers import CATALOG, MODELS, ROOT, Gateway, select, settings

SINGLE = "\nReturn exactly one tool call per response, even for reads. At most two reads per round before writing. Never combine multiple calls in one response. You must make exactly one circuit edit in each patch."


class TeacherSession(ReplicationSession):
    def __init__(self):
        super().__init__("control")
        patch = self.specs["wsp_patch"]
        patch["description"] = patch["description"].replace(" Optional base round to branch.", "")
        fields = patch["parameters"]["properties"]
        del fields["base"]
        fields["edits"]["maxItems"] = 1
        self.specs["wsp_recall"]["parameters"]["properties"]["rounds"]["items"]["maximum"] = ROUNDS

    def view(self):
        return {**super().view(), "remaining": ROUNDS - len(self.history)}


def instructions(text):
    return (
        text.replace("200 rounds", "50 rounds")
        .replace("round 200", "round 50")
        .replace(
            "The same development rows cycle every 190 rounds.",
            "You see 150 of them, three different labeled questions per round.",
        )
        .replace("Typically add ONE strong circuit per round.", "Make ONE circuit edit per round.")
        .replace("unless base is set to a past\nround to branch", "without branching")
        + SINGLE
    )


def make_request(profile):
    def build(mode, messages, specs, force=False):
        if mode != "control":
            raise ValueError("the comparison excludes outcome feedback")
        body = request(mode, messages, specs, force)
        body.pop("parallel_tool_calls")
        body.pop("temperature")
        body.update(settings(profile))
        # The opening is reused by the shared controller for subsequent user turns.
        if len(messages) == 1:
            body["messages"] = [dict(role="system", content=instructions(messages[0]["content"]))]
        return body

    return build


def study(profile):
    return dict(profile=profile, experiment=digest(ROOT / "arc-plan.md"), roster=digest(CATALOG))


def notice(profile):
    limit = settings(profile)["max_tokens"]
    return (
        f"Your hard response ceiling is {limit:,} tokens per API call. This includes reasoning and the final tool call. "
        "If you reach it, the call is discarded and no edit is applied. Finish comfortably below the ceiling. "
        "Reserve at least 1,000 tokens for the tool call. The public note has a separate hard limit of 210 characters. "
        "Aim for a single sentence under 100 characters. The circuit name must be at most 64 characters."
    )


def with_notice(gateway, text):
    """Add the budget to the actual outgoing system prompt, including simplified retry requests."""

    def complete(body):
        first, *rest = body["messages"]
        if first["role"] != "system":
            raise ValueError("missing system message")
        messages = [dict(first, content=first["content"] + "\n" + text), *rest]
        return gateway(dict(body, messages=messages))

    return complete


def limit_notice(profile, folder, usage=None):
    path = folder / "limit_notice.json"
    if not path.exists():
        return None
    config = json.loads(path.read_text())
    if config["model"] != profile["model"] or config["text"] != notice(profile):
        raise ValueError("budget notice mismatch")
    if usage is not None:
        first = config["first_call"]
        if not 1 <= first <= len(usage) or usage[first - 1]["step"] != config["first_step"]:
            raise ValueError("budget notice start does not match the call log")
    return config


def completion_for(profile, folder, show_limits=False, transport=None):
    gateway = Gateway(profile) if transport is None else Gateway(profile, transport)
    path = folder / "limit_notice.json"
    if show_limits and not path.exists():
        folder.mkdir(parents=True, exist_ok=True)

        def count(stem):
            file = folder / (stem + ".jsonl")
            return len(rows(file)) if file.exists() else 0

        save(
            path,
            dict(
                first_step=count("ledger") + 1,
                first_call=count("usage") + 1,
                model=profile["model"],
                text=notice(profile),
            ),
        )
    config = limit_notice(profile, folder)
    return with_notice(gateway, config["text"]) if config else gateway


def program(name, root, *, show_limits=False):
    profile = select(name)
    folder = root / name / "control"
    if (folder / "lock.json").exists():
        raise FileExistsError("already frozen")
    run(
        TeacherSession(),
        folder,
        limit=ROUNDS,
        total_steps=ROUNDS,
        completion=completion_for(profile, folder, show_limits),
        make_request=make_request(profile),
        study=study(profile),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("teacher", choices=MODELS)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument(
        "--show-limits",
        action="store_true",
        help="Tell the teacher its token and field limits on each call, including repairs",
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    program(args.teacher, args.root, show_limits=args.show_limits)
