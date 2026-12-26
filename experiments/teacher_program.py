"""One max-effort programmer, same LM50 curriculum and no outcome feedback."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .feedback_loop import request, run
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


def program(name, root):
    profile = select(name)
    folder = root / name / "control"
    if (folder / "lock.json").exists():
        raise FileExistsError("already frozen")
    run(
        TeacherSession(),
        folder,
        limit=ROUNDS,
        total_steps=ROUNDS,
        completion=Gateway(profile),
        make_request=make_request(profile),
        study=study(profile),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("teacher", choices=MODELS)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    program(args.teacher, args.root)
