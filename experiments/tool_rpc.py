"""Ordered tool calls over the same private shared directory as the trainer's pause files."""

import json
from pathlib import Path
import time

from .run_lm50 import write
from .tool_specs import MAX_CALLS


class RemoteTools:
    """Controller side. File names are controlled by the pause and counter, never by the agent."""

    def __init__(self, root: Path, step: int, timeout=90):
        self.root, self.step, self.timeout = root, step, timeout
        self.count = 0

    def __call__(self, name, params):
        self.count += 1
        if self.count > MAX_CALLS:
            raise ValueError("tool budget exhausted")
        stem = f"tool-{self.step}-{self.count}"
        call = self.root / f"{stem}-call.json"
        result = self.root / f"{stem}-result.json"
        if call.exists() or result.exists():
            raise FileExistsError("refusing to reuse a previous tool exchange")
        write(call, dict(name=name, args=params))
        deadline = time.monotonic() + self.timeout
        while not result.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("no tool result from worker")
            time.sleep(0.1)
        return json.loads(result.read_text())


def service(root, step, lab, deadline):
    """Worker side. Only calls matching the next sequence number will run."""
    i = 1
    while not (root / f"response-{step}.json").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"agent timed out at update {step}")
        stem = f"tool-{step}-{i}"
        call = root / f"{stem}-call.json"
        if i > MAX_CALLS or not call.exists():
            time.sleep(0.1)
            continue
        try:
            msg = json.loads(call.read_text())
            result = lab.call(msg["name"], msg["args"])
        except (KeyError, TypeError, ValueError):
            result = {"error": "malformed tool call"}
        write(root / f"{stem}-result.json", result)
        i += 1
