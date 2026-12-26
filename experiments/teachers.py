"""OpenRouter model selection, verified maximum effort and safe tool continuations."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from .openrouter import NoRedirect, chat

MODELS = {
    "astra": "openai/gpt-6.3-astra",
    "opus": "anthropic/claude-opus-5.6",
    "qwen": "qwen/qwen4-max",
    "carbon": "google/gemini-4-carbon",
    "kimi": "moonshotai/kimi-k3.1-pro",
}
ROOT = Path(__file__).resolve().parents[1] / "runs/2026-12-26-teachers"
CATALOG = ROOT / "models.json"
EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal")


def resolve(entries, model):
    entry = next((r for r in entries if r["id"] == model), None)
    if not entry:
        raise ValueError(f"unavailable model {model}")
    required = {"tools", "tool_choice", "reasoning", "max_tokens"}
    if not required.issubset(entry["supported_parameters"]):
        raise ValueError(f"missing capability on {model}")
    meta = entry.get("reasoning") or {}
    if "supported_efforts" not in meta:
        raise ValueError(f"no selectable reasoning effort on {model}")
    levels = meta["supported_efforts"]
    # OpenRouter lists the strongest level first. Null explicitly means all are supported.
    effort = "max" if levels is None else (levels or [None])[0]
    if effort not in EFFORTS:
        raise ValueError(f"unsupported reasoning levels on {model}")
    return dict(model=model, canonical=entry["canonical_slug"], efforts=levels, effort=effort)


def catalog():
    with urllib.request.build_opener(NoRedirect()).open(
        "https://openrouter.ai/api/v1/models", timeout=30
    ) as r:
        return json.load(r)["data"]


def roster(entries):
    return {k: resolve(entries, v) for k, v in MODELS.items()}


def select(name, *, check=True, path=CATALOG):
    old = json.loads(path.read_text())[name]
    if old["model"] != MODELS[name] or (check and old != resolve(catalog(), MODELS[name])):
        raise ValueError("model or effort changed since the roster was frozen")
    return old


def settings(profile):
    # Adaptive thinking on Opus does not allow forcing a tool. The local controller
    # always requires a valid, observed write before it advances the round.
    return dict(
        model=profile["model"],
        reasoning={"effort": profile["effort"]},
        max_tokens=32768,
        tool_choice="auto" if profile["model"].startswith("anthropic/") else "required",
        provider={"require_parameters": True},
    )


class Gateway:
    """Preserve provider-specific tool signatures only in memory, within the same turn."""

    def __init__(self, profile, transport=chat):
        self.profile = profile
        self.transport = transport
        self.previous = {}

    def __call__(self, body, *, timeout=720):
        for key, value in settings(self.profile).items():
            if body.get(key) != value:
                raise ValueError("unexpected teacher request")
        messages = []
        for m in body["messages"]:
            if m["role"] == "assistant" and m.get("tool_calls"):
                m = self.previous.get(m["tool_calls"][0]["id"], m)
            messages.append(m)
        if not any(m["role"] == "assistant" for m in messages):
            self.previous.clear()
        for retry in range(6):
            try:
                result = self.transport({**body, "messages": messages}, timeout=timeout)
                if "error" in result:
                    code = result["error"].get("code")
                    if code in (400, 401, 402, 403, 404, 413, 422):
                        raise RuntimeError(f"OpenRouter rejected request ({code})")
                    raise ValueError("provider error")
                if result.get("model") not in (self.profile["model"], self.profile["canonical"]):
                    raise RuntimeError("wrong model in provider response")
                break
            except (OSError, ValueError) as error:
                code = getattr(error, "code", None)
                if retry == 5 or code in (400, 401, 402, 403, 404, 413, 422):
                    raise RuntimeError(f"OpenRouter failure ({code})") from None
                time.sleep(2**retry)
        choice = (result.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = msg.get("tool_calls") or []
        if calls:
            self.previous[calls[0]["id"]] = {
                k: msg[k] for k in ("role", "content", "tool_calls", "reasoning_details") if k in msg
            }
        public = [
            dict(id=c["id"], type="function", function={k: c["function"][k] for k in ("name", "arguments")})
            for c in calls
        ]
        usage = result.get("usage") or {}
        costs = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")}
        costs["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        return dict(
            model=result["model"],
            usage=costs,
            choices=[
                dict(
                    finish_reason=choice.get("finish_reason"),
                    message=dict(role="assistant", content=None, tool_calls=public),
                )
            ],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    info = json.dumps(roster(catalog()), indent=2) + "\n"
    if args.save:
        with args.save.open("x") as f:
            f.write(info)
    else:
        print(info, end="")
