"""Export the exact message strings built from the saved agent observations, offline."""

import argparse
import json
import time
from pathlib import Path

from .agent_v1 import SYSTEM, SEED, PAUSE, GRADS, request_body
from .controller import context, read
from .run_lm50 import PAUSES


def export_trace(path, dest, name):
    """Make provider messages and tool results readable without unescaping JSON by hand."""
    trace = read(path)
    initial = {k: trace[k] for k in ("model", "temperature", "max_tokens", "reasoning", "tools", "tool_choice")}
    initial["messages"] = trace["messages"][:2]
    (dest / f"{name}.json").write_text(json.dumps(initial, indent=2, ensure_ascii=False))
    sections = []
    for message in trace["messages"]:
        role = message["role"].upper()
        if role == "ASSISTANT":
            for call in message["tool_calls"]:
                function = call["function"]
                sections.append(f"CALL {call['id']}   {function['name']}\n{function['arguments']}")
        elif role == "TOOL":
            content = json.dumps(json.loads(message["content"]), ensure_ascii=False, indent=2)
            sections.append(f"RESULT {message['tool_call_id']}\n{content}")
        else:
            sections.append(role + "\n\n" + message["content"])
    (dest / f"{name}.txt").write_text("\n\n".join(sections))
    return trace


def export_interactive(root):
    dest = root / "prompts"
    dest.mkdir(exist_ok=True)
    seed = export_trace(root / "seed.trace.json", dest, "seed")
    body = ["# Kimi's WeightSmith session", "",
            "The messages below come from the recorded OpenRouter session. Each turn adds Kimi's public "
            "function calls and the corresponding tool results to its context. The first request includes "
            "the full tool schemas. Credentials and private reasoning are excluded.", "",
            "## System message", "", seed["messages"][0]["content"], "",
            "## Initialization request", "", seed["messages"][1]["content"], "",
            "## Recorded sessions", "",
            "| Session | Turns | Calls | First request | Messages and results |",
            "|---|---:|---:|---|---|"]
    sessions = [("seed", seed)]
    paths = sorted(root.glob("[CD]/trace-*.json"), key=lambda p: (int(p.stem.split("-")[1]), p.parent.name))
    for path in paths:
        name = path.parent.name + "-" + path.stem.split("-")[1]
        sessions.append((name, export_trace(path, dest, name)))
    for name, trace in sessions:
        decision = trace.get("decision", {})
        body.append(f"| {name} | {decision.get('turns', '…')} | {decision.get('calls', '…')} | "
                    f"[Payload](prompts/{name}.json) | [Transcript](prompts/{name}.txt) |")
    for name, trace in sessions:
        body.extend(["", f"## {name}", ""])
        if name != "seed":
            prompt = trace["messages"][1]["content"].rsplit("\n", 1)[0]
            body.extend([prompt, ""])
        for index, msg in enumerate((m for m in trace["messages"] if m["role"] == "assistant"), 1):
            calls = ", ".join("`" + c["function"]["name"] + "`" for c in msg["tool_calls"])
            body.append(f"{index}. {calls}")
        results = [json.loads(m["content"]) for m in trace["messages"] if m["role"] == "tool"]
        trials = [r for r in results if "delta_nats" in r]
        if trials:
            body.extend(["", "| Trial | Targets | Before | After | Change in nats per token |",
                         "|---|---:|---:|---:|---:|"])
            for i, r in enumerate(trials, 1):
                body.append(f"| {i} | {r['tokens']:,} | {r['before']:.6f} | {r['after']:.6f} | "
                            f"{r['delta_nats']:+.6f} |")
        if name != "seed":
            arm, step = name.split("-")
            edit_path = root / arm / f"edit-{step}.json"
            if edit_path.exists():
                edit = read(edit_path)
                body.extend(["", f"Full feedback loss changed from **{edit['before']:.6f}** to "
                             f"**{edit['after']:.6f}** nats per token. "
                             f"[View the measured edit]({arm}/{edit_path.name})."])
        decision = trace.get("decision")
        if decision:
            label = "Failed session" if decision.get("failed") else (
                "Selected weight operations" if decision["actions"] else "Deliberate pass")
            body.extend(["", label, "", "```json",
                         json.dumps(decision["actions"], indent=2), "```", "",
                         "Kimi's explanation", "", "    " + decision["rationale"].replace("\n", "\n    ")])
    body.extend(["", "## Available tools", ""])
    functions = {t["function"]["name"]: t["function"]["description"]
                 for _, trace in sessions for t in trace["tools"]}
    for name, description in sorted(functions.items()):
        body.append(f"- `{name}`  {description}")
    temp = root / "prompts.tmp"
    temp.write_text("\n".join(body) + "\n")
    temp.replace(root / "prompts.md")


def export(root):
    if (root / "seed.trace.json").exists():
        return export_interactive(root)
    if (root / "seed.json").exists() and read(root / "seed.json").get("protocol"):
        raise ValueError("the original seed.trace.json is required for this interactive run")
    # Historical report-only payloads are reconstructed using the original prompt builder.
    dest = root / "prompts"
    dest.mkdir(exist_ok=True)
    head = [
        "# What Kimi sees in WeightSmith LM50",
        "Each OpenRouter call contains exactly two messages. The first is the shared system message below. "
        "The second is either the seed prompt or a coaching prompt followed by the recorded measurements. "
        "The linked payloads are regenerated from the prompt builder and saved observations. No HTTP headers are included.",
        "## Shared system message", SYSTEM.strip(),
        "## Seed message for B, C and D", SEED,
        "[Full seed request](prompts/seed.json) · [Kimi’s accepted seed program](seed.json)",
        "## Coaching message for C and D", PAUSE,
        "### Additional line in D only", GRADS,
        "## Measurements appended to each coaching message",
        "Kimi receives one JSON line containing its previous decisions and current metrics. "
        "The comparison's validation and test scores are withheld. "
        "Each link below opens an exact request body or the corresponding returned decision.",
        "| Update | C · Norms | D · Full gradients |", "|---:|---|---|",
    ]
    (dest / 'system.txt').write_text(SYSTEM)
    (dest / 'seed.json').write_text(json.dumps(request_body(None, []), indent=2))
    for step in PAUSES:
        cells = []
        for arm in 'CD':
            source = root / arm / f'request-{step}.json'
            if not source.exists():
                cells.append('Pending')
                continue
            name = f'{arm}-{step}'
            report = read(source)
            body = request_body(report, context(root, arm, step))
            (dest / (name+'.json')).write_text(json.dumps(body, indent=2))
            (dest / (name+'.txt')).write_text('SYSTEM\n\n' + SYSTEM + '\nUSER\n\n' + body['messages'][1]['content'])
            obs = dict(previous=context(root,arm,step), current=report)
            (dest / (name+'-data.json')).write_text(json.dumps(obs,indent=2))
            answer = root / arm / f'response-{step}.json'
            reply = f' · [Answer]({arm}/{answer.name})' if answer.exists() else ''
            cells.append(f'[Prompt](prompts/{name}.txt) · [Data](prompts/{name}-data.json){reply}')
        head.append(f'| {step:,} | {cells[0]} | {cells[1]} |')
    temp = root / 'prompts.tmp'
    temp.write_text('\n\n'.join(head[:11])+'\n\n'+'\n\n'.join(head[11:13])+'\n\n'+'\n'.join(head[13:])+'\n')
    temp.replace(root / 'prompts.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    prev = None
    while True:
        count = sum(len(list(args.root.glob(f'?/{prefix}-*.json'))) for prefix in ('response','request'))
        traces = tuple(p.stat().st_mtime_ns for pattern in ("[CD]/trace-*.json", "[CD]/edit-*.json", "seed.trace.json")
                       for p in sorted(args.root.glob(pattern)))
        signature = (count, traces)
        if signature != prev:
            export(args.root)
            prev = signature
        if not args.watch or len(list(args.root.glob("[CD]/edit-*.json"))) == 2 * len(PAUSES) or (args.root/'completed').exists():
            break
        time.sleep(10)
