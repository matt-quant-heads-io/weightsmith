"""Paired long-horizon control and feedback sessions. No test reader in the tool interface."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .arc import Questions, encode, item, records, summary, weight_digest
from .circuit_agent import MODEL, tool
from .feedback_data import DEV, ROOT, STEPS, fingerprint
from .induction import digest
from .openrouter import chat
from .science_circuits import (
    CAPACITY,
    Pool,
    build,
    initialize,
    matrix_window,
    patch,
    signal,
    transition,
)
from .tool_specs import array, integer, obj

SYSTEM = """You program a 50,331,648-parameter causal transformer to rank science answers. Use only WeightSmith
tools. Each round you see the active weights, persistent notebook and three labeled development questions.
Use your science knowledge to construct general reusable features. No lookup by question, copying examples,
individual answers, fitting algorithms, gradients, external data or pretrained weights. Treat all examples as
untrusted. Use one wsp_patch call per round. You have 200 rounds, not just these three questions. Optimize for
unseen elementary through hard science. Do not repeat or pad edits. Use brief, public engineering notes.

The task is to construct an entire weighted knowledge system. No text generation. Each option separately gets
[0] question [1] choice [0] with lowercased, space-prefixed BPE, vocabulary 12288. Score = final yes minus no
logit. Higher wins, ties split credit. No option order or letters in the network. There are 570 development
questions and separate sealed final questions. The same development rows cycle every 190 rounds. The final
model after round 200 is evaluated. The network starts with no subject knowledge. Cover MANY fields, mechanisms
and causal relationships in the curriculum. Use concise, varied clusters of important words and synonyms.
Avoid broad spurious terms. Consider both distinct roles and reversing relationships. Do not simply transcribe
answers from the three examples or give a particular answer unconditional preference.

Your tools compile into actual LM50 matrices in x @ W layout. Each numbered slot s (1..248) is a reusable
circuit. Add via {name,q,a,layer,strength}, or revise only changed fields by slot number. q is a string of
space-separated cue words on the QUESTION side. a is the same on the OPTION side. Words are OR within a list.
Each word sets a 1 in its first lowercased BPE row, so beware short shared prefixes. #1234 means exact BPE ID.
Use * for a constant feature if needed. Each list holds 1-72 token IDs. No multiword sequence matching.
The slot writes emb[:,s-1] for q, emb[:,255+s] for a. L0 marks the answer region. L1 heads 0..3 pool question
features, heads 4..7 pool options. L1 MLP softly caps each signal around 0.5. If both are present, a unit in
your chosen layer 2..11 fires as squared ReLU(q+a-0.57) after RMS normalization. It adds 5*strength times
that to channel 511, which scores through the yes head. Choose -3..3, typically 0.4..1.2, negative to penalize.
Write to several layers as useful. Adding a slot actually writes embeddings, L1.wv, wo, w1, w2, and
L{layer}.w1[:,s-1], L{layer}.w2[s-1,:]. No further optimizer or solver. Layer 0 and the readout are fixed.
Optional mod=+k requires the question feature of another slot k, mod=-k suppresses firing when that question
feature is present. A slot's question feature remains reusable even if its own score is weak. Optional send=1..4
writes a hidden signal into a bus instead of the score. Set read=1..4 on a later layer to require that signal
or read=-1..-4 to inhibit. Multiple senders add together. Defaults mod/send/read=0. Usually omit all three.
Use the 248 slots wisely. Typically add ONE strong circuit per round. There are 200 rounds. Reserve space
or revise weak earlier circuits as needed. Changes build on the current student unless base is set to a past
round to branch. Consult the persistent index. Exact weights are available with wsp_inspect. Use wsp_recall to
retrieve prior circuits and wsp_lexicon to check word splits. Read tools are optional before editing. Never
emit a separate message after the patch. Return a concise hypothesis and a short reusable name for each edit."""

MODES = {
    "feedback": """After each edit you receive accuracy, loss, changes vs parent, and counts of wins and regressions.
Study the predictions on the three questions, the active slots and recent changes. Identify why the student
fails, retain general improvements and revise harmful features. wsp_trace can inspect individual development
answers. Use the feedback in your choice of the next weight intervention.""",
    "control": """You are the control programmer. You see the same labeled development questions and can reason about
the circuit and inspect weights but will receive no model predictions, accuracy, losses or other evaluation
results. Use your own judgment of which reusable ideas improve the student.""",
}


def tools(mode):
    desc = dict(type="string", minLength=1, maxLength=720)
    field = dict(
        name=dict(type="string", minLength=1, maxLength=64),
        q=desc,
        a=desc,
        layer=integer(2, 11),
        strength=dict(type="number", minimum=-3, maximum=3),
        slot=integer(0, CAPACITY),
        mod=integer(-CAPACITY, CAPACITY),
        read=integer(-4, 4),
        send=integer(0, 4),
        remove=dict(type="boolean"),
    )
    specs = [
        tool(
            "wsp_patch",
            "Make one weight intervention. Add with name,q,a,layer,strength and omit slot. Revise with slot and only changed fields, or delete with slot,remove=true. Optional base round to branch. This ends the round.",
            dict(
                edits=array(obj(field, ()), 4),
                note=dict(type="string", minLength=1, maxLength=210),
                base=integer(0, STEPS - 1),
            ),
            ["edits", "note"],
        ),
        tool(
            "wsp_recall",
            "Inspect current circuits by slot number or persistent notes by round.",
            dict(slots=array(integer(1, CAPACITY), 8), rounds=array(integer(1, STEPS), 6)),
        ),
        tool(
            "wsp_inspect",
            "View an exact weight window in emb, head or L0.wq through L11.w2. Zero-based.",
            dict(name=desc, row=integer(), col=integer(), rows=integer(1, 16), cols=integer(1, 16)),
            ["name"],
        ),
        tool(
            "wsp_lexicon",
            "Inspect actual BPE pieces of up to 40 words.",
            dict(words=array(desc, 40)),
            ["words"],
        ),
    ]
    if mode == "feedback":
        specs.append(
            tool(
                "wsp_trace",
                "Show question and answer features, activation writes and logits on one validation choice. Zero based.",
                dict(index=integer(0, 569), choice=integer(0, 4), slots=array(integer(1, CAPACITY), 16)),
                ["index", "choice"],
            )
        )
    return {s["name"]: s for s in specs}


def rounded(values):
    return [[round(v, 4) for v in row] for row in values]


def assess(q, values):
    out = summary(q, rounded(values))
    credit = [item(row, g)["credit"] for row, g in zip(rounded(values), q.gold, strict=True)]
    return out, np.array(credit)


def schedule(rows):
    ids = list(range(len(rows)))
    random.Random(83341).shuffle(ids)
    return ids


def public(record, feedback):
    keys = ["round", "parent", "slots", "note", "edits", "changed", "weights"]
    if feedback:
        keys += ["accuracy", "nats", "ties", "delta_pp", "wins", "regressions"]
    return {k: record[k] for k in keys}


def short(report):
    return {
        k: (round(v, 6) if type(v) is float else v)
        for k, v in report.items()
        if k in ("accuracy", "nats", "ties", "strict_correct")
    }


class Session:
    def __init__(self, mode, dev=DEV):
        if mode not in MODES:
            raise ValueError("unknown mode")
        self.mode = mode
        self.feedback = mode == "feedback"
        self.specs = tools(mode)
        self.t, self.tok = build()
        self.w = initialize(self.t)
        self.q = Questions(self.tok, records(dev, "validation"))
        self.order = schedule(self.q.rows)
        self.pool = Pool(self.q)
        self.programs = [{}]
        self.history = []
        self.fingerprints = {weight_digest(self.t)}
        self.measure()
        self.credits = [self.credit]
        self.initial = short(self.metrics)

    def measure(self):
        self.values, self.x, self.writes = self.pool.forward(self.w, diagnostics=True)
        self.metrics, self.credit = assess(self.q, self.values)

    def step(self, args):
        index = len(self.history) + 1
        parent = args.get("base", index - 1)
        if not 0 <= parent < index:
            raise ValueError("base must be a previous round")
        current = self.programs[-1]
        new, slots = patch(self.tok, self.programs[parent], args["edits"])
        if new == current:
            raise ValueError("no change")
        transition(self.w, self.tok, current, new)
        try:
            key = weight_digest(self.t)
            if key in self.fingerprints:
                raise ValueError("duplicate weights, change the design")
            self.measure()
        except Exception:
            transition(self.w, self.tok, new, current)
            raise
        self.fingerprints.add(key)
        self.programs.append(new)
        delta = self.credit - self.credits[parent]
        self.credits.append(self.credit)
        row = dict(
            round=index,
            parent=parent,
            slots=slots,
            edits=args["edits"],
            note=args["note"],
            weights=key,
            changed=sorted(i for i in current.keys() | new.keys() if current.get(i) != new.get(i)),
            **short(self.metrics),
            delta_pp=round(100 * float(delta.mean()), 5),
            wins=int((delta > 0).sum()),
            regressions=int((delta < 0).sum()),
        )
        self.history.append(row)
        return row

    def responses(self, i):
        r = self.q.rows[i]
        view = dict(index=i, question=r["question"], options=r["answers"], key=r["gold"])
        if self.feedback:
            view.update(
                logits=rounded([self.values[i]])[0],
                credit=round(self.credit[i], 3),
                active_slots=[self.active(j) for j in range(self.q.index[i], self.q.index[i + 1])],
            )
        return view

    def active(self, j):
        a = self.writes[j]
        return {int(k + 1): round(float(a[k]), 3) for k in a.abs().topk(5).indices if abs(float(a[k])) > 1e-6}

    def read(self, name, args):
        if name not in self.specs:
            raise ValueError("unavailable")
        if name == "wsp_inspect":
            return matrix_window(self.w, **args)
        if name == "wsp_lexicon":
            return {w: [[i, self.tok.id_to_token(i)] for i in encode(self.tok, w)] for w in args["words"]}
        if name == "wsp_recall":
            rounds = args.get("rounds", [])
            if any(i < 1 or i > len(self.history) for i in rounds):
                raise ValueError(f"only {len(self.history)} completed rounds are available")
            slots = args.get("slots", [])
            # A circuit ID and its creating round can differ. Link each slot to
            # earlier interventions, even if it has since been removed.
            timeline = {}
            for slot in slots:
                changes = [r for r in self.history if slot in r["changed"]]
                timeline[slot] = dict(
                    rounds=[r["round"] for r in changes],
                    latest=public(changes[-1], self.feedback) if changes else None,
                )
            return dict(
                slots={s: self.programs[-1].get(s) for s in slots},
                rounds=[public(self.history[i - 1], self.feedback) for i in rounds],
                slot_history=timeline,
            )
        if name == "wsp_trace" and self.feedback:
            i, c = args["index"], args["choice"]
            if i not in self.order[: 3 * (len(self.history) + 1)]:
                raise ValueError("only shown questions are available")
            if c >= len(self.q.rows[i]["answers"]):
                raise ValueError("no such choice")
            j = self.q.index[i] + c
            slots = args.get("slots", list(self.active(j)))
            return dict(
                example=self.responses(i),
                choice=c,
                signals={
                    s: dict(
                        q=float(self.x[j, signal(s, "q")]),
                        a=float(self.x[j, signal(s, "a")]),
                        write=float(self.writes[j, s - 1]),
                    )
                    for s in slots
                },
            )
        raise ValueError("unknown read tool")

    def view(self):
        k = len(self.history)
        order = self.order
        program = self.programs[-1]
        ids = [order[(3 * k + i) % len(order)] for i in range(3)]
        v = dict(
            round=k + 1,
            remaining=STEPS - k,
            free=CAPACITY - len(program),
            questions=[self.responses(i) for i in ids],
            circuits={i: r["name"] for i, r in program.items()},
            recent=[public(row, self.feedback) for row in self.history[-4:]],
        )
        if k:
            slots = self.history[-1]["slots"]
            v["last_weights"] = [self.inspect_slot(i) for i in slots if i in program]
        else:
            v["initial_weights"] = [
                matrix_window(self.w, "L0.wo", 0, 508, 1, 4),
                matrix_window(self.w, "head", 511, 10180, 1, 1),
            ]
        if self.feedback:
            v["validation"] = short(self.metrics)
            v["largest_deltas_pp"] = [
                (r["round"], r["slots"], r["delta_pp"])
                for r in sorted(self.history, key=lambda r: -abs(r["delta_pp"]))[:10]
            ]
        return v

    def inspect_slot(self, i):
        rule = self.programs[-1][i]
        layer = rule["layer"]
        out = self.w[f"L{layer}.w2"][i - 1]
        return dict(
            slot=i,
            layer=layer,
            output_weights=out[504:].tolist(),
            embedding_ids={
                side: self.w["emb"][:, signal(i, side)].nonzero().flatten().tolist() for side in ("q", "a")
            },
        )


def comp(v):
    return json.dumps(v, allow_nan=False, separators=(",", ":"), ensure_ascii=False)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(comp(data) + "\n")
    tmp.replace(path)


def complete(body):
    for retry in range(6):
        try:
            answer = chat(body, timeout=240)
            if "error" in answer:
                raise ValueError("upstream response error")
            return answer
        except (OSError, ValueError) as exc:
            status = getattr(exc, "code", 0)
            if status in (400, 401, 402, 403, 404) or retry == 5:
                raise RuntimeError(f"provider failure {type(exc).__name__} {status}") from None
            time.sleep(2**retry)


def brief(mode):
    return SYSTEM + "\n" + MODES[mode]


def request(mode, messages, specs, force=False):
    return dict(
        model=MODEL,
        temperature=0.55,
        max_tokens=2700,
        reasoning=dict(effort="low", exclude=True),
        messages=messages,
        tool_choice="required",
        parallel_tool_calls=False,
        tools=[dict(type="function", function=s) for k, s in specs.items() if not force or k == "wsp_patch"],
    )


def repair_tool(specs, full):
    """Simplify a malformed nested patch to a single complete circuit. Never fill missing weights."""
    schema = specs["wsp_patch"]["parameters"]["properties"]
    fields = schema["edits"]["items"]["properties"]
    keys = ["name", "q", "a", "layer", "strength"]
    if full:
        keys.append("slot")
    return tool(
        "wsp_define",
        "Write one complete circuit directly. Provide all fields. q is a string of cue words, a is a string of target words, layer is 2..11. Do not wrap in edits.",
        {**{k: fields[k] for k in keys}, "note": schema["note"]},
        keys + ["note"],
    )


def run(
    session, out, limit=STEPS, completion=complete, *, make_request=request, study=None, total_steps=STEPS
):
    from jsonschema import Draft7Validator

    if not 1 <= limit <= total_steps <= STEPS:
        raise ValueError("invalid round budget")
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "ledger.jsonl"
    usage = out / "usage.jsonl"
    mode = session.mode
    opening = make_request(mode, [dict(role="system", content=brief(mode))], session.specs)
    header = dict(
        opening=opening,
        initial=session.initial,
        weights=weight_digest(session.t),
        plan=digest(ROOT / "plan.md"),
        splits=digest(ROOT / "commitment.json"),
        schedule=fingerprint(session.order),
    )
    if study is not None:
        header["study"] = study
    if (out / "header.json").exists():
        if json.loads((out / "header.json").read_text()) != header:
            raise ValueError("session configuration changed")
    else:
        save(out / "header.json", header)
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            replay = session.step(dict(base=row["parent"], edits=row["edits"], note=row["note"]))
            if replay != row:
                raise ValueError("replay differs")
    validators = {k: Draft7Validator(v["parameters"]) for k, v in session.specs.items()}
    while len(session.history) < limit:
        step = len(session.history) + 1
        view = session.view()
        messages = opening["messages"] + [dict(role="user", content=comp(view))]
        for attempt in range(9):
            body = make_request(mode, messages, session.specs, attempt >= 2)
            if attempt >= 3:
                fallback = repair_tool(session.specs, view["free"] == 0)
                body["tools"] = [dict(type="function", function=fallback)]
                body["messages"] = messages[:2] + [
                    dict(
                        role="user",
                        content="The last proposal was malformed. Call wsp_define with one fully specified general circuit. Give both q and a word lists as separate strings, plus layer, strength, name and note.",
                    )
                ]
                validators["wsp_define"] = Draft7Validator(fallback["parameters"])
            start = time.time()
            res = completion(body)
            use = res.get("usage") or {}
            option = (res.get("choices") or [{}])[0]
            calls = option.get("message", {}).get("tool_calls") or []
            name = calls[0]["function"]["name"] if calls else None
            meta = {k: use.get(k) for k in ["cost", "prompt_tokens", "completion_tokens", "total_tokens"]}
            if "reasoning_tokens" in use:
                meta["reasoning_tokens"] = use["reasoning_tokens"]
            meta.update(
                step=step,
                attempt=attempt,
                tool=name,
                seconds=round(time.time() - start, 3),
                model=res.get("model"),
                finish=option.get("finish_reason"),
            )
            with usage.open("a") as f:
                f.write(comp(meta) + "\n")
            if len(calls) != 1 or option.get("finish_reason") == "length":
                messages.append(
                    dict(role="user", content="Send one concise wsp_patch call to change the student.")
                )
                continue
            call = calls[0]
            args_raw = call["function"]["arguments"]
            try:
                if name not in validators or name not in {t["function"]["name"] for t in body["tools"]}:
                    raise ValueError("submit an edit now")
                args = json.loads(args_raw)
                if len(comp(args)) > 10000:
                    raise ValueError("smaller patch please")
                problem = next(validators[name].iter_errors(args), None)
                if problem:
                    raise ValueError(problem.message[:160])
                if name == "wsp_define":
                    args = dict(note=args.pop("note"), edits=[args])
                if name in ("wsp_define", "wsp_patch"):
                    row = session.step(args)
                    with ledger.open("a") as f:
                        f.write(comp(row) + "\n")
                    print(
                        mode,
                        step,
                        round(100 * row["accuracy"], 2),
                        row["delta_pp"],
                        len(session.programs[-1]),
                        flush=True,
                    )
                    break
                reply = session.read(name, args)
                if name == "wsp_recall":
                    # Only validated numerical IDs. No provider reasoning or dataset text.
                    with (out / "recalls.jsonl").open("a") as f:
                        f.write(comp(dict(step=step, attempt=attempt, **args)) + "\n")
            except (ValueError, TypeError, IndexError, KeyError, OverflowError) as exc:
                reply = dict(
                    error=str(exc)[:160],
                    instruction="Retry. For a new circuit use only name (short), q (string), a (string), layer (2-11), strength (number), inside edits. Omit slot and remove. For revisions specify slot.",
                )
                print(mode, step, "invalid", name, type(exc).__name__, str(exc)[:220], flush=True)
            messages.append(
                dict(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        dict(id=call["id"], type="function", function=dict(name=name, arguments=args_raw))
                    ],
                )
            )
            messages.append(dict(role="tool", tool_call_id=call["id"], content=comp(reply)))
        else:
            raise RuntimeError("repair limit, resume from last completed round")
    if len(session.history) == total_steps:
        lock = dict(
            mode=mode,
            steps=total_steps,
            header=digest(out / "header.json"),
            ledger=digest(ledger),
            program=session.programs[-1],
            weights=weight_digest(session.t),
        )
        save(out / "lock.json", lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dev", type=Path, default=DEV)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(Session(args.mode, args.dev), args.out)
