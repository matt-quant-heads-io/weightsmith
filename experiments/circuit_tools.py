"""Versioned successor to the report/interactive tools. The original protocols remain replayable."""

import copy
import json

from .circuit_agent import tool
from .circuits import ablate, contrast, induction, install, rollout
from .tool_specs import array, choice, integer, obj
from .tools_lm50 import LiveTools


def extra_tools():
    span = array(integer(), 2, 2)
    number = dict(type="number")
    dense = array(array(number, 1024), 1024)
    base = dict(name=dict(type="string", maxLength=32), rows=span, cols=span)
    write = dict(**base, values=dict(anyOf=[number, dense]), entries=array(array(number, 3, 3), 1024))
    rank = dict(**base, left=dense, right=dense, value=number)
    item = dict(
        oneOf=[
            obj(dict(**write, kind=choice("write")), ["kind", "name"]),
            obj(dict(**rank, kind=choice("rank")), ["kind", "name", "left", "right"]),
        ]
    )
    factor = dict(anyOf=[dense, obj(dict(difference=integer(1, 68)), ["difference"])])
    parent = dict(parent=integer(1, 12))
    text = dict(type="string", minLength=1, maxLength=384)
    return {
        f["name"]: f
        for f in [
            tool(
                "wsp_write",
                "Stage a scalar or 2D values array on a rectangular slice, or sparse entries "
                "[[relative_row,relative_col,value],...]. Optional parent trial. Half-open bounds.",
                dict(**write, **parent),
                ["name"],
            ),
            tool(
                "wsp_rank_update",
                "Stage value*left@right added to a matrix or rectangle. Rank <=64. "
                'Use [n,r] and [r,m] arrays. Either factor may be {"difference": id} from '
                "wsp_activations for a rank-one edit. Use the same parent as that contrast.",
                dict(**base, left=factor, right=factor, value=number, **parent),
                ["name", "left", "right"],
            ),
            tool(
                "wsp_circuit",
                "Stage ordered writes or low-rank edits across several matrices atomically. "
                "Optional parent trial.",
                dict(edits=array(item, 48), **parent),
                ["edits"],
            ),
            tool(
                "wsp_program",
                "Stage a whole Python/NumPy construction using only listed matrix names as W. "
                "Use x @ W conventions. Optional parent trial. Start from original if omitted.",
                dict(
                    names=array(base["name"], 74),
                    source=dict(type="string", minLength=1, maxLength=32768),
                    **parent,
                ),
                ["names", "source"],
            ),
            tool(
                "wsp_activations",
                "Contrast final-position hidden states after a layer on two texts. "
                "Returns cosine, norm, strongest channels, a window and an id for the full first-minus-second vector.",
                dict(layer=integer(), first=text, second=text, start=integer(), count=integer(1, 128)),
                ["layer", "first", "second"],
            ),
            tool(
                "wsp_ablate",
                "Temporarily turn off selected attention heads at a layer. Report paired copy probes "
                "and immediate feedback loss with and without them.",
                dict(layer=integer(), heads=array(integer(), 8)),
                ["layer", "heads"],
            ),
            tool(
                "wsp_rollout",
                "Compare original vs staged after exactly matched disposable optimizer steps, "
                "without changing live state. At most 2 calls.",
                dict(steps=integer(1, 100)),
                ["steps"],
            ),
            tool(
                "wsp_copy",
                "Score random A B X ... C D Y ... A B pairs with X/Y exchanged. "
                "Positive mean log odds favors the correct successor over the distractor.",
                dict(distance=integer(1, 128)),
            ),
        ]
    }


class CircuitLab:
    """Candidate programs are replayed against the original model. Each trial has an immutable id."""

    def __init__(
        self,
        trainer,
        tokenizer,
        train,
        feedback,
        *,
        mode="seed",
        snapshot=None,
        train_curve=(),
        feedback_curve=(),
        rollout_fn=None,
    ):
        self.diag = LiveTools(
            trainer,
            tokenizer,
            train,
            feedback,
            mode=mode,
            snapshot=snapshot,
            train_curve=train_curve,
            feedback_curve=feedback_curve,
            advanced=False,  # Preserve the separate circuit protocol and its trial IDs.
        )
        self.tools = {**self.diag.tools, **extra_tools()}
        self.tools.pop("wsp_finish")
        self.tools["wsp_apply"]["parameters"]["properties"]["parent"] = integer(1, 12)
        self.tools["wsp_apply"]["description"] = (
            "Stage actions on the original weights or an optional parent trial."
        )
        self.contrasts = {}
        self.tools["wsp_history"] = tool("wsp_history", "List trials in this session and their effects.", {})
        self.base, self.train = trainer, train
        self.trials = {}
        self.active = None
        self.calls = self.attempts = self.rollouts = 0
        self.rollout_fn = rollout_fn
        self.reference = None

    def probe(self, trainer, distance=12):
        return induction(trainer, distance=min(distance, trainer.cfg.ctx - 9), pairs=32)

    def assess(self, trainer):
        return dict(nats=self.diag.measure(trainer)["nats"], copy=self.probe(trainer))

    def stage(self, name, args):
        if self.attempts >= 12:
            raise ValueError("trial limit reached")
        self.attempts += 1
        data = copy.deepcopy(args)
        parent = data.pop("parent", None)
        recipe = list(self.trials[parent]["recipe"]) if parent else []
        if name == "wsp_rank_update":
            for side in ("left", "right"):
                if isinstance(data[side], dict):
                    owner, query = self.contrasts[data[side]["difference"]]
                    if owner != parent:
                        raise ValueError("contrast and edit must use the same parent trial")
                    # Store token IDs and layer so a replay recomputes the direction on its own seed.
                    data[side] = dict(contrast=query)
        if name in ("wsp_write", "wsp_rank_update"):
            patch = dict(
                kind="circuit", edits=[dict(kind="write" if name == "wsp_write" else "rank", **data)]
            )
        else:
            kind = {"wsp_program": "program", "wsp_circuit": "circuit", "wsp_apply": "actions"}[name]
            patch = dict(kind=kind, **data)
        recipe.append(patch)
        if len(json.dumps(recipe, allow_nan=False)) > 131072:
            raise ValueError("combined program too long")
        if self.reference is None:
            self.reference = self.assess(self.base)
        candidate = copy.copy(self.base)
        candidate.net = copy.deepcopy(self.base.net)
        candidate.adam = candidate.muon = None
        changes = install(candidate, recipe, gradients=self.diag.gradients)
        values = self.assess(candidate)
        info = dict(
            trial=self.attempts,
            original=self.reference,
            candidate=values,
            delta_nats=values["nats"] - self.reference["nats"],
            changes=changes[:16],
            trials_left=12 - self.attempts,
        )
        self.active = self.attempts
        self.diag.current = candidate
        self.trials[self.active] = dict(recipe=recipe, measurements=info, rollouts=[], ablations=[])
        return info

    def call(self, name, args):
        from jsonschema import Draft7Validator

        self.calls += 1
        if self.calls > 68 or name not in self.tools:
            raise ValueError("tool unavailable or exhausted")
        invalid = next(Draft7Validator(self.tools[name]["parameters"]).iter_errors(args), None)
        if invalid or len(json.dumps(args, allow_nan=False)) > 45000:
            raise ValueError("invalid tool arguments")
        current = self.diag.current
        if name in ("wsp_write", "wsp_rank_update", "wsp_program", "wsp_circuit", "wsp_apply"):
            return self.stage(name, args)
        if name == "wsp_history":
            return dict(active=self.active, trials=[t["measurements"] for t in self.trials.values()])
        if name == "wsp_revert":
            self.active = None
            return self.diag.wsp_revert()
        if name == "wsp_activations":
            query = dict(
                first=self.diag.encode(args["first"]),
                second=self.diag.encode(args["second"]),
                layer=args["layer"],
            )
            result = contrast(current, **query, start=args.get("start", 0), count=args.get("count", 16))
            handle = len(self.contrasts) + 1
            self.contrasts[handle] = self.active, query
            return dict(result, id=handle, parent=self.active)
        if name == "wsp_copy":
            return self.probe(current, **args)
        if name == "wsp_ablate":
            child = ablate(current, **args)
            result = dict(**args, intact=self.assess(current), disabled=self.assess(child))
            if self.active:
                self.trials[self.active]["ablations"].append(result)
            return result
        if name == "wsp_rollout":
            if not self.active or self.rollouts >= 2:
                raise ValueError("stage a trial first, limit two matched rollouts")
            self.rollouts += 1
            trial = self.trials[self.active]
            if self.rollout_fn:
                result = self.rollout_fn(trial["recipe"], args["steps"])
            else:
                feedback = self.diag.streams["feedback"][: 32 * self.base.cfg.ctx]
                result = rollout(self.base, current.net, self.train, feedback, **args)
            trial["rollouts"].append(result)
            return result
        return self.diag.call(name, args)

    def finish(self, trial, rationale):
        if trial not in self.trials:
            raise ValueError("choose a successful trial")
        return dict(trial=trial, **self.trials[trial], rationale=rationale)
