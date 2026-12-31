"""Shared function descriptions for the HF CLI and LM50 controller/worker."""

import json


def obj(fields, required=()):
    return {
        "type": "object",
        "properties": fields,
        "required": list(required),
        "additionalProperties": False,
    }


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def array(item, maximum, minimum=1):
    return {"type": "array", "items": item, "minItems": minimum, "maxItems": maximum}


def catalog(*, training=False, lm_action=None, trials=20):
    lm = lm_action is not None
    tools = {}

    def add(name, description, fields, required=()):
        tools[name] = {
            "name": name,
            "description": description,
            "parameters": obj(fields, required),
        }

    number = {"type": "number"}
    index = integer(0, 2**31 - 1)
    span = array(index, 2, 2)
    limit = integer(1, 32)
    layers = array(index, 64)
    text = {"type": "string", "minLength": 1, "maxLength": 512}
    window = {
        "matrix": {"type": "string", "minLength": 1, "maxLength": 160},
        "rows": span,
        "cols": span,
    }
    selectors = dict(
        **window, layers=layers, heads=array(index, 64), neurons=array(index, 128)
    )
    selection = obj(selectors, ["matrix"])
    positive = {"type": "number", "exclusiveMinimum": 0}
    factor = array(array(number, 32768), 32768)
    probe = {"prompt": text, "target": text}
    add(
        "wsp_search_weights",
        "Top entries by magnitude, or rows/columns by RMS, on one named matrix (e.g. L0.wo). Optional half-open ranges, min_abs/max_abs and limit.",
        dict(
            **window,
            axis={"type": "string", "enum": ["weight", "row", "col"]},
            min_abs=number,
            max_abs=number,
            limit=limit,
        ),
        ["matrix"],
    )
    add(
        "wsp_rank_layers",
        "Bypass each requested decoder block separately. Order by absolute change in mean target loss in nats. Positive means bypass hurt.",
        {"layers": layers},
        ["layers"],
    )
    add(
        "wsp_ablate",
        "Temporarily zero a projection, slice, heads (wo) or neurons (w2) and compare the same examples. No staged change.",
        selectors,
        ["matrix"],
    )
    add(
        "wsp_activation_patch",
        "Replace the final prompt residual (optionally chosen channels) after one block with a source prompt's residual and measure the target's first token.",
        dict(**probe, source=text, layer=index, channels=array(index, 256)),
        ["prompt", "target", "source", "layer"],
    )
    add(
        "wsp_trace_error",
        "Logit lens for the first target token. Trace its rank, loss and competing predictions after the requested layers.",
        dict(**probe, layers=layers),
        ["prompt", "target"],
    )
    add(
        "wsp_svd",
        "Singular spectrum summary, effective rank and strongest input/output loadings for one matrix or rectangular window.",
        dict(**window, k=integer(1, 8)),
        ["matrix"],
    )
    add(
        "wsp_low_rank_update",
        "Stage value * left @ right on a selected matrix or slice. Supply [rows,rank] and [rank,cols]. Rank up to 64. Value defaults to 1.",
        dict(**selectors, left=factor, right=factor, value=number),
        ["matrix", "left", "right"],
    )
    add(
        "wsp_copy_circuit",
        "Stage a copy between equally shaped regions of the same projection. Use one source and one destination, each selecting one region.",
        dict(
            source=selection,
            destination=selection,
            **({} if lm else {"from_reference": {"type": "boolean"}}),
        ),
        ["source", "destination"],
    )
    pair = obj({"positive": text, "negative": text}, ["positive", "negative"])
    add(
        "wsp_find_features",
        "Find MLP neurons with the largest mean final-token activation difference between paired positive and negative prompts.",
        {"layer": index, "pairs": array(pair, 16), "limit": limit},
        ["layer", "pairs"],
    )
    add(
        "wsp_compare",
        "Compare the current model with "
        + (
            "the original at this pause"
            if lm
            else "the configured reference checkpoint"
        )
        + " by loss and parameter displacement. Limit controls the number of matrices returned.",
        {"limit": limit},
    )
    if training:
        add(
            "wsp_optimize_subset",
            "Stage one SGD step on the selected subset using the permitted frozen training gradient."
            if lm
            else "Stage SGD on the selected subset using train_dataset only. Requires --allow-training.",
            dict(**selectors, lr=positive, steps=integer(1, 1 if lm else 32)),
            ["matrix", "lr"],
        )
    action = lm_action or obj(
        dict(
            **selectors,
            row=index,
            col=index,
            op={"type": "string", "enum": ["scale", "set", "add"]},
            value=number,
        ),
        ["matrix", "value"],
    )
    add(
        "wsp_parallel_trials",
        (
            "Test action lists concurrently from the original model. Each uses one trial. Stage the lowest-loss candidate, including if all are worse."
            if lm
            else "Compare lists of ordinary edits concurrently from the current model. Report the lowest-loss candidate without applying it."
        ),
        {"candidates": array(array(action, 12), trials, 2), "workers": integer(2, 4)},
        ["candidates"],
    )
    return tools


def validate_call(tools, name, args, *, max_bytes=65536):
    try:
        from jsonschema import Draft7Validator
    except ImportError as exc:
        raise ValueError(
            "Install the hf extra or experiments/requirements.txt for tool validation"
        ) from exc

    if not isinstance(name, str) or name not in tools:
        raise ValueError("tool unavailable in this mode")
    if len(json.dumps(args, allow_nan=False).encode()) > max_bytes:
        raise ValueError(f"arguments exceed {max_bytes // 1024} KiB")
    error = next(Draft7Validator(tools[name]["parameters"]).iter_errors(args), None)
    if error:
        raise ValueError(f"{name}: {error.message[:250]}")

    # Draft 7 allows whole-valued floats as integers. Reject these for tensor indices.
    def check(v):
        if isinstance(v, dict):
            for key, item in v.items():
                if key not in {"value", "lr", "min_abs", "max_abs", "left", "right"}:
                    check(item)
        elif isinstance(v, list):
            for item in v:
                check(item)
        elif isinstance(v, float):
            raise TypeError("use integer indices")

    check(args)
