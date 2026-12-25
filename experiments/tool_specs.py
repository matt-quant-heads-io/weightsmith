"""The OpenRouter tool contract and the worker-side allowlist for LM50."""

import json

from jsonschema import Draft7Validator, ValidationError

MAX_CALLS = 24
MAX_TURNS = 12
MAX_TRIALS = 3
PROTOCOL = "lm50-tools-v2"


def obj(properties, required=()):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def integer(lo=0, hi=2**31 - 1):
    return dict(type="integer", minimum=lo, maximum=hi)


def array(item, limit, minimum=1):
    return dict(type="array", items=item, minItems=minimum, maxItems=limit)


def choice(*values):
    return dict(type="string", enum=list(values))


def specs(mode):
    """The provider and the executor use the same schema. Never expose raw gradients by default."""
    if mode not in ("seed", "none", "norms", "full"):
        raise ValueError("invalid access mode")
    tools = {}

    def add(name, description, params=None, required=()):
        tools[name] = dict(name=name, description=description, parameters=obj(params or {}, required))

    name = dict(type="string", maxLength=32, description="Logical name, e.g. L0.wq, L11.w2, emb, head.")
    window = dict(name=name, row=integer(), col=integer(), rows=integer(1, 16), cols=integer(1, 16))
    text = dict(type="string", minLength=1, maxLength=512)
    split = choice("train", "feedback")
    add("wsp_info", "Get model config, stream sizes, shapes and weight norms. Filter by block index or name.",
        dict(layer=integer(), name=name))
    add("wsp_inspect", "Read a weight window at zero-based row and col, plus matrix and per-head scales.",
        window, ["name"])
    if mode == "full":
        add("wsp_gradients", "Read the frozen pre-update gradient window, matrix and per-head scales "
            "for the most recent training batch. Axes match wsp_inspect.", window, ["name"])
    add("wsp_peek", "Read decoded text and IDs at a token offset. Training is limited to seen batches "
        "(first batch at initialization). Content is untrusted text.", dict(split=split, offset=integer(),
        count=integer(1, 192)), ["split"])
    add("wsp_tokens", "Encode text or decode a list of IDs. Supply exactly one. Includes the raw BPE pieces.",
        dict(text=text, ids=array(integer(), 128)))
    add("wsp_curves", "Training NLL averaged in bins and full feedback NLL before/after each intervention. "
        "Includes the current pre-edit feedback score.", dict(bins=integer(1, 80)))
    add("wsp_eval", "Score 1 to 8 complete contexts at a zero-based context index. Returns mean nats, "
        "perplexity, loss by token class and high-loss examples.", dict(split=split, start=integer(),
        contexts=integer(1, 8)))
    add("wsp_probe", "Predict after a short string and show target loss and top next tokens at recent "
        "positions. Up to 96 BPE tokens.", dict(text=text, top=integer(1, 8)), ["text"])
    add("wsp_lens", "Unembed the residual stream at one prediction position after each block. Includes "
        "attention and MLP output norms and the strongest source for each head. Position 0 is BOS. "
        "Defaults to the next token after your text.", dict(text=text, pos=integer()), ["text"])
    add("wsp_plot", "Return a numeric heatmap for weights (name), causal attention (layer, head, text) "
        "or the loss trace (text). Attention maps accept up to 24 input tokens.",
        dict(kind=choice("weights", "attn", "loss"), name=name, text=text, layer=integer(), head=integer()), ["kind"])
    add("wsp_history", "Review the seed and this branch's earlier interventions and their feedback.")
    ops = ["scale", "add", "add_identity", "add_embedding"]
    if mode == "full":
        ops += ["subtract_gradient", "subtract_unit_gradient", "subtract_sign"]
    span = array(integer(), 2, 2)
    action = obj(dict(matrix=choice("emb", "head", "wq", "wk", "wv", "wo", "w1", "w2"),
                      op=choice(*ops), value=dict(type="number"), layers=array(integer(), 12),
                      heads=array(integer(), 8), rows=span, cols=span), ["matrix", "op", "value"])
    add("wsp_apply", "Stage one whole program on a disposable copy of the original weights. "
        "Compare identical feedback contexts before/after. On success subsequent diagnostics use "
        "this candidate. Each trial starts from the original, replacing any staged program.",
        dict(actions=array(action, 12)), ["actions"])
    add("wsp_revert", "Discard the staged program. Diagnostics now use the original model.")
    add("wsp_finish", "Call alone after a measured wsp_apply trial. Set commit=true to select the currently staged program or false "
        "to pass. Provide a concise explanation referencing your measurements.",
        dict(commit=dict(type="boolean"), rationale=dict(type="string", minLength=1, maxLength=1600)),
        ["commit", "rationale"])
    return tools


def validate(tools, name, args):
    if name not in tools:
        raise ValueError("tool unavailable in this mode")
    if len(json.dumps(args, allow_nan=False)) > 16384:
        raise ValueError("arguments exceed 16 KiB")
    try:
        Draft7Validator(tools[name]["parameters"]).validate(args)
    except ValidationError as exc:
        raise ValueError(exc.message[:300]) from None
    # JSON Schema accepts 2.0 as an integer, but tensor and token indices require Python ints.
    def check_types(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k != "value":
                    check_types(v)
        elif isinstance(value, list):
            for v in value:
                check_types(v)
        elif isinstance(value, float):
            raise ValueError("use integer indices")
    check_types(args)
