"""Borrow PyTorch parameters in WeightSmith's x @ W layout for reversible edits."""

import math
import re
from collections import defaultdict
from contextlib import contextmanager

import torch
from torch import nn

from ._inference import integer

# Projection names shared by the Qwen, Llama and Mistral decoder blocks.
_PROJECTIONS = {
    "self_attn.q_proj": "wq",
    "self_attn.k_proj": "wk",
    "self_attn.v_proj": "wv",
    "self_attn.o_proj": "wo",
    "mlp.up_proj": "w1",
    "mlp.gate_proj": "gate",
    "mlp.down_proj": "w2",
}
_ATTENTION = {"wq", "wk", "wv", "wo"}
_MLP = {"gate", "w1", "w2"}


def _indices(values, limit, label):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a nonempty list")
    for i in values:
        integer(i, 0, limit - 1, label)
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate indices in {label}")
    return values


def _span(edit, axis, size):
    if axis in edit:
        i = integer(edit[axis], 0, size - 1, axis)
        return slice(i, i + 1)
    bounds = edit.get(axis + "s", [0, size])
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError(f"{axis}s must be [start, stop]")
    start = integer(bounds[0], 0, size - 1, axis + " start")
    stop = integer(bounds[1], start + 1, size, axis + " stop")
    return slice(start, stop)


class WeightMap:
    """Keep tied parameters tied. Copy only the affected regions during a trial."""

    def __init__(self, model: nn.Module):
        self.views = {}
        self.sources = {}
        self.aliases = {}
        self.groups = defaultdict(dict)
        self.layers = defaultdict(list)
        self.projections = {}
        self.heads = {}
        self.transposed = set()
        tied = defaultdict(list)
        modules = dict(model.named_modules(remove_duplicate=False))
        cfg = getattr(model, "config", None)
        for source, param in model.named_parameters(remove_duplicate=False):
            if param.ndim not in (1, 2) or not param.is_floating_point():
                continue
            path, _, attr = source.rpartition(".")
            linear = isinstance(modules[path], nn.Linear) and attr == "weight"
            tensor = param.detach()
            if tensor.ndim == 1:
                tensor = tensor[:, None]
            elif linear:
                tensor = tensor.T
            key = source
            if source == "model.embed_tokens.weight":
                key = "emb"
            elif source == "lm_head.weight" and linear:
                key = "head"
            match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", source)
            if match and linear and match[2] in _PROJECTIONS:
                layer, part = int(match[1]), _PROJECTIONS[match[2]]
                key = f"L{layer}.{part}"
                self.groups[part][layer] = key
                self.projections[key] = part
                if part in _ATTENTION:
                    count = getattr(cfg, "num_attention_heads", None)
                    if part in ("wk", "wv"):
                        count = getattr(cfg, "num_key_value_heads", None) or count
                    width = tensor.shape[0 if part == "wo" else 1]
                    if count and width % count == 0:
                        self.heads[key] = count
            if linear:
                self.transposed.add(key)
            self.views[key] = tensor
            self.sources[key] = source
            self.aliases[source] = key
            block = re.match(r"model\.layers\.(\d+)\.", source)
            if block:
                self.layers[int(block[1])].append(key)
            tied[id(param)].append(key)
        self.tied = [keys for keys in tied.values() if len(keys) > 1]
        if not self.views:
            raise ValueError("model has no editable floating-point vectors or matrices")

    def describe(self):
        return {
            "shapes": {k: list(v.shape) for k, v in self.views.items()},
            "parameters": self.sources,
            "heads": self.heads,
            "tied": self.tied,
        }

    def _keys(self, edit):
        name = edit.get("matrix")
        if not isinstance(name, str):
            raise TypeError("each edit needs a matrix name")
        if name == "layer" and self.layers:
            if edit.keys() - {"matrix", "layers", "op", "value"}:
                raise ValueError("whole-layer edits accept only layers, op and value")
            layers = _indices(edit.get("layers"), max(self.layers) + 1, "layers")
            if any(i not in self.layers for i in layers):
                raise ValueError("unknown decoder layer")
            return [key for i in layers for key in self.layers[i]]
        if name in self.groups:
            group = self.groups[name]
            layers = _indices(edit.get("layers", list(group)), max(group) + 1, "layers")
            if any(i not in group for i in layers):
                raise ValueError(f"projection {name} is missing from a requested layer")
            return [group[i] for i in layers]
        key = self.aliases.get(name, name)
        if key not in self.views:
            raise ValueError(
                f"unknown matrix {name!r}, list names with weightsmith inspect hf"
            )
        if "layers" in edit:
            raise ValueError("use layers with an unnumbered projection such as wo")
        return [key]

    def _regions(self, key, edit):
        rows, cols = self.views[key].shape
        kind = self.projections.get(key)
        if "heads" in edit or "neurons" in edit:
            if {"row", "col", "rows", "cols"} & edit.keys() or (
                "heads" in edit and "neurons" in edit
            ):
                raise ValueError(
                    "choose just one of heads, neurons or a row/column selection"
                )
            label = "heads" if "heads" in edit else "neurons"
            select_rows = kind in ("wo", "w2")
            width = rows if select_rows else cols
            if label == "heads":
                if key not in self.heads:
                    raise ValueError("heads require a recognized attention projection")
                count = self.heads[key]
            else:
                if kind not in _MLP:
                    raise ValueError("neurons require gate, w1 or w2")
                count = width
            step = width // count
            for i in _indices(edit[label], count, label):
                section = slice(i * step, (i + 1) * step)
                yield (
                    (section, slice(0, cols))
                    if select_rows
                    else (slice(0, rows), section)
                )
        else:
            if ({"row", "col"} & edit.keys()) and (
                not {"row", "col"} <= edit.keys() or {"rows", "cols"} & edit.keys()
            ):
                raise ValueError(
                    "provide row and col together, or use rows and cols ranges"
                )
            yield _span(edit, "row", rows), _span(edit, "col", cols)

    @staticmethod
    def validate(edits):
        if not isinstance(edits, list) or not 1 <= len(edits) <= 256:
            raise ValueError("provide 1 to 256 edits")
        allowed = {
            "op",
            "matrix",
            "value",
            "layers",
            "heads",
            "neurons",
            "rows",
            "cols",
            "row",
            "col",
        }
        for edit in edits:
            if (
                not isinstance(edit, dict)
                or edit.keys() - allowed
                or "matrix" not in edit
            ):
                raise ValueError("invalid edit fields")
            op = edit.get("op", "set" if "row" in edit else None)
            if op not in ("set", "scale", "add"):
                raise ValueError("specify op as set, scale or add")
            value = edit.get("value")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("edit value must be a finite number")

    def select(self, selector):
        return [
            (key, region)
            for key in self._keys(selector)
            for region in self._regions(key, selector)
        ]

    @contextmanager
    def transaction(self):
        """Snapshot each write, including overlapping regions and tied parameters."""
        undo = []

        def save(key, region):
            x = self.views[key][region]
            prior = x.clone()
            undo.append((x, prior))
            return x, prior

        with torch.no_grad():
            try:
                yield save
            finally:
                restored = True
                for view, prior in reversed(undo):
                    view.copy_(prior)
                    restored &= torch.equal(view, prior)
                if not restored:
                    raise RuntimeError("could not restore original parameters")

    def change(self, key, region, old, op, **fields):
        x = self.views[key][region]
        if not torch.isfinite(x).all():
            raise ValueError("edit produced non-finite weights")
        delta = float((x.float() - old.float()).norm())
        if not math.isfinite(delta):
            raise ValueError("edit norm exceeds float32 range")
        return dict(
            matrix=key,
            op=op,
            rows=[region[0].start, region[0].stop],
            cols=[region[1].start, region[1].stop],
            size=x.numel(),
            changed=int((x != old).sum()),
            delta_norm=delta,
            **fields,
        )

    @contextmanager
    def trial(self, edits):
        self.validate(edits)
        changes = []
        with self.transaction() as save:
            for edit in edits:
                op, value = edit.get("op", "set"), edit["value"]
                for key, region in self.select(edit):
                    x, old = save(key, region)
                    if abs(value) > torch.finfo(x.dtype).max:
                        raise ValueError("value exceeds parameter dtype range")
                    if op == "set":
                        x.fill_(value)
                    elif op == "add":
                        x.add_(value)
                    else:
                        x.mul_(value)
                    changes.append(self.change(key, region, old, op, value=value))
            yield changes
