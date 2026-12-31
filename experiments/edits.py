"""Bounded, replayable tensor operations for remote coaching. No generated code runs."""

import re

import torch

from weightsmith_cli._updates import add_factors, copy_region
from wsp.model import wsp_views

_SELECTORS = {"matrix", "layers", "heads", "neurons", "rows", "cols"}


def selections(action, cfg):
    """Resolve a logical head to output columns for Q/K/V and input rows for O."""
    name = action["matrix"]
    numbered = re.fullmatch(r"L(\d+)\.(wq|wk|wv|wo|w1|w2)", name)
    if numbered:
        if "layers" in action:
            raise ValueError("choose a numbered matrix or layers")
        name = numbered[2]
        action = dict(action, matrix=name, layers=[int(numbered[1])])
    if name in ("emb", "head"):
        if "layers" in action or "heads" in action:
            raise ValueError("emb and head have no layer or head selectors")
        names = [name]
    elif name in ("wq", "wk", "wv", "wo", "w1", "w2"):
        layers = action.get("layers", list(range(cfg.n_layer)))
        if not isinstance(layers, list) or not layers or len(layers) != len(set(layers)):
            raise ValueError("supply a nonempty list of unique layers")
        if any(type(i) is not int or not 0 <= i < cfg.n_layer for i in layers):
            raise ValueError("invalid layer index")
        names = [f"L{i}.{name}" for i in layers]
    else:
        raise ValueError("unknown matrix")
    if "neurons" in action:
        neurons = action["neurons"]
        if name not in ("w1", "w2") or action.keys() & {"heads", "rows", "cols"}:
            raise ValueError("neurons require an unsliced MLP projection")
        if not isinstance(neurons, list) or not neurons or len(neurons) != len(set(neurons)):
            raise ValueError("supply unique neuron indices")
        for i in neurons:
            if type(i) is not int or not 0 <= i < cfg.d_mlp:
                raise ValueError("invalid neuron")
            for key in names:
                part = slice(i, i + 1)
                yield key, (part, slice(None)) if name == "w2" else (slice(None), part)
    elif "heads" in action:
        heads = action["heads"]
        if name not in ("wq", "wk", "wv", "wo") or "rows" in action or "cols" in action:
            raise ValueError("heads apply to unsliced attention matrices")
        if not isinstance(heads, list) or not heads or len(heads) != len(set(heads)):
            raise ValueError("supply a nonempty list of unique heads")
        for h in heads:
            if type(h) is not int or not 0 <= h < cfg.n_head:
                raise ValueError("invalid head index")
            part = slice(h * cfg.d_head, (h + 1) * cfg.d_head)
            for key in names:
                yield key, (part, slice(None)) if name == "wo" else (slice(None), part)
    else:
        for key in names:
            yield (
                key,
                (
                    slice(*action["rows"]) if "rows" in action else slice(None),
                    slice(*action["cols"]) if "cols" in action else slice(None),
                ),
            )


@torch.no_grad()
def apply(trainer, actions, gradients=None):
    """Stage changes per matrix, then commit them together. Optimizer state is untouched."""
    if not isinstance(actions, list) or len(actions) > 12:
        raise ValueError("a program is a list of up to 12 operations")
    views = wsp_views(trainer.net, trainer.cfg)
    staged, changes = {}, []

    def resolve(selector):
        for axis in ("rows", "cols"):
            if axis in selector:
                span = selector[axis]
                if not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span):
                    raise ValueError("index ranges have two integer bounds")
                if not 0 <= span[0] < span[1]:
                    raise ValueError("invalid slice bounds")
        regions = list(selections(selector, trainer.cfg))
        for key, region in regions:
            if any(s.stop is not None and s.stop > n for s, n in zip(region, views[key].shape)):
                raise ValueError("slice extends outside parameter")
        return regions

    for action in actions:
        if not isinstance(action, dict) or not {"op", "value", "matrix"} <= action.keys():
            raise ValueError("expected matrix, op and value")
        extra = {"copy": {"source"}, "low_rank": {"left", "right"}}.get(action["op"], set())
        if set(action) - _SELECTORS - {"op", "value"} != extra:
            raise ValueError("invalid action keys")
        op, amount = action["op"], action["value"]
        if type(amount) not in (int, float) or not abs(amount) <= torch.finfo(torch.float32).max:
            raise ValueError("value must be finite and representable in float32")
        targets = resolve(action)
        if op == "copy":
            src = action["source"]
            if not isinstance(src, dict) or "matrix" not in src or src.keys() - _SELECTORS or amount != 1:
                raise ValueError("copy requires a source selector and unit scale")
            sources = resolve(src)
            if len(targets) != 1 or len(sources) != 1:
                raise ValueError("select one region on each side of a copy")
            source, part = sources[0]
        for key, region in targets:
            if key not in staged:
                staged[key] = views[key].clone()
            x = staged[key][region]
            prior = x.clone()
            if op == "low_rank":
                add_factors(x, action["left"], action["right"], amount)
            elif op == "copy":
                if "." not in key:
                    raise ValueError("copy needs a block projection")
                copy_region(
                    x, staged.get(source, views[source])[part], key.split(".")[-1], source.split(".")[-1]
                )
            elif op == "scale":
                x.mul_(amount)
            elif op == "add":
                x.add_(amount)
            elif op == "add_identity":
                x.diagonal().add_(amount)
            elif op == "add_embedding" and key == "head":
                x.add_(staged.get("emb", views["emb"]).T[region], alpha=amount)
            elif op in ("subtract_gradient", "subtract_unit_gradient", "subtract_sign"):
                if gradients is None:
                    raise ValueError("this program cannot access gradients")
                g = torch.from_numpy(gradients[key][region].copy()).to(x.device)
                if op == "subtract_unit_gradient":
                    g = g / g.norm().clamp_min(1e-20)
                elif op == "subtract_sign":
                    g = g.sign()
                x.add_(g, alpha=-amount)
            else:
                raise ValueError("unknown operation or invalid target")
            if not torch.isfinite(x).all():
                raise ValueError("edit produced non-finite weights")
            changes.append(
                dict(
                    name=key,
                    bounds=[list(s.indices(n)[:2]) for s, n in zip(region, staged[key].shape)],
                    op=op,
                    size=x.numel(),
                    delta_norm=(x - prior).norm().item(),
                    weight_norm=prior.norm().item(),
                )
            )
    for name, updated in staged.items():
        views[name].copy_(updated)
    return changes
