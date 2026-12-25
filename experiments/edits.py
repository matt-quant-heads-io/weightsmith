"""Bounded, replayable tensor operations for remote coaching. No generated code runs."""


import torch

from wsp.model import wsp_views


def selections(action, cfg):
    """Resolve a logical head to output columns for Q/K/V and input rows for O."""
    name = action["matrix"]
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
    if "heads" in action:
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
            yield key, (slice(*action["rows"]) if "rows" in action else slice(None),
                        slice(*action["cols"]) if "cols" in action else slice(None))


@torch.no_grad()
def apply(trainer, actions, gradients=None):
    """Stage changes per matrix, then commit them together. Optimizer state is untouched."""
    if not isinstance(actions, list) or len(actions) > 12:
        raise ValueError("a program is a list of up to 12 operations")
    views = wsp_views(trainer.net, trainer.cfg)
    staged, changes = {}, []
    for action in actions:
        if not isinstance(action, dict) or set(action) - {"op", "matrix", "layers", "heads", "rows", "cols", "value"}:
            raise ValueError("invalid action keys")
        op, amount = action["op"], action["value"]
        if type(amount) not in (int, float) or not abs(amount) <= torch.finfo(torch.float32).max:
            raise ValueError("value must be finite and representable in float32")
        for axis in ("rows", "cols"):
            if axis in action:
                span = action[axis]
                if not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span):
                    raise ValueError("index ranges have two integer bounds")
                if not 0 <= span[0] < span[1]:
                    raise ValueError("invalid slice bounds")
        for key, region in selections(action, trainer.cfg):
            if key not in staged:
                staged[key] = views[key].clone()
            if any(s.stop is not None and s.stop > n for s, n in zip(region, staged[key].shape)):
                raise ValueError("slice extends outside parameter")
            x = staged[key][region]
            prior = x.clone()
            if op == "scale":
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
            changes.append(dict(name=key, bounds=[list(s.indices(n)[:2]) for s, n in zip(region, staged[key].shape)],
                                op=op, size=x.numel(), delta_norm=(x-prior).norm().item(),
                                weight_norm=prior.norm().item()))
    for name, updated in staged.items():
        views[name].copy_(updated)
    return changes
