"""Bounded, read-only tensor and decoder probes. No file or gradient access."""

import math
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F

from ._tensors import _indices, _span


def _output(value):
    return value[0] if isinstance(value, tuple) else value


@contextmanager
def _hook(module, fn, *, before=False):
    handle = (
        module.register_forward_pre_hook(fn)
        if before
        else module.register_forward_hook(fn)
    )
    try:
        yield
    finally:
        handle.remove()


def _window(views, matrix, rows=None, cols=None):
    if matrix not in views:
        raise ValueError("use one concrete matrix name, e.g. L0.wo")
    tensor = views[matrix]
    r, c = (
        _span({axis + "s": bounds} if bounds is not None else {}, axis, n)
        for axis, bounds, n in zip(("row", "col"), (rows, cols), tensor.shape)
    )
    return tensor[r, c], r.start, c.start


def _search(
    views, *, matrix, axis="weight", limit=8, min_abs=0, max_abs=None, **bounds
):
    x, r, c = _window(views, matrix, **bounds)
    if min_abs < 0 or (max_abs is not None and min_abs > max_abs):
        raise ValueError("expected 0 <= min_abs <= max_abs")
    # Stream large embeddings rather than sorting the whole vocabulary.
    if axis == "weight":
        step = max(1, 1048576 // x.shape[1])
        batches = (
            (block.float().reshape(-1), i * step * x.shape[1])
            for i, block in enumerate(x.split(step))
        )
    else:
        dim = 1 if axis == "row" else 0
        rms = torch.linalg.vector_norm(x, dim=dim, dtype=torch.float32) / math.sqrt(
            x.shape[dim]
        )
        batches = [(rms, 0)]
    found = []
    for values, start in batches:
        scores = values.abs()
        if not torch.isfinite(scores).all():
            raise ValueError("non-finite weights")
        valid = scores >= min_abs
        if max_abs is not None:
            valid &= scores <= max_abs
        top, indices = scores.masked_fill(~valid, -1).topk(min(limit, len(scores)))
        for score, i, v in zip(
            top.tolist(), indices.tolist(), values[indices].tolist()
        ):
            if score < 0:
                break
            idx = i + start
            if axis == "weight":
                row, col = divmod(idx, x.shape[1])
                item = {"row": row + r, "col": col + c, "value": v}
            else:
                item = {axis: idx + (r if axis == "row" else c), "rms": v}
            found.append((score, item))
        found = sorted(found, key=lambda pair: -pair[0])[:limit]
    return {"matrix": matrix, "axis": axis, "matches": [p[1] for p in found]}


def _svd(views, *, matrix, k=3, **bounds):
    x, r, c = _window(views, matrix, **bounds)
    if min(x.shape) > 2048 or x.numel() > 8_388_608:
        raise ValueError(
            "SVD window too large. Use at most 8M entries and a shorter side of at most 2048."
        )
    # Exact thin SVD on CPU also supports half-precision checkpoints.
    u, s, vh = torch.linalg.svd(x.float().cpu(), full_matrices=False)
    if not s[0]:
        return {"matrix": matrix, "effective_rank": 0, "directions": []}
    p = s.double() / s.double().sum()
    rank = float(torch.exp(-torch.special.xlogy(p, p).sum()))
    energy = p.square() / p.square().sum()

    def strongest(vec, offset):
        return [
            [offset + i, float(vec[i])]
            for i in vec.abs().topk(min(5, len(vec))).indices.tolist()
        ]

    return {
        "matrix": matrix,
        "effective_rank": rank,
        "directions": [
            {
                "singular_value": float(s[i]),
                "energy_fraction": float(energy[i]),
                "inputs": strongest(u[:, i], r),
                "outputs": strongest(vh[i], c),
            }
            for i in range(min(k, len(s)))
            if s[i] > 0
        ],
    }


def compare_parameters(net, reference, limit=8):
    """Count shared parameters once. Accumulate in chunks for large embedding tables."""
    a, b = dict(net.named_parameters()), dict(reference.named_parameters())
    if type(net) != type(reference) or a.keys() != b.keys():
        raise ValueError("incompatible checkpoint architectures or tied parameters")
    rows = []
    for name, w in a.items():
        other = b[name]
        if w.shape != other.shape:
            raise ValueError(f"shape mismatch for {name}")
        size = (
            max(1, 1_048_576 // max(1, w.numel() // max(1, w.size(0)))) if w.ndim else 1
        )
        count, squares = 0, 0.0
        for left, right in zip(
            torch.atleast_1d(w).split(size), torch.atleast_1d(other).split(size)
        ):
            delta = left.float() - right.to(left.device, dtype=torch.float32)
            count += int(delta.count_nonzero())
            squares += float(delta.norm()) ** 2
        if count:
            rows.append(
                {"parameter": name, "changed": count, "delta_norm": math.sqrt(squares)}
            )
    rows.sort(key=lambda row: -row["delta_norm"])
    return {
        "changed": sum(row["changed"] for row in rows),
        "changed_tensors": len(rows),
        "delta_norm": math.sqrt(sum(row["delta_norm"] ** 2 for row in rows)),
        "largest": rows[:limit],
    }


class Diagnostics:
    """Model-specific input and scoring adapters keep evaluation splits with the caller."""

    def __init__(self, net, views, encode, decode, score, *, lm50=False):
        self.net, self.views = net, views
        self.encode, self.decode, self.score = encode, decode, score
        self.lm50 = lm50
        self.decoder = net if lm50 else getattr(net, "model", None)
        self.blocks = getattr(self.decoder, "blocks" if lm50 else "layers", None)

    def _layers(self, indices=None):
        if self.blocks is None or not len(self.blocks):
            raise ValueError(
                "decoder probes require ByteGPT or a model with model.layers"
            )
        if indices is None:
            return list(range(len(self.blocks)))
        return _indices(indices, len(self.blocks), "layers")

    def _forward(self, prompt):
        ids = self.encode(prompt)
        if not ids or len(ids) > 128:
            raise ValueError("probe must contain 1 to 128 tokens")
        x = torch.tensor([ids], device=next(self.net.parameters()).device)
        if self.lm50:
            return self.net(x)[0, -1].float()
        return self.net(input_ids=x, use_cache=False).logits[0, -1].float()

    def _prediction(self, logits, token):
        logits = logits.float()
        top = logits.topk(2)
        first = int(top.indices[0]) if top.values[0] > top.values[1] else None
        return {
            "top_id": first,
            "top_token": self.decode([first]) if first is not None else None,
            "target_rank": 1 + int((logits > logits[token]).sum()),
            "loss": float(-logits.log_softmax(-1)[token]),
        }

    def _target(self, text):
        ids = self.encode(text, target=True)
        if not ids:
            raise ValueError("empty target")
        return ids[0]

    def wsp_search_weights(self, **args):
        return _search(self.views, **args)

    def wsp_svd(self, **args):
        return _svd(self.views, **args)

    def wsp_rank_layers(self, layers):
        layers = self._layers(layers)

        def skip(_module, args, output):
            if isinstance(output, tuple):
                return (args[0], *output[1:])
            return args[0]

        before = self.score()
        results = []
        for i in layers:
            with _hook(self.blocks[i], skip):
                score = self.score()
            results.append({"layer": i, "loss": score, "delta": score - before})
        return {
            "baseline": before,
            "ranking": sorted(results, key=lambda x: -abs(x["delta"])),
        }

    def wsp_activation_patch(self, source, prompt, target, layer, channels=None):
        self._layers([layer])
        token = self._target(target)
        donor = []

        def capture(_module, _args, out):
            donor.append(_output(out)[:, -1].clone())

        def patch(_module, _args, out):
            x = _output(out).clone()
            selected = (
                slice(None)
                if channels is None
                else _indices(channels, x.shape[-1], "channels")
            )
            x[:, -1, selected] = donor[0][:, selected]
            return (x, *out[1:]) if isinstance(out, tuple) else x

        block = self.blocks[layer]
        with _hook(block, capture):
            self._forward(source)
        before = self._prediction(self._forward(prompt), token)
        with _hook(block, patch):
            after = self._prediction(self._forward(prompt), token)
        return {
            "layer": layer,
            "target_id": token,
            "before": before,
            "patched": after,
            "delta": after["loss"] - before["loss"],
        }

    def wsp_trace_error(self, prompt, target, layers=None):
        indices = self._layers(layers)
        token = self._target(target)
        norm = (
            (lambda x: F.rms_norm(x, (x.shape[-1],)))
            if self.lm50
            else getattr(self.decoder, "norm", None)
        )
        if norm is None:
            raise ValueError("logit lens requires a final decoder norm")
        head = self.net.head if self.lm50 else self.net.get_output_embeddings()
        states = {}

        def capture(i):
            def save(_module, _args, out):
                states[i] = _output(out)[0, -1].clone()

            return save

        with ExitStack() as stack:
            for i in indices:
                stack.enter_context(_hook(self.blocks[i], capture(i)))
            final = self._prediction(self._forward(prompt), token)
        trace = [
            dict(layer=i, **self._prediction(head(norm(states[i])), token))
            for i in sorted(indices)
        ]
        return {
            "target_id": token,
            "target_token": self.decode([token]),
            "layers": trace,
            "final": final,
        }

    def wsp_find_features(self, layer, pairs, limit=8):
        self._layers([layer])
        block = self.blocks[layer]
        module = (
            block.out
            if self.lm50
            else getattr(getattr(block, "mlp", None), "down_proj", None)
        )
        if module is None:
            raise ValueError("feature search requires an MLP down projection")
        activations = []

        def capture(_module, args):
            activations.append(args[0][0, -1].float().clone())

        with _hook(module, capture, before=True):
            for pair in pairs:
                for side in ("positive", "negative"):
                    self._forward(pair[side])
        x = torch.stack(activations)
        differences = x[::2] - x[1::2]
        mean = differences.mean(0)
        indices = mean.abs().topk(min(limit, len(mean))).indices.tolist()
        return {
            "layer": layer,
            "pairs": len(pairs),
            "features": [
                {
                    "neuron": i,
                    "mean_difference": float(mean[i]),
                    "positive_pairs": int((differences[:, i] > 0).sum()),
                }
                for i in indices
            ],
        }
