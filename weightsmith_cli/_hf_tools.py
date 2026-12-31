"""Run typed tool calls against one in-memory Hugging Face checkpoint."""

import copy
import inspect
import json
from contextlib import ExitStack

import torch
import torch.nn.functional as F

from ._diagnostics import Diagnostics, compare_parameters
from ._hf import evaluate
from ._tensors import WeightMap
from ._tool_specs import catalog, validate_call
from ._updates import add_factors, copy_region, parallel


def validate_plan(calls, training):
    if not isinstance(calls, list) or not 1 <= len(calls) <= 64:
        raise ValueError("tools must contain 1 to 64 calls")
    tools = catalog(training=training)
    for call in calls:
        if not isinstance(call, dict) or call.keys() - {"name", "args"}:
            raise ValueError("each tool call needs name and optional args")
        if call.get("name") == "wsp_optimize_subset" and not training:
            raise ValueError(
                "subset optimization requires --allow-training and train_dataset"
            )
        validate_call(tools, call.get("name"), call.get("args", {}))


def _score(model, tok, examples):
    metrics = evaluate(model, tok, examples)
    return {k: v for k, v in metrics.items() if k != "examples"}


def _optimize(model, weights, regions, training, lr, steps):
    """Differentiate only selected tensors. Write only selected slices, without momentum."""
    selected = {key: model.get_parameter(weights.sources[key]) for key, _ in regions}
    params = list(selected.values())
    if len(set(params)) != len(params):
        raise ValueError("choose only one view of a tied parameter")
    flags = [p.requires_grad for p in params]
    tokens = sum(len(options[gold]) for _, options, gold in training)
    trim = "logits_to_keep" in inspect.signature(model.forward).parameters
    losses = []
    try:
        for p in params:
            p.requires_grad_(True)
        for _ in range(steps):
            loss_sum = 0.0
            grads = {}
            for prompt, options, gold in training:
                target = options[gold]
                x = torch.tensor([prompt + target[:-1]], device=model.device)
                labels = torch.tensor(target, device=model.device)
                extra = {"logits_to_keep": len(target)} if trim else {}
                with torch.enable_grad():
                    logits = (
                        model(input_ids=x, use_cache=False, **extra)
                        .logits[0, -len(target) :]
                        .float()
                    )
                    loss = F.cross_entropy(logits, labels, reduction="sum") / tokens
                    if not torch.isfinite(loss):
                        raise ValueError("non-finite training loss")
                    raw = torch.autograd.grad(loss, params)
                loss_sum += float(loss.detach())
                for key, g in zip(selected, raw):
                    view = g
                    if g.ndim == 1:
                        view = g[:, None]
                    elif key in weights.transposed:
                        view = g.T
                    for i, (name, region) in enumerate(regions):
                        if key != name:
                            continue
                        if i not in grads:
                            grads[i] = view[region].float().clone()
                        else:
                            grads[i].add_(view[region].float())
                del raw, logits, loss, g, view
            for i, (key, region) in enumerate(regions):
                x = weights.views[key][region]
                x.copy_(x.float() - lr * grads[i])
                if not torch.isfinite(x).all():
                    raise ValueError("non-finite SGD update")
            losses.append(loss_sum)
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)
    return {"train_loss_before_step": losses, "training_tokens": tokens * steps}


class HFSession:
    def __init__(self, model, tok, examples, weights, *, reference=None, training=None):
        self.model, self.tok, self.examples, self.weights = (
            model,
            tok,
            examples,
            weights,
        )
        self.training = training
        self.reference = reference
        self.reference_weights = None
        if reference is not None:
            other, tokenizer, _ = reference
            self.reference_weights = WeightMap(other)
            if (
                type(other) != type(model)
                or tokenizer.get_vocab() != tok.get_vocab()
                or self.reference_weights.describe() != weights.describe()
            ):
                raise ValueError(
                    "reference must match architecture, vocabulary, tying and weight layout"
                )
        self.probes = Diagnostics(
            model, weights.views, self.encode, tok.decode, lambda: self.score()["loss"]
        )

    def encode(self, text, *, target=False):
        ids = self.tok.encode(text, add_special_tokens=False)
        limit = min(
            getattr(self.model.config, "max_position_embeddings", None) or 128, 128
        )
        vocab = min(
            self.model.get_input_embeddings().weight.shape[0],
            self.model.get_output_embeddings().weight.shape[0],
        )
        if not ids or len(ids) > limit or min(ids) < 0 or max(ids) >= vocab:
            raise ValueError(
                "probe text is empty, too long or outside the model vocabulary"
            )
        return ids

    def score(self):
        return _score(self.model, self.tok, self.examples)

    def wsp_compare(self, limit=8):
        if self.reference is None:
            raise ValueError("configure a reference checkpoint for wsp_compare")
        other, tok, metadata = self.reference
        delta = compare_parameters(self.model, other, limit)
        before = evaluate(other, tok, self.examples)
        after = evaluate(self.model, self.tok, self.examples)
        flips = sum(
            a["top_id"] != b["top_id"]
            for a, b in zip(before.pop("examples"), after.pop("examples"))
        )
        return dict(
            reference=metadata,
            reference_score=before,
            current_score=after,
            first_token_flips=flips,
            delta=after["loss"] - before["loss"],
            **delta,
        )

    def wsp_ablate(self, **selector):
        before = self.score()
        with self.weights.trial([dict(selector, op="set", value=0)]) as changes:
            after = self.score()
        return {
            "before": before,
            "ablated": after,
            "delta": after["loss"] - before["loss"],
            "regions": len(changes),
            "changes": changes[:16],
        }

    def wsp_parallel_trials(self, candidates, workers=2):
        before = self.score()

        def worker():
            private = copy.deepcopy(self.model)
            weights = WeightMap(private)

            def run(program):
                with weights.trial(program):
                    metrics = _score(private, self.tok, self.examples)
                return dict(**metrics, delta=metrics["loss"] - before["loss"])

            return run

        scores = parallel(candidates, workers, worker)
        winner = min(range(len(scores)), key=lambda i: scores[i]["loss"])
        return {
            "before": before,
            "candidates": scores,
            "winner": winner,
            "applied": False,
        }

    def _edit(self, name, args, save):
        weights = self.weights
        options = dict(args)
        before = self.score()
        info = {}
        if name == "wsp_copy_circuit":
            src = self.reference_weights if options.get("from_reference") else weights
            if src is None:
                raise ValueError("copy needs a configured reference checkpoint")
            sources = src.select(options["source"])
            regions = weights.select(options["destination"])
            if len(sources) != 1 or len(regions) != 1:
                raise ValueError("select one region on each side of a copy")
            sk, sr = sources[0]
        elif name == "wsp_low_rank_update":
            factors = {
                key: options.pop(key)
                for key in ("left", "right", "value")
                if key in options
            }
            regions = weights.select(options)
        else:
            lr = options.pop("lr")
            steps = options.pop("steps", 1)
            regions = weights.select(options)
        snapshots = [save(key, region) for key, region in regions]
        if name == "wsp_copy_circuit":
            dest = regions[0][0]
            if weights.heads.get(dest) != src.heads.get(sk):
                raise ValueError("incompatible head layouts")
            copy_region(
                snapshots[0][0],
                src.views[sk][sr],
                weights.projections.get(dest),
                src.projections.get(sk),
            )
        elif name == "wsp_low_rank_update":
            for x, _ in snapshots:
                add_factors(x, **factors)
        else:
            if not self.training:
                raise ValueError("provide separate training examples")
            info = _optimize(self.model, weights, regions, self.training, lr, steps)
        changes = [
            weights.change(key, region, prior, name)
            for (key, region), (_, prior) in zip(regions, snapshots)
        ]
        after = self.score()
        return dict(
            before=before,
            after=after,
            delta=after["loss"] - before["loss"],
            regions=len(changes),
            changes=changes[:16],
            **info,
        )

    def interact(self, stream, stack):
        """One response per input. A failed call rolls back only its own writes."""

        def emit(data):
            print(json.dumps(data, allow_nan=False), flush=True)

        tools = catalog(training=self.training is not None)
        if self.reference is None:
            del tools["wsp_compare"]
            del tools["wsp_copy_circuit"]["parameters"]["properties"]["from_reference"]
        emit(
            {
                "ready": True,
                "score": self.score(),
                "tools": [{"type": "function", "function": f} for f in tools.values()],
            }
        )
        history = []
        live = stack.enter_context(ExitStack())
        for _ in range(64):
            line = stream.readline(65537)
            if not line:
                break
            if len(line) > 65536:
                raise ValueError("tool line exceeds 64 KiB")
            try:
                call = json.loads(line)
                if (
                    isinstance(call, dict)
                    and set(call) == {"revert"}
                    and call["revert"] is True
                ):
                    live.close()
                    history.clear()
                    emit({"reverted": True, "score": self.score()})
                    continue
                if not isinstance(call, dict) or call.keys() - {"name", "args"}:
                    raise ValueError("expected name and optional args")
                name, args = call.get("name"), call.get("args", {})
                validate_call(tools, name, args)
                with ExitStack() as trial:
                    save = trial.enter_context(self.weights.transaction())
                    result = self.call(name, args, save)
                    record = {"name": name, "args": args, "result": result}
                    emit(record)
                    live.callback(trial.pop_all().close)
                    history.append(record)
            except (
                ValueError,
                TypeError,
                RuntimeError,
                OverflowError,
                RecursionError,
            ) as exc:
                emit({"error": str(exc)[:320]})
        return history

    def call(self, name, args, save):
        if name in ("wsp_low_rank_update", "wsp_copy_circuit", "wsp_optimize_subset"):
            return self._edit(name, args, save)
        if name in ("wsp_compare", "wsp_ablate", "wsp_parallel_trials"):
            return getattr(self, name)(**args)
        return getattr(self.probes, name)(**args)
