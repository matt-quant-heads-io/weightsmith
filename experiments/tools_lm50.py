"""Read-only diagnostics and reversible trials for a paused BPE transformer.

Only training and feedback streams enter this object. A trial has a private network.
No generated source, file paths, optimizer steps or evaluator logs cross this API.
"""

import copy
import hashlib
import json
import math
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from wsp.model import wsp_views
from weightsmith_cli._diagnostics import Diagnostics, compare_parameters
from weightsmith_cli._updates import parallel
from .edits import apply
from .tool_specs import MAX_CALLS, MAX_TRIALS, STAGING, program, specs, validate


def load_tokenizer(data, manifest):
    from tokenizers import Tokenizer

    raw = (data / "tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer hash mismatch")
    tok = Tokenizer.from_str(raw.decode())
    if (tok.get_vocab_size(), tok.token_to_id("<|bos|>"), tok.token_to_id("<|eos|>")) != (
            manifest["vocab_size"], manifest["bos"], manifest["eos"]):
        raise ValueError("tokenizer vocabulary mismatch")
    return tok


def token_class(piece):
    if piece in ("<|eos|>", "<|bos|>"):
        return "boundary"
    if not piece.strip():
        return "whitespace"
    if piece.strip().isdigit():
        return "number"
    if piece.strip().isalpha():
        return "word_or_fragment"
    return "punctuation_or_other"


def stats(x):
    return dict(norm=x.norm().item(), rms=x.square().mean().sqrt().item(), max_abs=x.abs().max().item())


def trace(block, x):
    """Trace the actual block output and reconstruct its attention probabilities for diagnostics."""
    captured = {}

    def capture(key):
        def hook(module, args, result):
            captured[key] = result
        return hook

    hooks = [module.register_forward_hook(capture(key)) for key, module in
             [("packed", block.qkv), ("attention", block.proj), ("mlp", block.out)]]
    try:
        out = block(x)
    finally:
        for handle in hooks:
            handle.remove()
    _, t, d = x.shape
    width = d // block.h
    q, k, _ = captured["packed"].reshape(1, t, 3, block.h, width).unbind(2)
    q, k = (block.rot(F.rms_norm(v.transpose(1, 2), (width,))) for v in (q, k))
    logits = (q @ k.transpose(-1, -2)) / math.sqrt(width)
    mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
    probs = logits.masked_fill(mask, -torch.inf).softmax(-1)
    return out, probs[0], captured["attention"][0], captured["mlp"][0]


class LiveTools:
    def __init__(self, trainer, tokenizer, train, feedback, *, mode, snapshot=None,
                 train_curve=(), feedback_curve=(), advanced=True):
        self.tools = specs(mode, advanced=advanced)
        if (mode == "full") != (snapshot is not None):
            raise ValueError("only full access accepts a gradient snapshot")
        if snapshot is not None and snapshot.step != trainer.step - 1:
            raise ValueError("gradient snapshot is stale")
        self.base, self.current = trainer, trainer
        self.cfg, self.tok = trainer.cfg, tokenizer
        self.gradients = snapshot
        self.streams = {"train": train[:max(1, trainer.step) * trainer.tokens_per_step], "feedback": feedback}
        self.train_curve = [(r["step"], r["nats"]) for r in train_curve]
        self.feedback_curve = [dict(step=r["step"], before=r["before"], after=r.get("after"))
                               for r in feedback_curve]
        self.calls = self.trials = 0
        self.reference = None
        self.table = {}
        self.actions = []

    @torch.no_grad()
    def call(self, name, args):
        self.calls += 1
        try:
            if self.calls > MAX_CALLS:
                raise ValueError("tool budget exhausted")
            validate(self.tools, name, args)
            if name in ("wsp_history", "wsp_finish"):
                raise ValueError("controller-only operation")
            # Only exact allowlisted names in specs() can reach dispatch.
            if name in STAGING and name != "wsp_parallel_trials":
                result = self.wsp_apply(program(name, args))
            elif hasattr(self, name):
                result = getattr(self, name)(**args)
            else:
                net = self.current.net

                def encode(text, *, target=False):
                    ids = self.encode(text)
                    return ids if target else [self.cfg.bos_id] + ids

                lab = Diagnostics(
                    net,
                    wsp_views(net, self.cfg),
                    encode,
                    self.decode,
                    lambda: self.measure(self.current)["nats"],
                    lm50=True,
                )
                result = getattr(lab, name)(**args)
            result["weights"] = "trial" if self.current is not self.base else "original"
            json.dumps(result, allow_nan=False)
            return result
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OverflowError,
            FloatingPointError,
            RuntimeError,
        ) as e:
            return {"error": str(e)[:320]}

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def piece(self, i):
        if i not in self.table:
            self.table[i] = self.decode([i])
        return self.table[i]

    def encode(self, text, limit=96):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if not ids or len(ids) > min(limit, self.cfg.ctx-1):
            raise ValueError(f"provide 1 to {min(limit, self.cfg.ctx-1)} tokens")
        return ids

    def wsp_peek(self, split, offset=0, count=96):
        stream = self.streams[split]
        if offset >= len(stream):
            raise ValueError(f"offset must be below {len(stream)}")
        ids = stream[offset:offset+count].tolist()
        return dict(split=split, offset=offset, ids=ids, text=self.decode(ids), accessible_tokens=len(stream))

    def wsp_tokens(self, text=None, ids=None):
        if (text is None) == (ids is None):
            raise ValueError("provide one of text or ids")
        if text is not None:
            ids = self.encode(text, 128)
        if any(i >= self.cfg.vocab_size for i in ids):
            raise ValueError("ID outside vocabulary")
        return dict(ids=ids, text=self.decode(ids), pieces=[self.tok.id_to_token(i) for i in ids],
                    decoded=[self.piece(i) for i in ids])

    def wsp_info(self, layer=None, name=None):
        rows = {}
        for k, w in wsp_views(self.current.net, self.cfg).items():
            if (layer is None or k.startswith(f"L{layer}.")) and (name is None or name == k):
                rows[k] = dict(shape=list(w.shape), **stats(w))
        if not rows:
            raise ValueError("no matching matrix")
        return dict(config=asdict(self.cfg), update=self.base.step, matrices=rows,
                    accessible_tokens={k: len(v) for k, v in self.streams.items()})

    def window(self, x, name, row=0, col=0, rows=4, cols=8):
        if row >= x.shape[0] or col >= x.shape[1]:
            raise ValueError("window starts outside the matrix")
        result = dict(name=name, shape=list(x.shape), row=row, col=col, **stats(x),
                      window=x[row:row+rows, col:col+cols].tolist())
        if name.split(".")[-1] in ("wq", "wk", "wv", "wo"):
            axis = 0 if name.endswith(".wo") else 1
            result["head_norms"] = [w.norm().item() for w in x.split(self.cfg.d_head, dim=axis)]
        return result

    def wsp_inspect(self, name, **kw):
        return self.window(wsp_views(self.current.net, self.cfg)[name], name, **kw)

    def wsp_gradients(self, name, **kw):
        g = torch.from_numpy(self.gradients[name].copy())
        return dict(pre_update=self.base.step, **self.window(g, name, **kw))

    def wsp_curves(self, bins=32):
        width = max(1, math.ceil(len(self.train_curve) / bins))
        rows = []
        for i in range(0, len(self.train_curve), width):
            group = self.train_curve[i:i+width]
            rows.append([group[0][0], group[-1][0], sum(r[1] for r in group) / len(group)])
        return dict(train_columns=["start", "end", "mean_nats"], train=rows, feedback=self.feedback_curve)

    def wsp_eval(self, split="feedback", start=0, contexts=4):
        ctx = self.cfg.ctx
        stream = self.streams[split]
        if (start+contexts)*ctx > len(stream):
            raise ValueError(f"available contexts: {len(stream)//ctx}")
        targets = stream[start*ctx:(start+contexts)*ctx]
        losses = []
        t = self.current
        for x, y in t._batches(targets):
            with torch.autocast(device_type=t.device.type, dtype=torch.bfloat16, enabled=t.amp):
                logits = t.net(x)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
            losses.extend(loss.cpu().tolist())
        groups = {}
        for target, loss in zip(targets.tolist(), losses):
            groups.setdefault(token_class(self.piece(target)), []).append(loss)
        worst = []
        for i in np.argsort(losses)[-6:][::-1].tolist():
            prefix = targets[max(i-i % ctx, i-8):i].tolist()
            worst.append(dict(offset=start*ctx+i, prefix=self.decode(prefix), token=self.piece(int(targets[i])),
                              id=int(targets[i]), nats=losses[i]))
        mean = sum(losses)/len(losses)
        return dict(split=split, start=start, contexts=contexts, tokens=len(losses), nats=mean,
                    perplexity=math.exp(mean) if mean < 700 else None, worst=worst,
                    by_class={k: dict(count=len(v), nats=sum(v)/len(v)) for k, v in groups.items()})

    def top(self, logits, n):
        probs, indices = logits.softmax(-1).topk(n)
        return [[i, self.piece(i), p] for i, p in zip(indices.tolist(), probs.tolist())]

    def inputs(self, ids):
        return torch.tensor([[self.cfg.bos_id] + ids], device=self.base.device, dtype=torch.long)

    def wsp_probe(self, text, top=3):
        ids = self.encode(text)
        logits = self.current.net(self.inputs(ids))[0]
        losses = F.cross_entropy(logits[:-1], self.inputs(ids)[0, 1:], reduction="none").tolist()
        recent = [dict(pos=i, target=self.piece(ids[i]), nats=losses[i], top=self.top(logits[i], top))
                  for i in range(max(0, len(ids)-12), len(ids))]
        return dict(ids=ids, nats_per_token=losses, recent=recent, next=self.top(logits[-1], top))

    def wsp_lens(self, text, pos=None):
        ids = self.encode(text)
        pos = len(ids) if pos is None else pos
        if pos > len(ids):
            raise ValueError("position exceeds text length")
        net = self.current.net
        x = net.emb(self.inputs(ids[:pos]))
        layers = []
        for i, block in enumerate(net.blocks):
            x, attn, a, m = trace(block, x)
            logits = net.head(F.rms_norm(x[0, -1], (self.cfg.d_model,)))
            probs, src = attn[:, -1].max(-1)
            layers.append(dict(layer=i, top=self.top(logits, 3), attn_norm=a[-1].norm().item(),
                               mlp_norm=m[-1].norm().item(), residual_norm=x[0, -1].norm().item(),
                               head_sources=list(map(list, zip(src.tolist(), probs.tolist())))))
        return dict(pos=pos, sources=[self.piece(i) for i in [self.cfg.bos_id]+ids[:pos]],
                    target=self.piece(ids[pos]) if pos < len(ids) else None, layers=layers)

    def wsp_plot(self, kind, name="emb", text=None, layer=0, head=0):
        if kind == "weights":
            w = wsp_views(self.current.net, self.cfg)[name]
            size = tuple(min(n, 12) for n in w.shape)
            heat = F.adaptive_avg_pool2d(w.square()[None, None], size).sqrt()
            return dict(name=name, shape=list(w.shape), rms_grid=heat[0, 0].tolist())
        if not text:
            raise ValueError("include text")
        if kind == "loss":
            probe = self.wsp_probe(text, top=1)
            return dict(tokens=[self.piece(i) for i in probe["ids"]], nats=probe["nats_per_token"])
        if layer >= self.cfg.n_layer or head >= self.cfg.n_head:
            raise ValueError("invalid layer or head")
        ids = self.encode(text, 24)
        net = self.current.net
        x = net.emb(self.inputs(ids))
        for i in range(layer):
            x = net.blocks[i](x)
        _, attn, _, _ = trace(net.blocks[layer], x)
        return dict(
            tokens=[self.piece(i) for i in [self.cfg.bos_id] + ids],
            layer=layer,
            head=head,
            attention=attn[head].tolist(),
        )

    def measure(self, trainer):
        # Use the same four spread-out contexts on every trial, independent of full feedback NLL.
        ctx = self.cfg.ctx
        stream = self.streams["feedback"].reshape(-1, ctx)
        indices = np.linspace(0, len(stream) - 1, min(4, len(stream)), dtype=int)
        mode = trainer.net.training
        try:
            score = trainer.evaluate(stream[indices].reshape(-1))
        finally:
            trainer.net.train(mode)
        if not math.isfinite(score):
            raise ValueError("nonfinite feedback score")
        return dict(nats=score, contexts=indices.tolist(), tokens=len(indices) * ctx)

    def _copy(self, trainer):
        candidate = copy.copy(trainer)
        candidate.net = copy.deepcopy(trainer.net)
        candidate.muon = candidate.adam = None
        return candidate

    def wsp_ablate(self, **selector):
        candidate = self._copy(self.current)
        before = self.measure(self.current)
        changes = apply(candidate, [dict(selector, op="scale", value=0.0)])
        after = self.measure(candidate)
        return dict(
            before=before,
            ablated=after,
            delta=after["nats"] - before["nats"],
            regions=len(changes),
            changes=changes[:12],
        )

    def wsp_compare(self, limit=8):
        before, after = self.measure(self.base), self.measure(self.current)
        return dict(
            reference_score=before,
            current_score=after,
            delta=after["nats"] - before["nats"],
            **compare_parameters(self.current.net, self.base.net, limit),
        )

    def _reserve(self, count):
        if self.trials + count > MAX_TRIALS:
            raise ValueError("trial budget exhausted")
        self.trials += count
        if self.reference is None:
            self.reference = self.measure(self.base)

    def _trial(self, actions):
        candidate = self._copy(self.base)
        changes = apply(candidate, actions, self.gradients)
        score = self.measure(candidate)
        summary = dict(
            before=self.reference["nats"],
            after=score["nats"],
            delta_nats=score["nats"] - self.reference["nats"],
            feedback_contexts=score["contexts"],
            tokens=score["tokens"],
            regions=len(changes),
            changes=changes[:12],
            trials_left=MAX_TRIALS - self.trials,
        )
        json.dumps(summary, allow_nan=False)
        return candidate, summary

    def wsp_apply(self, actions):
        self._reserve(1)
        candidate, summary = self._trial(actions)
        self.current, self.actions = candidate, actions
        return summary

    def wsp_parallel_trials(self, candidates, workers=2):
        self._reserve(len(candidates))
        trials = parallel(candidates, workers, lambda: self._trial)
        winner = min(range(len(trials)), key=lambda i: trials[i][1]["after"])
        self.current, self.actions = trials[winner][0], candidates[winner]
        return dict(
            winner=winner, candidates=[score for _, score in trials], trials_left=MAX_TRIALS - self.trials
        )

    def wsp_revert(self):
        self.current, self.actions = self.base, []
        return dict(reverted=True)
