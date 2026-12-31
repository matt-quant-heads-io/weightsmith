"""Optional Hugging Face causal LM experiments. No model-defined Python."""

import inspect
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ._inference import integer
from ._tensors import WeightMap

QWEN = "Qwen/Qwen3-0.6B"
QWEN_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
_OPTIONS = {"model", "revision", "init", "seed", "device", "dtype", "offline"}


def load_model(options, *, tokenizer=False):
    if options.keys() - _OPTIONS:
        raise ValueError("unknown Hugging Face model option")
    name = options.get("model", QWEN)
    revision = options.get("revision")
    init = options.get("init", "pretrained")
    seed = integer(options.get("seed", 0), 0, 2**32 - 1, "seed")
    dtype = options.get("dtype", "float32")
    device = options.get("device", "cpu")
    offline = options.get("offline", False)
    if not isinstance(name, str) or not name.strip() or "://" in name:
        raise ValueError("model must be a Hugging Face ID or local directory")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("revision must be a branch, tag or commit string")
    if not isinstance(offline, bool):
        raise TypeError("offline must be true or false")
    if init not in ("pretrained", "random", "zero"):
        raise ValueError("init must be pretrained, random or zero")
    if dtype not in ("float32", "bfloat16", "float16"):
        raise ValueError("dtype must be float32, bfloat16 or float16")
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be cpu, cuda or mps")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")

    local = Path(name).is_dir()
    if local and revision is not None:
        raise ValueError("revision applies only to Hub models")
    if not local and name == QWEN and revision is None:
        revision = QWEN_REVISION
    source = {
        "revision": revision,
        "trust_remote_code": False,
        "local_files_only": offline or local,
        "token": False,
    }
    cfg = AutoConfig.from_pretrained(name, **source)
    if cfg.is_encoder_decoder or getattr(cfg, "quantization_config", None) is not None:
        raise ValueError("use an unquantized decoder-only causal LM")
    # Fetch every file from the same commit even if the caller named a branch.
    if not local:
        source["revision"] = getattr(cfg, "_commit_hash", None) or revision
    precision = getattr(torch, dtype)
    if init == "pretrained":
        model, info = AutoModelForCausalLM.from_pretrained(
            name,
            config=cfg,
            dtype=precision,
            use_safetensors=True,
            output_loading_info=True,
            **source,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("checkpoint has missing or mismatched weights")
    else:
        # Seed construction on CPU without changing the caller's RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = AutoModelForCausalLM.from_config(
                cfg, dtype=precision, trust_remote_code=False
            )
        if init == "zero":
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
    model.eval().requires_grad_(False).to(device)
    # A device transfer can replace shared Parameter objects.
    model.tie_weights()
    tok = AutoTokenizer.from_pretrained(name, **source) if tokenizer else None
    metadata = {
        "model": name,
        "architecture": type(model).__name__,
        "revision": source["revision"],
        "init": init,
        "seed": seed if init == "random" else None,
        "device": device,
        "dtype": dtype,
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    return model, tok, metadata


def _examples(config, directory):
    if "dataset" in config:
        dataset = config.pop("dataset")
        if "prompt" in config or "target" in config:
            raise ValueError("choose dataset or prompt and target")
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset must be a local JSONL path")
        path = directory / dataset
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if not rows:
            raise ValueError("dataset contains no examples")
    else:
        rows = [
            {"prompt": config.pop("prompt", None), "target": config.pop("target", None)}
        ]
    for i, row in enumerate(rows, 1):
        if (
            not isinstance(row, dict)
            or row.keys() - {"prompt", "target", "choices"}
            or any(
                not isinstance(row.get(k), str) or not row[k]
                for k in ("prompt", "target")
            )
        ):
            raise ValueError(f"example {i} needs nonempty prompt and target strings")
        if "choices" in row:
            choices = row["choices"]
            if (
                not isinstance(choices, list)
                or not 2 <= len(choices) <= 32
                or not all(isinstance(c, str) and c for c in choices)
                or len(set(choices)) != len(choices)
                or row["target"] not in choices
            ):
                raise ValueError(
                    f"example {i} needs 2–32 distinct choices including the target"
                )
    return rows


def _encode(model, tok, rows):
    """Tokenize literal continuations separately, preserving leading spaces."""
    maximum = min(2048, getattr(model.config, "max_position_embeddings", None) or 2048)
    inputs = model.get_input_embeddings().weight.shape[0]
    outputs = model.get_output_embeddings().weight.shape[0]

    def ids(text, limit):
        tokens = tok.encode(text, add_special_tokens=False)
        if not tokens or min(tokens) < 0 or max(tokens) >= limit:
            raise ValueError(
                "empty or out-of-range tokens, check the model and tokenizer"
            )
        return tokens

    examples = []
    for i, row in enumerate(rows, 1):
        prompt = ids(row["prompt"], inputs)
        choices = row.get("choices", [row["target"]])
        targets = [ids(text, min(inputs, outputs)) for text in choices]
        if any(len(t) > 128 or len(prompt) + len(t) > maximum for t in targets):
            raise ValueError(
                f"example {i} exceeds {maximum} total tokens or 128 target tokens"
            )
        examples.append((prompt, targets, choices.index(row["target"])))
    return examples


@torch.inference_mode()
def evaluate(model, tok, examples):
    """Teacher-forced next-token loss on the continuation only, one option at a time."""
    total_loss, total_tokens, hits, correct, questions = 0.0, 0, 0, 0, 0
    results = []
    device = model.device
    trim = "logits_to_keep" in inspect.signature(model.forward).parameters
    for prompt, options, gold in examples:
        item, losses = {}, []
        for j, target in enumerate(options):
            # The final prompt token predicts target[0]. Never score the prompt itself.
            inputs = torch.tensor([prompt + target[:-1]], device=device)
            labels = torch.tensor(target, device=device)
            extra = {"logits_to_keep": len(target)} if trim else {}
            out = model(input_ids=inputs, use_cache=False, **extra)
            logits = out.logits[0, -len(target) :].float()
            loss = (
                F.cross_entropy(logits, labels, reduction="none").cpu().double().sum()
            )
            if not torch.isfinite(loss):
                raise ValueError(
                    "model returned non-finite loss, try float32 or a smaller edit"
                )
            losses.append(loss.item() / len(target))
            if j == gold:
                top = logits.topk(2, dim=-1)
                unique = top.values[:, 0] > top.values[:, 1]
                pred = top.indices[:, 0]
                first = int(pred[0]) if unique[0] else None
                total_loss += loss.item()
                total_tokens += len(target)
                hits += int(((pred == labels) & unique).sum())
                item.update(
                    loss=losses[j],
                    top_id=first,
                    top_token=tok.decode([first]) if first is not None else None,
                )
            del out, logits
        if len(options) > 1:
            winners = [i for i, n in enumerate(losses) if n == min(losses)]
            winner = winners[0] if len(winners) == 1 else None
            correct += winner == gold
            questions += 1
            item.update(choice_losses=losses, predicted=winner, gold=gold)
        results.append(item)
    return {
        "loss": total_loss / total_tokens,
        "tokens": total_tokens,
        "token_accuracy": hits / total_tokens,
        "choice_accuracy": correct / questions if questions else None,
        "examples": results,
    }


@contextmanager
def _destination(path):
    """Expose a saved checkpoint only after evaluation and rollback succeed."""
    if path is None:
        yield None
        return
    if path.exists() or path.is_symlink():
        raise ValueError("choose a new directory for --save-model")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        yield staged
        if path.exists() or path.is_symlink():
            raise ValueError("the output directory was created during the run")
        staged.rename(path)


def _resolve_model(config, directory):
    name = config.get("model")
    if isinstance(name, str) and name.startswith(("./", "../")):
        config["model"] = str((directory / name).resolve())


def _pairs(examples):
    return {(tuple(prompt), tuple(options[gold])) for prompt, options, gold in examples}


def experiment(
    config, directory, save_model=None, *, demo=False, allow_training=False, stream=None
):
    config = dict(config)
    edits = config.pop("edits", None)
    calls = config.pop("tools", None)
    reference = config.pop("reference", None)
    train_file = config.pop("train_dataset", None)
    use_tools = calls is not None or stream is not None
    if not demo and (edits is not None or not use_tools):
        WeightMap.validate(edits)
    if use_tools:
        from ._hf_tools import HFSession, validate_plan

        if calls is not None:
            validate_plan(calls, allow_training and train_file is not None)
    if train_file is not None and not allow_training:
        raise ValueError("train_dataset needs --allow-training")
    if (reference is not None or train_file is not None) and not use_tools:
        raise ValueError("reference and train_dataset require tools")
    rows = _examples(config, directory)
    _resolve_model(config, directory)
    if reference is not None:
        if not isinstance(reference, dict) or "model" not in reference:
            raise ValueError("reference must specify a model")
        reference = dict(reference)
        _resolve_model(reference, directory)
        if config.get("offline"):
            reference["offline"] = True
    if save_model is not None and (save_model.exists() or save_model.is_symlink()):
        raise ValueError("choose a new directory for --save-model")
    model, tok, metadata = load_model(config, tokenizer=True)
    weights = WeightMap(model)
    examples = _encode(model, tok, rows)
    if demo:
        # Silence the readout for the first target token, even on a tied LM.
        output = model.get_output_embeddings()
        if not isinstance(output, torch.nn.Linear):
            raise ValueError("the demo requires a linear language model head")
        key = next(n for n, m in model.named_modules() if m is output)
        token = examples[0][1][0][0]
        edits = [
            {
                "matrix": key + ".weight",
                "cols": [token, token + 1],
                "op": "scale",
                "value": 0,
            }
        ]
    results = []
    if use_tools:
        training = None
        if train_file is not None:
            training = _encode(
                model, tok, _examples({"dataset": train_file}, directory)
            )
            if _pairs(training) & _pairs(examples):
                raise ValueError("training and scoring examples overlap")
        other = None
        if reference is not None:
            other = load_model(reference, tokenizer=True)
            if _encode(other[0], other[1], rows) != examples:
                raise ValueError("reference tokenization differs on scoring examples")
        session = HFSession(
            model, tok, examples, weights, reference=other, training=training
        )
    baseline = evaluate(model, tok, examples)
    with _destination(save_model) as destination:
        with ExitStack() as stack:
            changes = stack.enter_context(weights.trial(edits)) if edits else []
            if calls:
                save = stack.enter_context(weights.transaction())
                for call in calls:
                    name, args = call["name"], call.get("args", {})
                    result = session.call(name, args, save)
                    json.dumps(result, allow_nan=False)
                    results.append({"name": name, "args": args, "result": result})
            if stream is not None:
                results.extend(session.interact(stream, stack))
            edited = evaluate(model, tok, examples)
            if destination is not None:
                model.save_pretrained(destination, safe_serialization=True)
                tok.save_pretrained(destination)
        if evaluate(model, tok, examples) != baseline:
            raise ValueError("evaluation after rollback did not match the baseline")
    return {
        "task": "hf",
        **metadata,
        "tied": weights.tied,
        "edits": changes,
        **(
            {"tools": results, "training_enabled": train_file is not None}
            if use_tools
            else {}
        ),
        "baseline": baseline,
        "edited": edited,
        "loss_delta": edited["loss"] - baseline["loss"],
        "rollback_verified": True,
        "saved_model": str(save_model) if save_model else None,
    }


def report(result):
    print(
        f"{result['model']} · {result['architecture']} · {result['parameter_count']:,} parameters"
    )
    print(f"{result['init']} · {result['device']} · {result['dtype']}")
    for group in result["tied"]:
        print("Shared weights   " + " ↔ ".join(group))
    if "shapes" in result:
        for key, (rows, cols) in result["shapes"].items():
            count = result["heads"].get(key)
            annotation = f"   {count} heads" if count else ""
            print(
                f"{key:20} {rows:6} × {cols:<6}   {result['parameters'][key]}{annotation}"
            )
    elif "values" in result:
        print(f"{result['matrix']}  {result['shape']}  {result['parameter']}")
        if result["head_count"]:
            print(f"{result['head_count']} heads")
        print(f"Window from [{result['row']},{result['col']}]")
        for row in result["values"]:
            print("  ".join(f"{v:g}" for v in row))
    else:
        for edit in result["edits"]:
            r, c = edit["rows"], edit["cols"]
            print(
                f"{edit['matrix']}[{r[0]}:{r[1]}, {c[0]}:{c[1]}]  {edit['op']} {edit['value']:g}  "
                f"{edit['changed']:,}/{edit['size']:,} changed   ‖ΔW‖ {edit['delta_norm']:.5g}"
            )
        for call in result.get("tools", []):
            print(
                call["name"],
                json.dumps(call["result"], ensure_ascii=False, allow_nan=False),
            )
        for phase in ("baseline", "edited"):
            m = result[phase]
            summary = f"{phase.title():10}  {m['loss']:.5f} nats/token   {m['token_accuracy']:.1%} token accuracy"
            if m["choice_accuracy"] is not None:
                summary += f"   {m['choice_accuracy']:.1%} choice accuracy"
            if len(m["examples"]) == 1:
                summary += f"   top token {m['examples'][0]['top_token']!r}"
            print(summary)
        print(f"Δ loss {result['loss_delta']:+.5f} nats/token · rollback verified")
        if result["saved_model"]:
            print(f"Saved edited copy to {result['saved_model']}")
