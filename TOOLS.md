# WeightSmith tools

WeightSmith exposes twelve operations for inspecting causal language models, testing interventions and editing weights. The [Hugging Face CLI](HUGGINGFACE.md) and [LM50 controller](experiments/README.md#what-kimi-sees) use the same [tool definitions](weightsmith_cli/_tool_specs.py). Each executor restricts the available actions and training access.

[Try a plan](#try-a-plan) · [Live calls](#live-calls) · [Tool reference](#tool-reference) · [Checkpoints and training](#checkpoints-and-training) · [LM50](#lm50-coaching)

## Try a plan

From a checkout with Python 3.10 or newer, run the following commands.

```bash
python -m pip install '.[hf]'
weightsmith tools
weightsmith experiment run examples/tools.yaml
```

The [example](examples/tools.yaml) loads Qwen3-0.6B once, scores the continuation `" Paris"` after `"The capital of France is"`, tests several explanations and tries two edits. The first run downloads about 1.5 GB. Add `--offline` for a cached model. Use `--json` for a machine-readable report.

A configuration can contain ordinary [edits](HUGGINGFACE.md#choose-weights), a list of `tools`, or both. Ordinary edits run first. Each call sees changes from previous calls in the same run. Only `wsp_low_rank_update`, `wsp_copy_circuit` and `wsp_optimize_subset` make lasting changes within an HF run. All other tools leave the current candidate intact.

Each edit reports the number of affected entries, the size of the change and before/after scores. A negative loss delta means the target continuation became more likely. WeightSmith reverses all changes in reverse order and checks that the original evaluation returns. Use `--save-model NEW_DIRECTORY` to keep a separate Safetensors checkpoint. A failed batch does not publish a checkpoint.

## Live calls

Save this as `session.yaml`.

```yaml
task: hf
model: Qwen/Qwen3-0.6B
prompt: "The capital of France is"
target: " Paris"
```

Run `weightsmith experiment run session.yaml --interactive`. The first JSON line contains the current score and the OpenRouter-compatible function definitions available for this session. Enter one JSON object per line and read the response before choosing the next call. For example, look for influential neurons, temporarily silence one, then compare two changes.

```jsonl
{"name":"wsp_find_features","args":{"layer":14,"pairs":[{"positive":"The capital of France is","negative":"The capital of Japan is"}],"limit":3}}
{"name":"wsp_ablate","args":{"matrix":"L14.w2","neurons":[149]}}
{"name":"wsp_parallel_trials","args":{"candidates":[[{"matrix":"L14.w2","neurons":[149],"op":"scale","value":0.9}],[{"matrix":"L14.w2","neurons":[149],"op":"scale","value":1.1}]]}}
```

Use `{"revert":true}` to discard the interactive calls and return to the state after any configured edits and tools. Invalid calls return an error and preserve previous successful edits. End input with Ctrl+D on Unix to get the final report and verified rollback. The session accepts at most 64 lines. File paths, model loading and permission to train come from the operator. An agent only needs the function schemas, calls and results.

`weightsmith tools --json` prints the complete catalog without loading a model. An interactive session advertises the subset available to it. The CLI itself makes no teacher calls.

## Tool reference

All indices are zero-based. Ranges use `[start, stop)`. Matrix names follow [WeightSmith's `x @ W` layout](HUGGINGFACE.md#choose-weights). A concrete name such as `L1.wo` selects one matrix. For edits and ablation use `matrix: wo` with `layers: [0, 1]` to select multiple blocks. Omitting the layer list on an unnumbered projection selects every matching block.

| Tool | Arguments and measurement |
|---|---|
| `wsp_search_weights` | Supply one `matrix` and optional `rows`, `cols` and `limit`. Rank entries by absolute magnitude or choose `axis: row` or `col` for RMS. `min_abs` and `max_abs` filter the statistic. Coordinates are absolute. |
| `wsp_rank_layers` | Supply `layers`. Bypass each decoder block separately and rank by absolute loss change on the same examples. A positive change means skipping the block hurt. |
| `wsp_ablate` | Zero selected weights for one evaluation. Use `wo` with `heads` for attention heads or `w2` with `neurons` for MLP neurons. |
| `wsp_activation_patch` | Provide `source`, `prompt`, `target` and `layer`. Replace the last prompt position’s post-block residual with the source prompt’s residual, optionally for specific `channels`. Compare the first target token’s loss and rank. |
| `wsp_trace_error` | Provide `prompt`, `target` and optional `layers`. Apply the final normalization and output head to intermediate residuals, then compare with the actual next-token prediction. Tied winners have a null top ID. |
| `wsp_find_features` | Supply a `layer` and `pairs` of `positive` and `negative` prompts. Rank MLP neurons by absolute mean activation difference at the last position before the down projection. Test candidate neurons with ablation. |
| `wsp_svd` | Inspect one `matrix` or window. Returns up to `k` singular directions with the strongest input and output coordinates, fraction of squared energy and effective rank (exponential entropy of normalized singular values). Exact CPU SVD is limited to 8,388,608 entries and a shorter side of at most 2,048. |
| `wsp_low_rank_update` | Add `value * left @ right` to each selected region. `value` defaults to 1. Factors have shapes `[rows, rank]` and `[rank, cols]` with rank 1–64. |
| `wsp_copy_circuit` | Copy between `source` and `destination` selectors for equally shaped regions of the same projection. Each selects one region. Set `from_reference: true` to copy from a compatible HF reference. |
| `wsp_compare` | Compare loss, changed parameter counts and displacement norms against a reference. Shared parameters count once. The HF report includes first-token prediction flips. |
| `wsp_optimize_subset` | Update only the selected weights using training gradients. See the access requirements below. Tied embeddings and output weights share storage. |
| `wsp_parallel_trials` | Provide `candidates` as a list of ordinary edit lists, up to 12 edits each. HF evaluates 2–20 candidates from the same current checkpoint, reports the lowest-loss index and leaves it unapplied. Ties go to the first candidate. |

HF plans and individual interactive calls have a 64 KiB limit. Probes use up to 128 tokens per text. Decoder probes target Qwen, Llama and Mistral-style blocks. Feature differences and intermediate predictions suggest hypotheses. Check the effect of an intervention on separate examples before claiming generalization.

## Checkpoints and training

This optional example needs a second model in memory. Save it as `subset.yaml` in the repository root.

```yaml
task: hf
model: Qwen/Qwen3-0.6B
reference: {model: Qwen/Qwen3-0.6B}
train_dataset: examples/continuations.jsonl
prompt: "The capital of Italy is"
target: " Rome"
tools:
  - name: wsp_optimize_subset
    args: {matrix: L27.w2, neurons: [2, 5], lr: 0.01, steps: 2}
  - name: wsp_compare
    args: {limit: 4}
```

```bash
weightsmith experiment run subset.yaml --allow-training --json
```

The HF optimizer requires both `--allow-training` and a separate `train_dataset` in the [JSONL format](HUGGINGFACE.md#score-your-own-examples). It rejects identical tokenized prompt and gold continuation pairs across training and scoring. Check for paraphrases and other overlap yourself. Each of 1–32 SGD steps uses mean gold-token loss over the training file. Gradients are computed for the selected tensors and only the chosen entries are updated. No momentum, weight decay or persistent optimizer state is involved.

A `reference` uses the same model options as the primary checkpoint. WeightSmith checks architecture, vocabulary, tokenization of scoring examples, weight layout and tying. Pass `--offline` to constrain both loads. Each parallel worker also uses one independent model copy. The default is two workers and the maximum is four. Budget about 2.4 GB per float32 Qwen3-0.6B copy plus runtime, temporary buffers and any gradients. Parallel trials can increase memory use even on a single GPU.

## LM50 coaching

The [OpenRouter controller](experiments/agent.py) and [worker](experiments/tools_lm50.py) use `lm50-tools-v3`. Deploy the same checkout to both. Existing circuit and QA studies keep their own protocols.

- Diagnostics inspect the current candidate. `wsp_compare` uses the original model at this pause. The worker uses only the visible training prefix, feedback contexts and explicit probe text.
- `wsp_apply`, low-rank updates, circuit copies and subset optimization each stage one complete candidate from the original weights. `wsp_parallel_trials` also starts each candidate at the original weights and stages the lowest-loss one, even when all candidates hurt. Only `wsp_finish` can select it for commit.
- Each candidate uses one of the existing three trial attempts. Calls are limited to 16 KiB. `wsp_revert` discards the candidate. Scores use the same feedback contexts.
- Only full-access coaching exposes `wsp_optimize_subset`. It applies a single step from the permitted frozen training gradient, equivalent to `subtract_gradient` on the selected region. Seed, no-gradient and norms-only sessions cannot call it. The worker never computes new gradients during a pause.
