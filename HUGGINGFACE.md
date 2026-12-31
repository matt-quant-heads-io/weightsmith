# Edit a Hugging Face language model

WeightSmith loads a causal language model, scores its predictions, changes
selected weights and repeats the evaluation. It then restores the weights
and checks the original results. The default path uses inference only.
The optional [subset optimizer](TOOLS.md#checkpoints-and-training) requires
`--allow-training` and a separate training file.

[First edit](#first-edit) · [Inspect](#inspect-a-checkpoint) · [Run an experiment](#run-an-experiment) · [Selectors](#choose-weights) · [Scoring](#score-your-own-examples) · [Export](#save-an-edited-checkpoint)

## First edit

Use Python 3.10+ in a fresh environment. This installs the CLI with PyTorch,
Transformers and Safetensors. From a checkout, use `python -m pip install '.[hf]'`.

```bash
python -m pip install 'weightsmith-sdk[hf] @ https://github.com/matt-quant-heads-io/weightsmith/archive/refs/tags/v0.4.0.zip'
weightsmith demo hf
```

The default is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca),
pinned to a specific Hub revision. The first run downloads about 1.5 GB to the
Hugging Face cache. Its 596,049,920 parameters occupy about 2.4 GB in float32,
plus runtime and temporary storage. Use `--offline` after caching the files.

The demo zeros the output column for the first token of the target. Qwen
shares this column with the corresponding input embedding. Both views change
together. This sets one logit to zero, so the token can still win.

| CPU run for “The capital of France is” | Top token | Loss on `" Paris"` in nats |
|---|---|---:|
| Pretrained | `" Paris"` | 0.42020 |
| After zeroing `head[:, 12095]` | `" located"` | 16.84933 |
| After rollback | `" Paris"` | 0.42020 |

This illustrates one edit on one example. Scores may vary with hardware and
precision. Try changing the prompt and target together.

```bash
weightsmith demo hf --prompt "The capital of Japan is" --target " Tokyo" --offline
```

## Inspect a checkpoint

```bash
weightsmith inspect hf --offline
weightsmith inspect hf L0.wk --row 0 --col 128 --rows 2 --cols 4 --offline
weightsmith inspect hf L0.wq --init random --seed 17 --json
weightsmith inspect hf head --init zero --json
```

Without a matrix name, `inspect` lists shapes, native parameter names, head
counts and shared weights. With a name, it returns a window of up to 32 × 32
entries. Offsets are zero-based. Both short and native names work.

| CLI flag | Experiment field | Meaning |
|---|---|---|
| `--model` | `model` | Public Hub ID or local model directory. Default `Qwen/Qwen3-0.6B`. |
| `--revision` | `revision` | Hub commit, tag or branch. Prefer a commit for reproducibility. |
| `--init` | `init` | `pretrained` loads Safetensors. `random` uses the architecture’s initializer. `zero` zeros every parameter, including norms and biases. |
| `--seed` | `seed` | Random initialization seed, default 0. |
| `--device` | `device` | `cpu` by default. `cuda` and `mps` require a compatible PyTorch build and device. |
| `--dtype` | `dtype` | `float32` by default. `bfloat16` and `float16` depend on device support. |
| `--offline` | `offline` | Only local or cached files. On `experiment run` the flag overrides the configuration. |

Random and zero initialization need the architecture configuration. Evaluation
also needs the tokenizer. Neither mode downloads pretrained parameters.
All-zero initialization can give tied logits and inactive layers. The model's
non-parameter buffers, such as rotary frequencies, stay intact.

## Run an experiment

Use [advanced tools](TOOLS.md) for diagnostic probes, low-rank updates,
checkpoint comparisons and parallel trials. A plan can contain `tools` alone
or run them after `edits`. Add `--interactive` for a live JSON session.

To replay a [playground](https://matt-quant-heads-io.github.io/weightsmith/) edit
on the full model, choose **Export edit**, save `edit.json` and run
`weightsmith experiment run edit.json` from the download directory.
The file specifies the same model revision, target prompt and single weight.
The six other puzzle prompts stay in the playground.

In a [repository checkout](https://github.com/matt-quant-heads-io/weightsmith),
try the [two-layer example](examples/qwen.yaml) on [two prompts](examples/continuations.jsonl).

```bash
weightsmith experiment run examples/qwen.yaml --json
```

With just the installed CLI, save the following as `edit.yaml` and run
`weightsmith experiment run edit.yaml`. JSON works too.

```yaml
task: hf
model: Qwen/Qwen3-0.6B
prompt: "The capital of France is"
target: " Paris"
edits:
  - {matrix: wo, layers: [0, 1], heads: [0], op: scale, value: 0}
```

This zeros the contribution of attention head 0 in blocks 0 and 1.
On Qwen3-0.6B, each selection spans 128 rows and 1,024 columns. The report
shows the affected region, number of changed entries, norm of the change,
baseline and edited losses, and the result of rollback. Positive `loss_delta`
means the target became less likely. Add `--json` for per-example results.

## Choose weights

WeightSmith uses `x @ W` for linear maps. A PyTorch `nn.Linear.weight` of
shape `[out, in]` appears as `[in, out]` even when addressed by native name.
Embedding tables retain `[vocabulary, hidden]` order. One-dimensional
parameters appear as column vectors. Other two-dimensional tensors retain
their stored orientation.

| Name | Parameter in Qwen block 0 | Selection |
|---|---|---|
| `emb`, `head` | `model.embed_tokens.weight`, `lm_head.weight` | Token rows, output columns |
| `L0.wq` | `self_attn.q_proj.weight` | Query head columns |
| `L0.wk`, `L0.wv` | `self_attn.k_proj.weight`, `self_attn.v_proj.weight` | Key/value head columns |
| `L0.wo` | `self_attn.o_proj.weight` | Attention output head rows |
| `L0.gate`, `L0.w1` | `mlp.gate_proj.weight`, `mlp.up_proj.weight` | MLP neuron columns |
| `L0.w2` | `mlp.down_proj.weight` | MLP neuron rows |

Qwen3-0.6B has 16 query/output heads and 8 shared key/value heads per block.
A key/value head affects two query heads. The CLI checks the actual count for
the selected projection. For example, `heads: [12]` is valid on `wq` and
invalid on `wk`.

Pick one or more edits from these examples. Edits run in order and can overlap.

```yaml
edits:
  - {matrix: L0.wq, row: 2, col: 4, value: 0.125}
  - {matrix: L1.wk, rows: [0, 8], cols: [32, 64], op: add, value: 0.01}
  - {matrix: w2, layers: [0, 3], neurons: [5, 8], op: scale, value: 0}
  - {matrix: L2.wo, op: scale, value: 0.95}
  - {matrix: layer, layers: [4], op: scale, value: 0.98}
```

- Use `set`, `add` or `scale` with a finite number. Only a single `row` and
  `col` pair defaults to `set`. Index ranges include the start and exclude the stop.
- Use a numbered projection for one block or an unnumbered projection with
  `layers` for several. **Omitting `layers` on an unnumbered projection selects
  all matching blocks.** Without a slice, the operation covers the full matrix.
- Pick either `heads`, `neurons` or rows and columns. For a whole decoder
  block use `matrix: layer` with explicit `layers`. This includes editable
  normalization weights and biases.
- An experiment accepts 1–256 edits. Rollback stores the selected regions,
  including overlapping writes. Large selections can require substantial memory.

## Score your own examples

Replace `prompt` and `target` with `dataset: my-data.jsonl`. Paths to datasets
and model directories beginning with `./` or `../` resolve from the configuration
file. Each nonempty line is a JSON object.

```jsonl
{"prompt":"The capital of France is","target":" Paris","choices":[" Paris"," Berlin"," Tokyo"]}
{"prompt":"A whale is a","target":" marine mammal"}
```

- Prompts and continuations are tokenized separately and literally. Include
  leading spaces in targets and choices. The CLI adds no chat template or
  special tokens. Each pair may use up to 2,048 total tokens or the model's
  smaller context limit, with at most 128 continuation tokens.
- Loss is mean negative log likelihood per gold continuation token in nats.
  For each prediction the model sees the prompt and earlier gold tokens.
  Token accuracy counts unique top predictions matching the gold tokens.
- For rows with `choices`, include the exact target among 2–32 distinct strings.
  Each choice is scored independently. Lowest mean loss per token wins.
  Choice accuracy covers only these rows. Ties receive no credit and
  appear as `null` predictions. This scoring differs from the archived
  [ARC yes/no scorer](PACKAGE.md#replay-the-arc-study).
- The CLI evaluates the same data before editing, after editing and after
  rollback. Examples used to choose edits are development data. Keep separate
  held-out data for final evaluation.

## Save an edited checkpoint

```bash
weightsmith experiment run examples/qwen.yaml --save-model lab/qwen-edited
weightsmith inspect hf L0.wo --model ./lab/qwen-edited --offline
```

The default is an in-memory trial. `--save-model` requires a new directory
and writes a Transformers checkpoint with Safetensors and the tokenizer.
The destination appears only after the CLI restores the original parameters
and matches the baseline evaluation. The input checkpoint stays unchanged.

### Compatibility and safety

Use public or local, unquantized, decoder-only checkpoints supported by the
installed Transformers library. Remote model code is disabled. Pretrained
weights must be Safetensors. Hub requests run without an authentication token.
The loader uses a single device. Models with custom code, adapters or sharding
across devices are outside this release's scope.

The projection aliases target the Qwen-style `model.layers` layout. Other
architectures can use their native floating-point vector and matrix names.
The offline tests cover a tiny Qwen3 model and a GPT-2 model with a fused
attention projection. Use `weightsmith inspect hf` to check available names.

Keep exported checkpoints and private results under `lab/`. Review each
model's license before redistribution. See [security guidance](SECURITY.md)
and the [main README](README.md#hugging-face-models).
