# WeightSmith LM50

The [circuit study](CIRCUITS.md) and [weight protection study](PERSISTENCE.md) build on this setup. The arm labels below describe the earlier coaching experiment.

This experiment tests how many student training tokens a weight program can save at the same held-out loss. It also isolates the effect of access to the latest gradient tensor, given the same initial program, optimizer state and training stream. The original byte-level lab and enwik8 coach still run separately.

| Run | Start | Feedback during training |
|---|---|---|
| A | Random | No agent |
| B | One seed program | No further intervention |
| C | B immediately after update 250 | Segment-level gradient norms |
| D | Same checkpoint as C | Same norms plus gradient values and gradient-based operations |

The student is a decoder-only transformer with 12 blocks, 512 hidden dimensions, eight heads per block, 2,048-wide squared-ReLU MLPs, RoPE and gain-free RMSNorm. It has 50,331,648 parameters including separate input and output tables for 12,288 BPE tokens. Each of the 4,000 updates consumes 32 sequences of 1,024 targets. Four microbatches contribute to one gradient and one optimizer step. Muon uses a peak learning rate of 0.03 for block matrices and AdamW uses 0.003 for the embedding and head. All runs have a 100-update warmup and linear cooldown over the final 40%.

## What Kimi sees

[The system message and the two task prompts](agent.py) describe the training corpus, tokenizer, evaluation sets, model, optimizer and scoring rule. The student learns to continue unseen educational English one token at a time. A useful edit might help it repeat a technical term after a definition or preserve the structure of a numbered list. Success is measured by mean next-token loss, including punctuation, formatting and document boundaries.

The controller sends [native OpenRouter function definitions](tool_specs.py). Kimi chooses queries and sees each result before selecting a program. [LiveTools](tools_lm50.py) uses the actual PyTorch network, the fitted tokenizer and only the allowed streams.

| Tools | What Kimi can check |
|---|---|
| `wsp_peek`, `wsp_tokens` | Read up to 192 tokens of training or feedback text, map IDs to BPE pieces, encode a phrase. Training access ends at the last processed batch, with the first batch visible at initialization. |
| `wsp_info`, `wsp_inspect` | Inspect shapes and scales across the model or a block. Read up to 16 × 16 entries from an arbitrary window and see norms by attention head. |
| `wsp_gradients` | In D only, read matching windows and per-head norms from the last training gradient, frozen before the most recent optimizer update. |
| `wsp_probe`, `wsp_lens` | Predict the next token for custom text, follow predictions through the blocks, inspect residual and branch norms and see which earlier position each head attends to most. |
| `wsp_plot` | Get a numeric RMS heatmap, a causal attention map or a per-token loss trace. |
| `wsp_curves`, `wsp_eval` | Read the training and feedback trajectory, score up to eight complete contexts, see perplexity, high-loss tokens and loss grouped by token class. |
| `wsp_history` | Review the seed and previous decisions in this branch with their full feedback scores. |
| `wsp_apply`, `wsp_revert`, `wsp_finish` | Stage a program and compare it to the original, discard it, or choose the current candidate or a pass. |

The [twelve advanced tools](../TOOLS.md#tool-reference) extend this interface
in `lm50-tools-v3`. They include layer ranking, activation patching, structured
writes and parallel trials. The controller and worker must use the same
protocol. Only full access enables a subset step from the frozen gradient.
Each parallel candidate consumes a trial. The worker stages the lowest-loss
one and still requires an explicit decision before committing.

Each session has 12 turns, 24 calls and three trial attempts. Before staging a trial, the controller requires Kimi to inspect an excerpt with `wsp_peek` and a matrix with `wsp_info` or `wsp_inspect`. Full access also requires a successful `wsp_gradients` read. At initialization and every coaching pause, Kimi must successfully measure a candidate before it can commit or deliberately pass. Failed calls do not count as evidence.

A trial starts from a fresh copy of the paused weights. The comparison uses the same four feedback contexts (0, 85, 170 and 255) for each candidate. The prompt also asks Kimi to repeat `wsp_eval` on feedback contexts 32–35 before and after editing. This second check is advisory. Both samples are part of the feedback split. Later probes use the staged copy. For instance, Kimi can request `wsp_gradients` on `L2.wq` starting at column 64, then stage the following operation on head 1 of two blocks.

```json
{"actions":[{"matrix":"wq","layers":[2,3],"heads":[1],"op":"subtract_unit_gradient","value":0.01}]}
```

Only the final selected program reaches the live network. At a coaching pause the worker scores the full feedback stream before and after the decision. A program can address entire layers, individual heads or half-open row and column ranges. For token ID 7, select `emb` rows `[7,8]` or `head` columns `[7,8]`. A zero output column gives that token logit zero, which still allows nonzero probability. Optimizer moments stay unchanged. Trial scores are exploratory and can overfit the feedback sample.

## Set up

Use Python 3.11 or newer. Install a PyTorch build that supports the target CUDA driver on the worker. An interactive worker needs tokenizers and jsonschema. Only corpus preparation needs PyArrow.

```sh
python -m pip install -r experiments/requirements.txt
python -m unittest discover -v
python -m experiments.smoke_lm50 --device cpu --tiny
python -m experiments.smoke_lm50 --device cuda
```

The smoke check uses synthetic IDs. It measures training throughput, captures one accumulated gradient, changes one query head, restores the checkpoint and compares the next update against an exact replay.

## Prepare the corpus once

Use the [first shard of the pinned FineWeb-Edu 10BT sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT). Keep the raw shard and all streams out of version control.

```sh
mkdir -p data/lm50
curl -fL -o data/lm50/000_00000.parquet \
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet
python -m experiments.prepare_lm50 data/lm50/000_00000.parquet data/lm50/packed
```

Preparation verifies the shard checksum. It skips repeated URLs, normalized duplicate texts, and documents with identical normalized beginnings and endings. This heuristic does not guarantee removal of all near-duplicates. A stable document hash assigns the split before tokenizer fitting. Byte-level BPE is fit on the training members of the first 8,192 accepted documents. Save the tokenizer, ordered document hashes and manifest. For bit-exact replay, reuse the packed files and verify their hashes.

| Stream | Target tokens | Use |
|---|---:|---|
| train | 131,072,000 | Same ordered examples and optimizer batches in all runs |
| feedback | 262,144 | Immediate effect of an agent edit |
| validation | 1,048,576 | Model comparison at fixed intervals, withheld from the agent |
| test | 2,097,152 | One evaluation after all final checkpoints are fixed |

All streams are little-endian unsigned 16-bit IDs. BOS is 0, EOS is 1. Contexts start with BOS and do not carry attention state between contexts. On the first run, the tokenizer was fit on 7,705 documents. The four streams drew from 112,149 training, 209 feedback, 921 validation and 1,861 test documents. The last document in each stream can be truncated.

## Try one real pause on a CPU

With the packed data ready and OPENROUTER_API_KEY configured on a trusted machine, run the following command in a fresh output directory. It makes two paid Kimi sessions, one for the seed and one after a single 32,768-token training update. It writes the tool transcripts and the measured full feedback effect. It never opens either private evaluation stream. Add `--no-gradients` to exercise that condition.

```sh
python -m experiments.demo_lm50 --data data/lm50/packed --out data/lm50/demo
```

Open `data/lm50/demo/prompts.md` and `data/lm50/demo/D/edit-1.json`. A single pause demonstrates the tool loop. Evidence about training efficiency requires the matched runs below.

## Run the comparisons

The following commands use a common private output directory. For a remote setup, copy the train, feedback and validation streams, tokenizer.json and manifest.json to the GPU host. Keep the OpenRouter key on the trusted controller and the test stream with the evaluator. The agent has no filesystem or shell tool. Use a fresh output directory per experiment. If the hosts lack a shared filesystem, mirror the seed and the request, tool call, tool result, response and edit JSON files atomically in both directions. The controller polls for results every 100 ms. Keep checkpoints on the worker until transfer. The default controller timeout per exchange is 90 seconds.

```sh
export OUT=data/lm50/run01
export DATA=data/lm50/packed
mkdir -p "$OUT"
```

On the controller, configure OPENROUTER_API_KEY through a secret store. This command runs a paid tool session on a fresh CPU model using the training and feedback streams. Skip it to reuse an existing seed.json. During tool use, bounded excerpts and diagnostics go to the configured model provider. Keep session traces private.

```sh
python -m experiments.agent --data "$DATA" --seed "$OUT/seed.json"
```

On the worker, run A and B. B writes a fork checkpoint after the 250th optimizer update and preserves the segment report and corresponding gradients for the C and D branches.

```sh
python -m experiments.run_lm50 --data "$DATA" --out "$OUT" --arm A
python -m experiments.run_lm50 --data "$DATA" --out "$OUT" --arm B
```

For each of C and D, start its controller and worker with the same arm name. Start the worker once B has written fork-report.json. The controller opens a paid tool session at updates 250, 500, 1,000, 2,000 and 3,000. Both see weight norms, displacement, training and feedback losses and the RMS of per-update gradient norms over the segment. D can request raw gradient windows and use the entire last pre-update gradient locally. Add `--no-gradients` to both commands to hide all gradient feedback. A pass leaves the optimizer and weights unchanged.

```sh
# Controller terminal
python -m experiments.controller --out "$OUT" --arm C
# GPU terminal
python -m experiments.run_lm50 --data "$DATA" --out "$OUT" --arm C
```

The original A–D run used [fixed reports](agent_v1.py). To reproduce that protocol, use `python -m experiments.agent_v1 --seed "$OUT/seed.json"` and add `--report-only` to both C and D controller and worker commands. For offline replay of recorded decisions, use a worker with `--report-only` and supply the original response files as each request arrives, without a controller. This replays the selected edits without repeating the model calls and trial measurements. The [edit interpreter](edits.py) validates every operation and index. No agent-generated Python executes.

### Inspect the exact prompts and decisions

```sh
python -m experiments.export_prompts "$OUT"
```

Open `$OUT/prompts.md` for the brief, request payloads, schemas and transcripts. Interactive sessions record the initial messages, public tool calls, results and usage in `seed.trace.json` and `{arm}/trace-{step}.json`. The historical exporter reconstructs the two original messages using the saved observations. Keep the two protocols in separate run directories. A failed session is flagged separately from a deliberate pass. The edit log distinguishes gradients read during diagnostics or trials from those used by a committed program.

## Read the results

```sh
python -m experiments.plot_lm50 "$OUT"
# Add --watch to regenerate curves.png and splits.png as the logs arrive.
```

Copy the four completed logs, latest.pt files and worker-generated checkpoint.json files back. The evaluator verifies each checkpoint against its worker-side SHA-256 before opening the test stream. Rebuild the plots after scoring to add a single final test point per arm.

```sh
python -m experiments.score_lm50 --out "$OUT" --data "$DATA" --device cuda
python -m experiments.plot_lm50 "$OUT"
```

The target is A's mean validation loss over updates 2,800, 2,900 and 3,000. T(X) counts tokens up to the first three-point trailing mean at or below the target in run X. Savings relative to A are 1 − T(X) / T(A). We leave the number missing for a curve that never reaches the target. The screen asks whether D saves at least 20% and finishes with no worse validation loss than A. Compare D to C separately for incremental evidence about gradient access.

Report final nats per token, perplexity, the paired differences, and the cost of agent calls and GPU time. Document-level bootstrap intervals describe variation in test documents. They cannot quantify variation across random seeds or agent decisions. This short run covers 2.6 student tokens per parameter and needs replication before drawing conclusions about longer pretraining.
