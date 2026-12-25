# weightsmith

A harness for **weight-space programming**: an agent builds a language model by
writing programs that set its weights, with no training. It runs inside the
[pi](https://github.com/earendil-works/pi) coding agent and gives the model a
lab bench of measurement and visualisation tools instead of a shell.

Prompted by Vals AI's [Loch Ericht](https://www.vals.ai/research/hand-built-language-model):
200 GPT-Ada agents set every weight of a 100M-parameter transformer by hand in
73 hours and reached 1.54 bits per byte on enwik8. Chollet's reply was that
gradient descent does better in a few hundred steps. This repo has both sides:
the harness, and a gradient-descent baseline on the same data and metric.

## The idea

The model's source code is `programs/`: an ordered list of small Python files,
each a `program(W, cfg, lib)` that edits the weights left by the ones before.
Weights are a build artefact (`python -m wsp.lab build` replays every program
from zero). The agent works like a scientist:

| tool | what it gives the agent |
|---|---|
| `wsp_info` | architecture and the parameter table (shape, nonzeros, norms) |
| `wsp_apply` | lint + run + commit a weight program, return the new dev bits/byte |
| `wsp_eval` | bits/byte, a breakdown of where the loss goes by byte class, the reference table |
| `wsp_probe` | per-byte loss and top-k predictions on a string the agent crafts |
| `wsp_lens` | logit lens after every layer, attn/MLP output norms, where each head looks |
| `wsp_plot` | attention maps, weight heatmaps, per-byte loss, returned as images the model sees |
| `wsp_peek` | read raw dev text to learn the format (reading is fine, counting is not) |
| `wsp_history` / `wsp_revert` | version list and rollback |

`run.sh` starts pi with only those tools plus `read`: no bash, so the agent
can't train its way out. The rules (no gradients, no fitting, no corpus
statistics, no file access) are in [AGENTS.md](AGENTS.md) and a lint in
[wsp/rules.py](wsp/rules.py) checks each program before it runs.

The architecture is chosen at `init` and tuned for hand-programming: `x @ W`
layout, biases everywhere, optional absolute position table, optional RoPE and
RMSNorm (both off by default), ReLU MLPs. Default: 4 layers, d=256, 8 heads,
3.4M parameters. The budget is 100M, like Loch Ericht.

## First run (Dec 24, 2026)

Sonnet 5.6 through OpenRouter, 11.0M-parameter model (4 layers, d=512, 8x32
heads, d_mlp 2048), 79 minutes, 62 turns, about $3 of API. Everything it built
is in [runs/2026-12-24-sonnet-5.6](runs/2026-12-24-sonnet-5.6): the programs,
the reverted attempts, its [lab notebook](runs/2026-12-24-sonnet-5.6/NOTEBOOK.md)
and the full transcript.

| | params | time | test bits/byte (last 5 MB) |
|---|---|---|---|
| Sonnet 5.6 writing every weight (zero init, simpler net) | 11.0M | 79 min | **2.93** |
| Kimi K3.1 Pro, max reasoning (GD's exact net and seed-0 init) | 10.8M | 72 min | **4.49** |
| gzip -9 | | | 2.82 |
| Muon, 1,200 steps, 4 CPU cores | 10.8M | 122 min | **1.56** |
| Loch Ericht (Vals AI) | 100M | 73 h x 200 agents | 1.54 |

It built shift heads from a sinusoidal position code, ~7,900 MLP neurons that
each match one 2-8 byte context, and 13 induction heads with a threshold
readout. Its two biggest gains (0.79 bits together) were finding its own bugs
with the probes: it had forgotten that attention divides by sqrt(d_head), and
its position frequencies aliased every 182 bytes.

Run 2 gave Kimi K3.1 Pro the gradient-descent baseline's exact network
(RMSNorm, qk-norm, RoPE, relu², no biases; `init --preset gd --init gd`) and
its exact seed-0 random weights, verified to give the same logits as
`baseline/train.py` to 6e-6. It zeroed the random blocks, built one-hot
embeddings, a unigram/bigram table, three RoPE previous-byte heads and lexicon
n-gram MLPs, then spent most of its time on small odds corrections. Its
128 KB-dev score (4.11) did not hold on test (4.49): hand-tuning against a
small dev slice overfits. See [its notebook](runs/2026-12-24-kimi-k3.1-pro/NOTEBOOK.md).

![gradient descent vs hand-programming](runs/gd-vs-hand.png)

## Run it

```bash
git clone <this repo> && cd weightsmith
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/get_enwik8.sh                       # 100 MB, md5 checked
.venv/bin/python -m wsp.lab init              # or: init --n_layer 8 --d_model 512 ...
./run.sh --model sonnet:high                  # any model pi knows; sign in with `pi auth`
# or through OpenRouter:
OPENROUTER_API_KEY=... ./run.sh --model openrouter/anthropic/claude-sonnet-5.6
```

Then give it a target, e.g. "Get the model below 2.5 bits/byte. Keep a lab
notebook." Every committed program lands in `programs/`, every eval in
`lab/history.jsonl`.

`examples/001_bigram_from_knowledge.py` is a starting point written by hand:
a unigram prior from the textbook English letter order plus bigram rules
("q" then "u", "[" then "["). It takes the model from 8.00 to 4.61 dev bits/byte.

## Gradient-descent baseline

`baseline/train.py` trains a byte transformer with Muon (Newton-Schulz
orthogonalised momentum) on the same split and metric and logs the step where
it beats 1.54. `baseline/baselines.py` reproduces the compressor rows of Vals'
table on the same 5 MB slice:

| | bits/byte, last 5 MB of enwik8 |
|---|---|
| gzip -9 | 2.82 |
| bzip2 -9 | 2.25 |
| xz -9e | 2.17 |

(Exactly Vals' numbers.) The CPU run (10.8M params, batch 32 x 512 bytes, 1,200 steps, 20M bytes seen) reached 1.51 on the first 256 KB of test and **1.56 on the full 5 MB**, so it ties Loch Ericht rather than beating it. At step 200 it was at 2.17, so "~100-200 Muon steps" needs a bigger batch than a laptop CPU run.

## Evaluation protocol

Byte-level, 256 byte tokens plus BOS. Non-overlapping chunks of `ctx` bytes,
each opened with BOS, no memory across chunks (Vals used 4,095-byte chunks).
Bits per byte = mean cross-entropy in bits. Split: first 90 MB train (only
the GD baseline uses it), next 5 MB dev, last 5 MB test.

## Run 3: expert in the training loop (Kimi K3.1 Pro, thinking max)

`coach.py`: the expert writes the seed weights (starting from the baseline's seed-0 init), then plain Muon trains with the exact baseline batches, LRs and schedule, pausing every 20 steps. At each pause the expert gets per-step train loss (vs plain Muon on the same batches), dev bpb, loss by byte class and per-matrix grad/weight/update norms, and can probe and edit weights. Edits are copied into the live parameters in place, so Muon momentum and Adam moments carry on unchanged.

| | test bpb (5 MB) |
|---|---|
| plain Muon, 1,200 steps | 1.562 |
| Muon + Kimi expert (seed + 59 pauses) | 1.581 |

The seed started at 4.71 vs 8.01 for random init, but plain Muon passed it by step ~50. The expert made one edit (step 80, rescaled embeddings by √3 after the lens showed residual norms growing 12.5 → 179), then chose not to intervene at every later pause. ~$2.15 in OpenRouter credit. Chart: `runs/2026-12-25-coach-kimi-k3.1-pro/coach-vs-muon.png`.
