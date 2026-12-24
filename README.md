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

## Run it

```bash
git clone <this repo> && cd weightsmith
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/get_enwik8.sh                       # 100 MB, md5 checked
.venv/bin/python -m wsp.lab init              # or: init --n_layer 8 --d_model 512 ...
./run.sh --model sonnet:high                  # any model pi knows; sign in with `pi auth`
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

(Exactly Vals' numbers.) Results of the CPU baseline run are in `baseline/runs/`.

## Evaluation protocol

Byte-level, 256 byte tokens plus BOS. Non-overlapping chunks of `ctx` bytes,
each opened with BOS, no memory across chunks (Vals used 4,095-byte chunks).
Bits per byte = mean cross-entropy in bits. Split: first 90 MB train (only
the GD baseline uses it), next 5 MB dev, last 5 MB test.
