# WeightSmith on enwik8

[Back to WeightSmith](README.md) · [Setup and first edit](README.md#make-your-own-edit) · [Run the byte lab](#run-the-byte-lab)

## Original byte-level experiments

Can an LLM build a language model by writing its weights by hand, the way a
scientist would, and how does that compare with gradient descent? This repo
holds a harness for **weight-space programming** on the
[pi](https://github.com/earendil-works/pi) coding agent, a gradient-descent
baseline on the same data and metric, and three real runs:

| | params | time | cost | test bits/byte (last 5 MB of enwik8) |
|---|---|---|---|---|
| **Run 1:** Sonnet 5.6 writes every weight (zero init, its own net) | 11.0M | 79 min | ~$3 | 2.93 |
| **Run 2:** Kimi K3.1 Pro writes every weight (GD's exact net and seed-0 init) | 10.8M | 72 min | ~$5 | 4.49 |
| **Run 3:** Muon training + Kimi K3.1 Pro as an expert (seed + a pause every 20 steps) | 10.8M | ~3 h | ~$2 | 1.581 |
| Plain Muon, 1,200 steps, 4 CPU cores | 10.8M | 122 min | | **1.562** |
| gzip -9 / bzip2 -9 / xz -9e | | | | 2.82 / 2.25 / 2.17 |
| Loch Ericht (Vals AI, 200 agents by hand) | 100M | 73 h | | 1.54 |
| GPT-2 small (trained) | 124M | | | 1.16 |

Plain Muon achieved the lowest loss in our three comparisons. Coaching
increased test loss by 0.019 bits per byte. The best hand-written program
scored 2.93 bits per byte, above gzip at 2.82.

![gradient descent vs hand-programming](runs/gd-vs-hand.png)

## Run the byte lab

Complete the [research setup](README.md#research-setup) first. Run from the repository
root and download the corpus with `./scripts/get_enwik8.sh`. The script checks
the SHA-256 digest. Use a separate directory for each lab.

### Train the Muon baseline

```bash
mkdir -p lab
python baseline/train.py --preset cpu --out lab/muon.json
```

### Program by hand with an LLM

The interactive agent and coach require Node.js 22.19+ and npm. They can
incur provider charges. Use an isolated machine with access only to the files
you want the agent to read. The original byte lab executes Python locally.
Its lint helps enforce experiment rules and provides no security boundary.

```bash
npm install --prefix lab/pi @earendil-works/pi-coding-agent@1.11.0
export PATH="$PWD/lab/pi/node_modules/.bin:$PATH"
export WSP_DATA="$PWD/data/enwik8"
export WSP_ROOT=lab/interactive
python -m wsp.lab init
```

Authenticate with `pi auth login openrouter` or supply `OPENROUTER_API_KEY` through your
secret manager. The launcher uses the pinned version of pi via npx.

```bash
./run.sh --model openrouter/anthropic/claude-sonnet-5.6
```

Ask the agent to improve development bits per byte and keep a lab
notebook. For the Run 2 initialization, use a fresh root and replace the
initialization command with
`python -m wsp.lab init --preset gd --init gd --seed 0`.

The [standalone example](README.md#make-your-own-edit) works without a provider.
Other commands include `python -m wsp.lab info`, `python -m wsp.lab lens "the sun"`,
`python -m wsp.lab plot loss --text "the sun"` and `python -m wsp.lab history`.
Use `python -m wsp.lab eval --split test` once the program is frozen.

### Run an expert during training

Keep pi on your PATH and set `WSP_DATA` as above. The coach initializes the
chosen lab from scratch on a new run. Keep this root separate from the
interactive lab. The output directory includes a transcript and checkpoints.

```bash
export WSP_ROOT=lab/coached
python coach.py --model openrouter/moonshotai/kimi-k3.1-pro --thinking max \
  --segment 20 --gradients norms --out lab/coach
```

Run 3 used gradient norms. Use `--gradients full` for tensors or
`--no-gradients` to hide both norms and tensors. To resume an interrupted run,
keep the same environment and output directory and append `--resume` to load
`lab/coach/state.pt`.

## Background

On Dec 24, 2026, Vals AI posted
[Loch Ericht](https://www.vals.ai/research/hand-built-language-model): 200
GPT-Ada agents set every weight of a 100M-parameter transformer by hand over
73 hours, with no training, and reached 1.54 bits per byte on enwik8.
François Chollet replied that plain gradient descent beats it in ~100-200
Muon steps on a laptop. This repo tests both claims at small scale on one
4-core CPU.

## The harness

For hand-programming, the model's source code is `$WSP_ROOT/programs/`, an ordered list
of small Python files. Each `program(W, cfg, lib)` edits the weights left by the ones
before it. `python -m wsp.lab build` replays the programs from the recorded
initialisation. Coached runs also depend on training steps and can depend on
gradient snapshots. Use the training checkpoint to resume those runs.

The agent gets a lab bench instead of a shell. These are pi tools, defined in
[.pi/extensions/weightsmith.ts](.pi/extensions/weightsmith.ts), that call
[wsp/lab.py](wsp/lab.py):

| tool | what it gives the agent |
|---|---|
| `wsp_info` | architecture, the exact forward pass, and the parameter table (shape, nonzeros, norms) |
| `wsp_apply` | lint, run and commit a weight program, then return the new dev bits/byte |
| `wsp_eval` | bits/byte, where the loss goes by byte class (markup, uppercase, digits, UTF-8...), the reference table |
| `wsp_probe` | per-byte loss and top-k predictions on a string the agent writes |
| `wsp_lens` | logit lens after every layer, attention/MLP output norms, where each head attends |
| `wsp_plot` | attention maps, weight heatmaps and per-byte loss, returned as images the model sees |
| `wsp_peek` | raw dev text, to learn the format (reading is allowed, counting is not) |
| `wsp_history` / `wsp_revert` | version list and rollback |

`run.sh` starts pi with only those tools plus `read`. The launcher disables
MCP servers and automatic extension discovery. The rules are in [AGENTS.md](AGENTS.md):
- no gradients or optimisers
- no fitting (least squares, solvers, weight search)
- no corpus statistics
- no file access

A lint in [wsp/rules.py](wsp/rules.py) checks each program before it runs. It
checks for common violations and restricts imports. Generated Python runs
with the permissions of the local process.

### Gradient access during coaching

Choose how much training feedback the agent receives in [coach.py](coach.py).
All modes keep the trainer's backward pass and Muon/AdamW updates. The seed
and `run.sh` hand-programming sessions never receive gradients.

| Option | What the agent receives at each pause |
|---|---|
| `--gradients full` (default for new runs) | Per-matrix norms, `wsp_gradients` for inspection and `lib.gradients` for edits |
| `--gradients norms` (original Run 3) | RMS of each matrix's Frobenius gradient norm over the segment |
| `--no-gradients` or `--gradients off` | Loss, weight and update reports with all gradient feedback disabled |

At a pause after 20 updates, the snapshot contains derivatives of mean
cross-entropy in **nats** on training batch 19 (zero-based), taken just before
update 20. The live weights include that update. The snapshot stays fixed
across edits. No dev or test examples contribute to it.

`wsp_gradients(name="L2.wq", row=0, col=64, rows=4, cols=8)` returns a
matrix norm, per-element RMS and a window of up to 16 × 16 values. A program
can work on any part of the full matrix locally. For example, this edit uses
the same attention head in three blocks.

```python
def program(W, cfg, lib):
    columns = lib.head_slice(1)
    for block in (1, 3, 5):
        key = lib.layer(block) + "wq"
        W[key][:, columns] -= 0.001 * lib.gradients[key][:, columns]
```

The coach writes one temporary float32 snapshot per live pause. The lab maps
matrices read-only on demand and records the step and matrix names used by
each committed program in `lab/history.jsonl`. The coach removes the snapshot
when the pause ends. Requested windows can remain in the agent transcript.
On resume, the last saved access setting applies unless overridden. Logs
predating this option use `norms`.

### Architectures

[wsp/model.py](wsp/model.py) stores weights as NumPy arrays in `x @ W`
layout. Two families are available.
- The default net has biases, an optional absolute
  position table, optional RoPE and RMSNorm, and ReLU MLPs. The size is set at
  `init`, with a 100M parameter cap.
- `init --preset gd --init gd --seed 0` gives the baseline's exact network:
  6 layers, d=384, 6 heads, RMSNorm, qk-norm, RoPE, relu², no biases,
  10.8M params. It also loads the baseline's exact seed-0 random weights. This
  was checked against `baseline/train.py`, and the logits match to 6e-6.

## Evaluation

- **Data:** enwik8, the first 100 MB of an English Wikipedia XML dump, so it
  has markup, `[[links]]`, `&amp;` entities and UTF-8.
- **Split:** the first 90 MB is train, used only by gradient descent. The next
  5 MB is dev, which agents iterate on. The last 5 MB is test, the slice Vals
  scored.
- **Score:** bits per byte, the mean of −log₂ p(next byte) over all bytes. The
  vocabulary is 256 bytes plus BOS. Text is scored in non-overlapping 512-byte
  chunks, each opened with BOS, with no memory across chunks.
- **Uniform guess:** 8.00.
- **Agent dev score:** during a run, agents see their score on the first
  128 KB of dev after each commit.
- **Final numbers:** all final numbers above are on the full 5 MB test set.
- **Differences from Vals:** Vals used 4,095-byte chunks, so our numbers are
  slightly harsher. Compressors see the whole 5 MB as one file, which slightly
  favours them.
- **Compressors:** `baseline/baselines.py` reproduces Vals' compressor rows
  exactly.

## Gradient-descent baseline

[baseline/train.py](baseline/train.py) trains a byte-level GPT with Muon:
- Muon (Newton-Schulz orthogonalised Nesterov momentum, lr 0.03) on the block
  matrices
- AdamW (lr 0.008) on the embedding and head
- 10-step warmup, then linear cooldown over the last 40%
- batch 32 × 512 bytes, 1,200 steps (20M bytes seen)

Results:
- **Time:** about 4.5 s per step on 4 CPU cores, 122 minutes in total.
- **Final:** **1.562** on the full test set, so it ties Loch Ericht with a
  tenth of the parameters. On the first 256 KB of test it reached 1.509.
- **Step 200:** 2.17, so "100-200 steps" needs a much bigger batch than a CPU
  run can afford.

Log: [baseline/runs/cpu-10m.log](baseline/runs/cpu-10m.log).

## Run 1: Sonnet 5.6 programs every weight

This run used Sonnet 5.6 through OpenRouter on an 11.0M-parameter net: 4
layers, d=512, 8×32 heads, d_mlp 2048, position table, no norm, ReLU, zero
init. It took 62 turns in 79 minutes and kept 18 programs. The result was
**2.93** on test, just short of gzip.

What it built:
- shift heads from a sinusoidal position code
- ~7,900 MLP neurons, each matching one 2-8 byte context
- 13 induction heads with a threshold readout

Its two biggest gains (0.79 bits together) came from finding its own bugs with
the probes. It had forgotten that attention divides by √d_head, and its
position frequencies aliased every 182 bytes.

No dev text that it peeked at shows up in its programs (checked with a
30-byte window), and `build` reproduces its score exactly.

Files are in [runs/2026-12-24-sonnet-5.6](runs/2026-12-24-sonnet-5.6): the
programs, reverted attempts, the agent's own
[lab notebook](runs/2026-12-24-sonnet-5.6/NOTEBOOK.md) and the full transcript.

## Run 2: Kimi K3.1 Pro on the same network and init as gradient descent

This run used Kimi K3.1 Pro (`--thinking max`) on the baseline's exact network,
starting from its exact seed-0 random weights. It took 113 turns: 57 minutes of
work, then the final eval. It made 63 commits and 20 reverts, called the lens
14 times, probe 12, eval 9 and plot 3.

What it did:
- zeroed the random blocks
- built one-hot embeddings and a unigram/bigram table
- added three RoPE previous-byte heads and lexicon n-gram MLPs from a word list
  it wrote itself
- spent its last 40 minutes on tiny odds tweaks worth about 0.001 bits each

The result was **4.49** on test. Its 128 KB dev score was 4.11, so hand-tuning
against a small slice overfit. RMSNorm and qk-norm make hand-wiring much
harder, because every circuit gets rescaled.

Its best moment was at minutes 43-45. A new "inside a `[[link]]`" circuit sent
dev from 4.14 to 4.94. It ran the lens and found its value weights were 10-20×
too large because it had forgotten to normalise them. It fixed them and got
back to 4.13.

It never built real copy or induction heads.

Files are in [runs/2026-12-24-kimi-k3.1-pro](runs/2026-12-24-kimi-k3.1-pro),
including [its notebook](runs/2026-12-24-kimi-k3.1-pro/NOTEBOOK.md) and the
transcript.

## Run 3: an LLM expert inside the training loop

[coach.py](coach.py) combines the two approaches.

1. **Seed:** the expert (Kimi K3.1 Pro, thinking max) reads a brief covering
   the data, the exact network, the optimiser, and how Muon treats matrix
   norms. Starting from the baseline's seed-0 init, it then writes the
   initial weights with the full tool set.
2. **Train:** Muon trains exactly like the baseline: the same batches in the
   same order, and the same learning rates and schedule.
3. **Pause every 20 steps (59 pauses).** The expert gets a report:
   - train loss for each of the 20 steps, next to plain Muon's loss on the
     same batches
   - dev bits/byte and train loss by byte class
   - for each of the 38 matrices: gradient RMS, weight norm, change this
     segment, and change since the seed
   - a loss-curve image every 5th pause

   It can inspect the model, edit any weights, or leave them alone.
4. **Resume:** edits are copied into the live parameters in place, so Muon
   momentum and Adam moments carry on exactly as if nothing happened. Test
   scores are hidden from the expert.

| step | 0 | 50 | 100 | 200 | 400 | 600 | 900 | 1,200 |
|---|---|---|---|---|---|---|---|---|
| plain Muon (256 KB test) | 8.01 | 3.29 | 2.54 | 2.17 | 1.89 | 1.74 | 1.61 | 1.509 |
| Muon + expert | 4.71 | 3.52 | 2.84 | 2.26 | 1.99 | 1.78 | 1.63 | 1.522 |

Full 5 MB test: **1.581** with the expert, 1.562 without.

- **Seed:** the expert's seed weights started at 4.71 against 8.01 for random:
  a unigram prior, byte-identity features and a bigram prior. It kept the
  random block matrices "so training can shape them". Plain Muon passed it
  around step 50, and the seeded model stayed slightly behind from then on.
- **Interventions:** the expert made one edit. At step 80 the lens showed
  residual norms growing from 12.5 to 179, so it scaled the embeddings up by
  √3. After that it chose not to intervene at all 57 remaining pauses, citing
  the shrinking gap.
- **Takeaway:** a head start from hand-built n-gram weights cost gradient
  descent more later than it saved early on.

![expert in the loop vs plain Muon](runs/2026-12-25-coach-kimi-k3.1-pro/coach-vs-muon.png)

`log.json` in that folder has every step's train loss, every report summary,
and every expert note. `expert_events.jsonl.gz` is the full transcript. The
seed and final weights and the resumable `state.pt` are left out of git
(about 170 MB).

## Layout

```
wsp/model.py          numpy transformer, eval, GD-network preset and init loader
wsp/lab.py            the lab CLI behind every tool (programs, checkpoints, eval, probes, plots)
wsp/gradients.py      temporary training gradient snapshots for the coach
wsp/rules.py          lint for weight programs
.pi/extensions/       pi extension registering the wsp_* tools
AGENTS.md, run.sh     task brief and the no-bash launcher
coach.py              expert-in-the-loop training driver (run 3)
baseline/             Muon trainer, compressor baselines, plot, GD run log
scripts/              enwik8 download, comparison chart
runs/                 the three runs: programs, notebooks, logs, transcripts, charts
```

## Caveats

- The rules are partly honour system. The lint is a regex, and programs run
  as normal Python.
- Agents could evaluate on dev as often as they liked. That is a soft form of
  search against data, which Vals banned, and it led to Run 2's overfitting.
- Run 1 used a simpler, norm-free network. Runs 2 and 3 match the baseline
  exactly.
- Each result is a single run on one seed, at about 1/10 of Loch Ericht's
  scale, on CPU.
