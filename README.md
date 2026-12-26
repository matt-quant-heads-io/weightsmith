# weightsmith

[Five-run replication](runs/2026-12-26-replication/README.md) · [Sudoku replay](runs/2026-12-26-sudoku/replay.html?raw=1) · [200 edits vs. AdamW](runs/2026-12-26-feedback/README.md) · [Try the CPU demos](#try-a-program-written-by-kimi) · [24-run study](runs/2026-12-26-persistence/README.md) · [Write a weight program](experiments/CIRCUITS.md) · [Protect specific weights](experiments/PERSISTENCE.md)

WeightSmith lets a model inspect a neural network, write programs that change
its weights, and measure what those edits do. You can run a frozen program
locally, turn specific attention heads off and compare against ordinary training.

## A Sudoku solver in 1,976 nonzero weights

**4,096 of 4,096 Sudoku-Extreme puzzles solved, with zero training steps.**
We wrote three transformer blocks to track candidates, detect contradictions
and choose a cell. Kimi K3.1 Pro wrote the two blocks that make decisions
and undo failed guesses. The same five blocks run repeatedly.

In a [repeat study](runs/2026-12-26-replication/sudoku/README.md), the frozen
solver solved 2,048 new puzzles. Disabling one rollback weight cut that to 369.
The network can run up to 40,000 loops and needed at most 6,976 here.

Writing the solver again was much less reliable. Two new Kimi sessions wrote
different programs that each solved the same 770 grids (37.60%). A third
session ran out of turns without choosing a solver.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.sudoku_demo --html replay.html
```

[Watch it backtrack](runs/2026-12-26-sudoku/replay.html?raw=1) ·
[Results and ablations](runs/2026-12-26-sudoku/README.md) ·
[Read the weight programs](runs/2026-12-26-sudoku/programs.md)

## Five teachers at their highest reasoning settings

We ran GPT-6.3 Astra, Claude Opus 5.6, Qwen4 Max, Gemini 4 Carbon and a fresh
Kimi K3.1 Pro session in parallel. Each received the original Sudoku scaffold
and a budget of 12 turns. Astra, Opus and Carbon independently wrote different
programs that each solved all 2,048 reserved grids. Kimi solved 770 and Qwen
solved 721. One draw per model leaves the repeatability of each design open.

[Sudoku results and programs](runs/2026-12-26-teachers/sudoku/README.md) ·
[Run all five teachers](experiments/TEACHERS.md)

## Can Kimi give AdamW a head start?

Across five new trials, **Kimi alone scored 33.21% on 2,225 reserved ARC-Easy
questions**, beating ordinary AdamW at 28.17% in every pair. With three
questions per step and 200 updates each, the matched AdamW score was 26.59%.
The advantage did not carry over to ARC-Challenge or OpenBookQA.

We then trained every programmed student for 200 more steps. In the control,
one AdamW update replaced each Kimi turn on the same three labeled questions.
Both paths started a fresh optimizer at step 201.

| ARC-Easy after 400 steps | Kimi → AdamW | AdamW → AdamW | Wins |
|---|---:|---:|---:|
| 3 questions throughout | 29.37% | 27.43% | 4/5 |
| 3 questions, then 16 | 32.18% | 28.25% | 5/5 |

Both averages fell below Kimi alone. The smaller-batch advantage over AdamW
was uncertain across runs and shrank from 1.94 to 0.49 points when we gave
ties zero credit. These trials repeated the earlier questions with new
programs and training seeds.

[See all 45 results and intervals](runs/2026-12-26-replication/README.md) ·
[Explore accuracy, loss and gradient norms](runs/2026-12-26-replication/replay.html?raw=1) ·
[Reproduce the comparison](experiments/REPLICATION.md)

## After 200 edits, did seeing its mistakes help Kimi?

We gave two Kimi K3.1 Pro sessions the same science questions and a persistent
record of their own weight edits. One also saw the consequences of every
change. Both programmed a 50M transformer using the same human-designed circuit
templates. We compared them with nine conventional training runs.

| LM50 student | Development (570) | Reserved ARC-Easy (2,225) |
|---|---:|---:|
| Kimi with feedback | 52.65% | 34.09% |
| Kimi without feedback | 41.73% | 34.51% |
| AdamW from scratch | 99.71% | 28.03% |
| AdamW with the same 600 presentations | 50.03% | 25.66% |
| English pretraining + AdamW | 47.81% | 26.94% |

The **10.92-point development lead disappeared** on new questions. The
held-out difference was −0.42 points (95% paired interval −2.62 to +1.72).
Each AdamW result averages three seeds. Scores share credit on ties. The
feedback student had a unique correct answer on 28.81% of reserved ARC-Easy.
These students rank answer options. This study leaves general language
pretraining an open question.

[Explore each edit offline](runs/2026-12-26-feedback/replay.html?raw=1) ·
[All three evaluations and controls](runs/2026-12-26-feedback/README.md) ·
[How memory and weight edits work](experiments/FEEDBACK.md)

## Earlier study with eight science programs

We gave Kimi K3.1 Pro access to matrix slices, training examples and validation
scores after every edit. It submitted eight programs and produced six distinct
models. The student took zero optimizer steps. We froze the selected model before
scoring either test.

| Science QA | Questions | Chance | Kimi’s program |
|---|---:|---:|---:|
| ARC-Easy | 2,376 | 25.02% | **30.49%** |
| ARC-Challenge | 1,172 | 25.02% | **21.16%** |

The program ranks choices using science concepts encoded in 550 token embeddings.
It beat simple overlap on ARC-Easy and fell below chance on harder questions.
The offline replay lets you change the trial and reverse the direction of an
orbit question to see where the shortcut fails.

```sh
python -m experiments.qa_demo
```

[Interactive replay](runs/2026-12-26-arc/replay.html?raw=1) ·
[Results and controls](runs/2026-12-26-arc/README.md) ·
[The exact prompt](runs/2026-12-26-arc/prompts.md) ·
[All eight programs](runs/2026-12-26-arc/programs.md)

## Training a 50M language model

**Can a copy circuit survive pretraining?** We gave Kimi a scaffold for a 50M
language model and asked it to program a two-token matcher and a gate. After 100
updates, the model with protected weights solved **93.2%** of ambiguous copy
pairs. With the identical starting weights left free to train, it solved **26.3%**.
After training, the protected head still gave the correct position the most
attention on every probe, yet its gate output had shrunk about 143,000-fold.
Switching off that head barely changed the final score. On FineWeb-Edu the
protected model needed **12.2% more tokens** to reach the baseline’s English
validation target across three seeds.

[See the evidence](runs/2026-12-26-persistence/README.md) ·
[Read the prompts](runs/2026-12-26-persistence/prompts.md) ·
[Download the interactive comparison](runs/2026-12-26-persistence/comparison.html?raw=1) ·
[Run the comparison on CPU](experiments/PERSISTENCE.md#run-the-initial-model-on-cpu)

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

The short version: gradient descent wins by a mile. Hand-programming got past
gzip only with a lot of debugging, and putting an LLM expert inside the
training loop made training slightly worse, not better.

![gradient descent vs hand-programming](runs/gd-vs-hand.png)

## Try a program written by Kimi

[Two frozen weight programs](runs/2026-12-26-circuits/programs.md) run locally on CPU.
One constructs a recurrent Sudoku network from zeros. The other changes ten matrices
in a 50M language model so it can retrieve a previous token’s successor before
training. Switch the programmed heads off to check which parts matter.

On fresh 32-token-gap probes, Kimi’s model picked the right continuation under
both swaps 71.1% of the time before training. Turning off the matching heads
took it to 0%. Across three seeds it needed **4.4% more training tokens** than
ordinary initialization to reach the same English validation target.

```sh
# Linux, Python 3.11+ and libseccomp2
python -m pip install -r experiments/requirements.txt
python -m experiments.circuit_demo sudoku
python -m experiments.circuit_demo lm50
python -m experiments.persistence_demo --arm H
```

[Three-seed results](runs/2026-12-26-circuits/README.md) ·
[Exact prompts](runs/2026-12-26-circuits/prompts.md) ·
[Tools and reproduction](experiments/CIRCUITS.md)

## Give Kimi a 50M language model to inspect

[LM50](experiments/README.md) runs a separate token-efficiency experiment on
FineWeb-Edu with a 12,288-token BPE vocabulary. Read [Kimi's brief](experiments/agent.py)
and the [OpenRouter tool definitions](experiments/tool_specs.py). Kimi can read
tokenized passages, trace predictions through each block, inspect a gradient
window and try a targeted edit on a copy of the model. It sees the change in
feedback loss before deciding whether to keep the edit. The researcher gets
the private validation curve and final test result.

## Background

On Dec 24, 2026, Vals AI posted
[Loch Ericht](https://www.vals.ai/research/hand-built-language-model): 200
GPT-Ada agents set every weight of a 100M-parameter transformer by hand over
73 hours, with no training, and reached 1.54 bits per byte on enwik8. It was
the most-discussed AI post on X that week (9.7K likes, 5.3K bookmarks).
François Chollet replied that plain gradient descent beats it in ~100-200
Muon steps on a laptop. This repo tests both claims at small scale on one
4-core CPU.

## The harness

For hand-programming, the model's source code is `programs/`, an ordered list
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

`run.sh` starts pi with only those tools plus `read`. There is no bash, so the
agent can't train its way out. The rules are in [AGENTS.md](AGENTS.md):
- no gradients or optimisers
- no fitting (least squares, solvers, weight search)
- no corpus statistics
- no file access

A lint in [wsp/rules.py](wsp/rules.py) checks each program before it runs. It
bans those calls and only allows a whitelist of imports.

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
- The default net is tuned for hand-programming: biases, an optional absolute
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

## Run it

```bash
git clone https://github.com/matt-quant-heads-io/weightsmith && cd weightsmith
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./scripts/get_enwik8.sh                        # 100 MB, md5 checked

# hand-programming (runs 1-2)
.venv/bin/python -m wsp.lab init               # or: init --preset gd --init gd --seed 0
export OPENROUTER_API_KEY=...                  # or sign in with `pi auth`
./run.sh --model openrouter/anthropic/claude-sonnet-5.6
#   then e.g. "Get the model below 2.5 bits/byte. Keep a lab notebook."

# gradient-descent baseline
.venv/bin/python baseline/train.py --preset cpu

# expert in the loop with full gradient access (add --gradients norms for Run 3)
.venv/bin/python coach.py --model openrouter/moonshotai/kimi-k3.1-pro --thinking max \
  --segment 20 --out runs/coach
#   add --no-gradients to hide both gradient tensors and norms from the expert
#   after a crash: add --resume (continues from runs/coach/state.pt)
```

Useful lab commands: `python -m wsp.lab eval --split test`, `probe "text"`,
`lens "text"`, `plot attn|weights|loss`, `history`, `revert vNNN`, `build`.
[examples/001_bigram_from_knowledge.py](examples/001_bigram_from_knowledge.py)
is a hand-written starting point: a unigram prior from textbook English letter
order plus a few bigram rules. It goes from 8.00 to 4.61.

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
