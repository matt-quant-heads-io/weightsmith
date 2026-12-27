<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/weightsmith-dark.svg">
    <img src="assets/weightsmith.svg" width="400" alt="WeightSmith">
  </picture>
</h1>

**Can an LLM build a working neural network by writing its weights?** WeightSmith
lets a model inspect tensors, change specific weights with a program, and test
the result. You can replay accepted edits, remove a circuit, or compare
the programmed model with ordinary training.

On Sudoku, a five-block network solved **4,096 of 4,096 hard puzzles** with
1,976 nonzero weights and zero training steps. Humans wrote the first three
blocks. Kimi wrote the last two. On English text, ordinary training still won.

[Run it locally](#run-it) · [Write a weight program](#make-your-own-edit) · [Run an LLM](#run-a-teacher-on-arc) · [Compare five teachers](#five-teachers-at-their-highest-reasoning-settings) · [Experiments](#choose-an-experiment)

## Run it

**Just want to watch?** Download the [Sudoku replay](runs/2026-12-26-sudoku/replay.html?raw=1)
and open the HTML file in a browser. Step through individual guesses and watch
the network recover from a contradiction. The file works offline.

**Run the model yourself.** The two demos below run on CPU with the programs
in this repository. They need no API key, rented GPU, training run or dataset
download. Use Bash on Linux with Git and Python 3.11 or 3.12. On Ubuntu or
Debian, install missing system packages with
`sudo apt install git python3 python3-venv libseccomp2 curl unzip`.

```bash
git clone https://github.com/matt-quant-heads-io/weightsmith.git
cd weightsmith
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r experiments/requirements.txt

mkdir -p lab
python -m experiments.sudoku_demo --html lab/sudoku.html
```

You should see `Verified solution after 87 loops` and a completed grid. Open
`lab/sudoku.html` for the replay. To supply your own puzzle, add `--puzzle`
followed by 81 characters in row order, using a dot or zero for each blank.

Now try a 50M-parameter transformer that Kimi programmed to rank science answers.

```bash
python -m experiments.feedback_replay "Which object gives Earth sunlight?" "the moon" "the sun" "a leaf"
```

Look for `"top": true` next to `"the sun"`. The output lists the active circuits
and their contributions for each choice. Add `--round 50` to rewind this
200-edit session. Change the question and options to investigate mistakes.

Run all commands from the repository root. In a fresh shell, reactivate with
`source .venv/bin/activate`. For CUDA experiments use a separate environment
with a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) in
place of the CPU wheel. Run `python -m unittest discover -v` for the offline tests.

## Make your own edit

The byte-level lab starts with a zeroed transformer. This example adds a
handwritten prior over English bytes, measures the first 128 KiB of development
text, and rebuilds the same weights from the program. It uses the 100 MB
enwik8 corpus. No model API is involved.

```bash
./scripts/get_enwik8.sh
export WSP_DATA="$PWD/data/enwik8"
export WSP_ROOT=lab/hand
python -m wsp.lab init
python -m wsp.lab apply examples/001_bigram_from_knowledge.py -m "Add English byte priors"
python -m wsp.lab history
python -m wsp.lab probe "the sun"
python -m wsp.lab build
```

The example went from **8.0000 to 4.6110 bits per byte**. Lower is better.
`build` should report that the rebuilt weights match. Copy the
[example program](examples/001_bigram_from_knowledge.py), change its
`program(W, cfg, lib)` function, and apply the new file as another edit.
Use `python -m wsp.lab revert 0` to restore the initial weights.

The lab stores programs under `$WSP_ROOT/programs` and checkpoints under
`$WSP_ROOT/lab`. Choose a new root for a fresh experiment. Run `init` once
per root. The original byte lab executes Python locally, so inspect programs
before running them and use an isolated environment for generated code.

## Run a teacher on ARC

This optional experiment makes **paid OpenRouter calls**. A teacher receives
three labeled science questions per round and makes one edit to a 50M student.
It can inspect weights and recall earlier edits. This comparison withholds
scores and gradients from the teacher. There are 50 accepted edits and up to
32,768 completion tokens per call, including reasoning. A single edit can take
several calls. Set a provider spending limit before starting.

Download the pinned ARC-Easy development file. The controller checks its
digest and uses the tokenizer bundled in the repo.

```bash
mkdir -p data/arc
arc=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
curl -fsSL "$arc/ARC-Easy/validation-00000-of-00001.parquet" -o data/arc/validation.parquet
```

Use a secret manager or enter an OpenRouter key at the hidden Bash prompt.
Entering the key this way keeps it out of shell history. The subshell drops
the key it reads when the run exits.

```bash
(
  set +x
  unset VAST_API_KEY VASTAI_API_KEY
  if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    IFS= read -r -s -p "OpenRouter key: " OPENROUTER_API_KEY || exit 1
    printf '\n'
  fi
  export OPENROUTER_API_KEY
  python -m experiments.teacher_program kimi --root lab/teachers/arc --show-limits
)
```

Check `lab/teachers/arc/kimi/control/ledger.jsonl` for edits and
`usage.jsonl` for call counts, tokens and cost. Repeat the command to resume
an interrupted session. A completed run writes `lock.json`. Use a fresh root
for another run. The other teacher names are `astra`, `opus`, `qwen` and
`carbon`. Availability depends on the [pinned catalog](runs/2026-12-26-teachers/models.json).
The [full protocol](experiments/TEACHERS.md) covers running all five in
parallel, the additional evaluation data and the matched AdamW controls.

**Keep keys private.** No command here needs a Vast.ai key. If you rent a GPU,
keep billing credentials on the controller. Keep keys out of code, notebooks,
prompts, logs and commits. Review generated artifacts before sharing them.
See [credential handling and release checks](SECURITY.md).

## Choose an experiment

| Goal | Start here |
|---|---|
| Examine a solver's guesses and rollback | [Sudoku programs and ablations](runs/2026-12-26-sudoku/README.md) |
| Change a head, a matrix slice or several layers | [LM50 tools and examples](experiments/README.md#what-kimi-sees) |
| Give a programmer memory and performance feedback | [ARC editing loop](experiments/FEEDBACK.md) |
| Compare five LLMs on Sudoku and science QA | [Results and controls](runs/2026-12-26-teachers/README.md) · [Protocol](experiments/TEACHERS.md) |
| Repeat the 200-edit study across seeds | [Replication instructions](experiments/REPLICATION.md) |
| Protect selected weights while training | [Weight protection](experiments/PERSISTENCE.md) |
| Run the byte-level baseline, interactive agent or coach | [enwik8 guide](ENWIK8.md#run-the-byte-lab) |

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

[Watch it backtrack](runs/2026-12-26-sudoku/replay.html?raw=1) ·
[Results and ablations](runs/2026-12-26-sudoku/README.md) ·
[Read the weight programs](runs/2026-12-26-sudoku/programs.md)

## Five teachers at their highest reasoning settings

![ARC-Easy development accuracy over 50 weight edits per teacher, with a separate Sudoku solve and five ARC-Challenge examples](runs/2026-12-26-teachers/weightsmith.gif)

The curves show student accuracy on 570 ARC-Easy **development** questions,
including the 150 each teacher saw. The Sudoku board replays the original
solver. The ARC-Challenge examples show the answer key.

Each teacher made 50 edits to its own copy of the same 50M transformer.
Claude Opus 5.6 led on the 2,225 **held-out ARC-Easy** questions. How much
it helped depended on how we scored ties.

| Held-out ARC-Easy | Opus, shared credit | AdamW, shared credit | Opus, unique answers | AdamW, unique answers |
|---|---:|---:|---:|---:|
| 50 edits or 50 AdamW steps | 38.00% | 26.19% | 25.53% | 26.08% |
| Then 200 AdamW steps, batch 3 | 30.96% | 26.40% | 30.79% | 26.12% |
| Then 200 AdamW steps, batch 16 | 36.47% | 28.22% | 36.31% | 28.22% |

The Opus student tied on 1,089 questions after editing. The planned rule
splits one point among tied winners. Giving ties zero credit erased its
lead over five AdamW runs. After the batch-16 continuation it tied on just
nine questions and led under both rules. Each continuation started from
round 50. One session per teacher leaves repeatability open.

On a separate Sudoku task, Astra, Opus and Carbon each wrote a program that
solved all 2,048 reserved grids. The fresh Kimi program solved 770 and Qwen
solved 721.

[All five teachers and controls](runs/2026-12-26-teachers/README.md) ·
[Interactive results](runs/2026-12-26-teachers/replay.html?raw=1) ·
[Sudoku programs](runs/2026-12-26-teachers/sudoku/README.md) ·
[Reproduce](experiments/TEACHERS.md)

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

## Original byte-level experiments

The [enwik8 report](ENWIK8.md) covers the original inspiration, tools, prompts,
learning curves and all three runs. Plain Muon scored **1.562 bits per byte**,
Muon with a Kimi coach scored 1.581 and the best hand-programmed network
scored 2.93. Lower is better.

## Repository layout

| Path | Contents |
|---|---|
| [wsp/](wsp/) | Model, weight operations, program execution and training |
| [experiments/](experiments/) | Task-specific tools, prompts, controllers, scoring and replays |
| [runs/](runs/) | Frozen programs, measurements and offline reports |
| [examples/](examples/) | A first byte-level weight program |
| [tests/](tests/) | Offline tests for the harness and published results |

The source code uses the [MIT license](LICENSE). Third-party datasets and
provider APIs have their own terms.
