<h1 align="center">Weight-space programming</h1>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/weightsmith-dark.svg">
    <img src="assets/weightsmith.svg" width="350" alt="WeightSmith">
  </picture>
</p>

<p align="center">
  <a href="#run-it"><img src="assets/readme/quickstart.svg" alt="Quickstart"></a>
  <a href="#make-your-own-edit"><img src="assets/readme/edit.svg" alt="Edit weights"></a>
  <a href="#run-a-teacher-on-arc"><img src="assets/readme/teacher.svg" alt="Run an LLM"></a>
  <a href="#results"><img src="assets/readme/results.svg" alt="Results"></a>
</p>

<p align="center">
  <a href="https://matt-quant-heads-io.github.io/weightsmith/"><strong>Try the playground</strong></a> ·
  <a href="https://colab.research.google.com/github/matt-quant-heads-io/weightsmith/blob/main/notebooks/01_sudoku.ipynb">Sudoku in Colab</a> ·
  <a href="https://colab.research.google.com/github/matt-quant-heads-io/weightsmith/blob/main/notebooks/02_arc.ipynb">ARC in Colab</a> ·
  <a href="#hugging-face-models">Hugging Face</a> ·
  <a href="TOOLS.md">Editing tools</a> ·
  <a href="PACKAGE.md">CLI guide</a>
</p>

**WeightSmith** lets you or an LLM program a neural network’s weights in
Python. Edit a single weight, an attention head or several layers at once.
Replay each change to see how it affects predictions.

A [five-block network](#sudoku-extreme) solved **4,096 of 4,096 Sudoku-Extreme puzzles**
without training. [Watch it backtrack](runs/2026-12-26-sudoku/replay.html?raw=1)
or [compare five LLMs on ARC-Easy](runs/2026-12-26-teachers/replay.html?raw=1).
Save either replay as an `.html` file and open it offline.

## Run it

**[Can you make Qwen answer 2 + 2 = 5?](https://matt-quant-heads-io.github.io/weightsmith/)**
Change one output weight while preserving six other predictions. Pick a point
on the map, drag the slider and choose **Test edit**. Try all four challenges,
share a replay or export the edit to run on [Qwen3-0.6B](#hugging-face-models).
The browser uses saved activations and recomputes the affected logit locally.
There is no model download.

In the [Sudoku playground](https://matt-quant-heads-io.github.io/weightsmith/#sudoku),
choose **See first difference** to watch two neural networks diverge.
Try your own puzzle, toggle branching and rollback or export a configuration.

**Run a notebook.** Open [Sudoku](https://colab.research.google.com/github/matt-quant-heads-io/weightsmith/blob/main/notebooks/01_sudoku.ipynb)
or [ARC](https://colab.research.google.com/github/matt-quant-heads-io/weightsmith/blob/main/notebooks/02_arc.ipynb) in Google Colab
and choose **Runtime → Run all**. A CPU runtime is enough for both.

**Install the CLI.** In a Python 3.10+ environment, run this command once.
The CLI includes both models and the tokenizer. The demos work offline
without PyTorch, a GPU or API keys.

```bash
python -m pip install https://github.com/matt-quant-heads-io/weightsmith/archive/refs/tags/v0.4.0.zip
```

```bash
weightsmith demo sudoku
weightsmith demo sudoku --no-rollback
weightsmith demo arc
weightsmith playground
```

The first command solves the example in **87 loops**. With rollback off,
the network stops at **19** with an incomplete grid. The ARC demo ranks
three answers to a science question. The last command opens an offline
copy of the playground.

See the [CLI guide](PACKAGE.md) to inspect matrices, test your own edits
and compare any of 200 ARC rounds with the starting model. The distribution
is named `weightsmith-sdk` and the command is `weightsmith`. The package named
`weightsmith` on PyPI belongs to another project.

## Hugging Face models

Try one reversible edit on **Qwen3-0.6B**. The optional `hf` install adds PyTorch
and Transformers. The first demo downloads about 1.5 GB of model files.
It runs on CPU by default and needs no API key.

```bash
python -m pip install 'weightsmith-sdk[hf] @ https://github.com/matt-quant-heads-io/weightsmith/archive/refs/tags/v0.4.0.zip'
weightsmith demo hf
weightsmith inspect hf L0.wk --rows 2 --cols 4 --offline
```

The demo asks Qwen to complete “The capital of France is”, zeros the output
column for “ Paris”, then restores it. In our CPU run the top token changed
from “ Paris” to “ located” and back. The CLI checks both the restored weights
and the evaluation results. This is a single prediction check.

Use the [Hugging Face guide](HUGGINGFACE.md) to bring a checkpoint, start
from random or zero weights, run [a two-layer intervention](examples/qwen.yaml)
on your own examples and save the edited model.

### Advanced weight editing

Which layers help Qwen predict " Paris"? [Twelve tools](TOOLS.md) let you
rank blocks by their measured effect, patch activations between prompts,
test competing weight changes and undo a trial. From a checkout with the
`hf` extra installed, try the [Qwen example](examples/tools.yaml).

```bash
weightsmith tools
weightsmith experiment run examples/tools.yaml
```

Use [interactive mode](TOOLS.md#live-calls) for a live agent or
[`--json` reports](HUGGINGFACE.md#run-an-experiment) for repeatable experiments.
Subset training requires a separate training file and `--allow-training`.

## File structure

```text
weightsmith/
├── weightsmith_cli/  CLI, models and browser playground
├── notebooks/       Colab walkthroughs
├── wsp/             Weight editor
├── examples/        First program and Qwen experiment
├── experiments/     Demos and tools
├── runs/            Study reports
├── programs/        Saved edits
├── baseline/        Muon training
├── scripts/         Data, model export and checks
└── tests/           Offline tests
```

## Research setup

Use the full research checkout to write weight programs, train models,
run a teacher or reproduce the studies in PyTorch. You’ll need Linux, Bash,
Git, libseccomp and Python 3.11 or 3.12. Both demos below run on CPU
without an API key or dataset download.

<details>
<summary>Install system packages on Ubuntu or Debian</summary>

```bash
sudo apt install git python3 python3-venv libseccomp2 curl unzip
```

Check `python3 --version` before creating the virtual environment. If your
system uses another version, use `python3.12` or `python3.11` for the `venv`
command below. The optional experiments use `curl` and `unzip`.

</details>

### 1. Install the research dependencies

```bash
git clone https://github.com/matt-quant-heads-io/weightsmith.git
cd weightsmith
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/requirements.txt
```

Stay in the `weightsmith` directory for the rest of the guide.
In a new shell, run `source .venv/bin/activate` again.

### 2. Solve a Sudoku puzzle

```bash
mkdir -p lab
python -m experiments.sudoku_demo --html lab/sudoku.html
```

Look for `Verified solution after 87 loops`. Open `lab/sudoku.html` to step
through guesses and see how the network recovers from a contradiction.
For your own puzzle, add `--puzzle` followed by 81 characters in row order.
Use `0` or `.` for blanks.

### 3. Ask a science question

Replay a 50M-parameter transformer that Kimi programmed to rank answers.

```bash
python -m experiments.feedback_replay \
  "Which object gives Earth sunlight?" \
  "the moon" "the sun" "a leaf"
```

Look for `"top": true` next to `"the sun"`. The output shows how each circuit
contributed to the score. Add `--round 50` to compare an earlier version with
the final model after 200 edits. The [experiment guides](#experiments-and-guides)
cover the data, prompts and training controls for each study.

<details>
<summary><strong>More CPU demos and offline tests</strong></summary>

```bash
# Replay the final science program. Add --trial 1 for the first version.
python -m experiments.qa_demo

# Run two circuits written by Kimi
python -m experiments.circuit_demo sudoku
python -m experiments.circuit_demo lm50

# Inspect the copy circuit before training
python -m experiments.persistence_demo --arm H

# Check the harness and published results
python -m unittest discover -v
```

For GPU experiments, create a separate environment with a
[CUDA build of PyTorch](https://pytorch.org/get-started/locally/) in place of
the CPU wheel, then install the experiment requirements.

</details>

## Make your own edit

Make the model more likely to predict `h` after `t` by changing one weight.
Start with the [research setup](#research-setup). The commands below download the 100 MB
enwik8 corpus and apply a [program for English text](examples/001_bigram_from_knowledge.py)
to a transformer with all weights set to zero.

```bash
./scripts/get_enwik8.sh
export WSP_DATA="$PWD/data/enwik8"
export WSP_ROOT=lab/hand
python -m wsp.lab init
python -m wsp.lab apply examples/001_bigram_from_knowledge.py \
  -m "Add English byte priors"
python -m wsp.lab probe "th"
```

The program cuts the loss from **8.0000 to 4.6110 bits per byte** on the
first 128 KiB of development text. Look for `h:0.11` in the second row of
the probe. In the same shell, add 2 to the weight connecting `t` to `h`.

```bash
cat > lab/after_t.py <<'PY'
def program(W, cfg, lib):
    W["head"][lib.b("t"), lib.b("h")] += 2.0
PY

python -m wsp.lab apply lab/after_t.py -m "Boost h after t"
python -m wsp.lab probe "th"
python -m wsp.lab history
python -m wsp.lab build
```

The probability of `h` after `t` rises from **11% to 48%**. The effect on
the full sample is small. In `history`, loss falls from 4.6110 to 4.6102
bits per byte. `build` replays the programs and checks that the weights match.

Run `python -m wsp.lab revert 1` to undo this edit. Use a new `WSP_ROOT` for
each experiment. The [byte lab](ENWIK8.md#run-the-byte-lab) runs Python locally.
Review generated code and [run it in isolation](SECURITY.md#running-experiments).

## Run a teacher on ARC

**This optional run makes paid OpenRouter calls.** A teacher LLM gets three
labeled ARC-Easy science questions per round. It can inspect the 50M student’s
weights, recall earlier edits and change one circuit. This protocol hides
scores and gradients from the teacher. To share scores, use the
[feedback experiment](experiments/FEEDBACK.md).

<details>
<summary><strong>Start or resume a 50-edit session with Kimi</strong></summary>

Finish the [research setup](#research-setup) and set a spending limit with your provider.
One edit can take several calls. Each call allows up to 32,768 completion tokens,
including reasoning. The controller sends development examples and the
teacher’s work to OpenRouter.

Download the pinned ARC-Easy development split. The controller checks its
digest and uses the tokenizer bundled in the repository.

```bash
mkdir -p data/arc
arc=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
curl -fsSL "$arc/ARC-Easy/validation-00000-of-00001.parquet" \
  -o data/arc/validation.parquet
```

Supply `OPENROUTER_API_KEY` through a secret manager or use the hidden Bash
prompt below. The prompt keeps the key out of shell history. No Vast.ai key
is needed. See [credential handling](SECURITY.md).

```bash
(
  set +x
  unset VAST_API_KEY VASTAI_API_KEY
  if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    IFS= read -r -s -p "OpenRouter key: " OPENROUTER_API_KEY || exit 1
    printf '\n'
  fi
  export OPENROUTER_API_KEY
  python -m experiments.teacher_program kimi \
    --root lab/teachers/arc --show-limits
)
```

The `--show-limits` flag tells Kimi its token budget in each prompt.
The controller writes to `lab/teachers/arc/kimi/control/`. Check `ledger.jsonl`
for accepted edits and `usage.jsonl` for tokens and cost. Repeat the command to
resume an interrupted session. After `lock.json` appears, choose a new `--root`
to start another run.

Replace `kimi` with `astra`, `opus`, `qwen` or `carbon` if the
[pinned model](runs/2026-12-26-teachers/models.json) is available.
The [full protocol](experiments/TEACHERS.md) covers parallel runs, evaluation
and matched AdamW controls.

</details>

## Results

![ARC-Easy development accuracy over 50 edits per teacher, a separate Sudoku solver and five ARC-Challenge examples](runs/2026-12-26-teachers/weightsmith.gif)

The curves track **570 ARC-Easy development questions**, including the 150
each teacher saw. The board shows a different network solving Sudoku.
The ARC-Challenge examples show the answer key.

### Sudoku-Extreme

The [original solver](runs/2026-12-26-sudoku/README.md) solved **4,096 of
4,096 puzzles** across two studies with 1,976 nonzero weights and zero
training steps. Humans wrote the first three blocks. Kimi wrote the
[two blocks that make and undo guesses](runs/2026-12-26-sudoku/programs.md).

In the [repeat study](runs/2026-12-26-replication/sudoku/README.md), setting one
rollback weight to zero cut the score from 2,048 solves to 369. We also asked
Kimi to write the solver again. Two new programs each solved 770 puzzles.
A third session ended without selecting a program.

### Five teachers on ARC-Easy

Each teacher made 50 edits to a separate copy of the same 50M transformer.
The control took 50 AdamW steps on the same questions. We scored each student
on **2,225 held-out questions**. Shared credit splits a point among tied
winners. Unique credit counts only a single correct winner.

| Teacher or control | Shared credit | Unique credit |
|---|---:|---:|
| Claude Opus 5.6 | **38.00%** | 25.53% |
| Gemini 4 Carbon | 32.60% | 14.56% |
| GPT-6.3 Astra | 32.15% | 15.15% |
| Kimi K3.1 Pro | 27.95% | 6.92% |
| Qwen4 Max | 27.94% | 7.82% |
| AdamW, five-seed mean | 26.19% | **26.08%** |

The Opus student tied on 1,089 questions. Its lead disappeared when ties
earned zero. After 200 more AdamW steps with 16 questions per step, it scored
**36.31%** on unique answers against **28.22%** for the control. Each teacher
ran once, so these rankings may change across runs.

[Full comparison](runs/2026-12-26-teachers/README.md) ·
[Interactive results](runs/2026-12-26-teachers/replay.html?raw=1) ·
[Five Sudoku programs](runs/2026-12-26-teachers/sudoku/README.md) ·
[Reproduction guide](experiments/TEACHERS.md)

### Can weight edits replace pretraining?

We have yet to see a pretraining speedup. On FineWeb-Edu, the model with a
[programmed copy circuit](runs/2026-12-26-circuits/README.md) needed **4.4%
more tokens** than ordinary initialization to reach the same English validation
target. In a [separate study](runs/2026-12-26-persistence/README.md), protecting
programmed weights during training cost **12.2% more tokens**.

On [English Wikipedia](ENWIK8.md#original-byte-level-experiments), plain Muon
scored 1.562 bits per byte, Muon with a Kimi coach scored 1.581 and the best
hand-programmed model scored 2.93. Lower is better.

## Experiments and guides

| Experiment | What to explore |
|---|---|
| [Sudoku](runs/2026-12-26-sudoku/README.md#reproduce-it) | Run the solver and [disable one weight](runs/2026-12-26-sudoku/README.md#change-one-weight). |
| [Science QA](runs/2026-12-26-arc/README.md) | Read the [prompt](runs/2026-12-26-arc/prompts.md) and [eight programs](runs/2026-12-26-arc/programs.md) that scored 30.49% on ARC-Easy and 21.16% on ARC-Challenge. |
| [Memory and feedback](experiments/FEEDBACK.md) | [Compare 200 edits](runs/2026-12-26-feedback/README.md) with and without feedback on ARC-Easy, ARC-Challenge and OpenBookQA. |
| [Replication](experiments/REPLICATION.md) | [Compare five Kimi runs](runs/2026-12-26-replication/README.md) with matched AdamW steps, then continue training. |
| [LM50 tools](experiments/README.md#what-kimi-sees) | Inspect gradients, edit layers or matrix slices, and read the [prompt](experiments/agent.py) and [tools](experiments/tool_specs.py). |
| [Copy circuits](experiments/CIRCUITS.md) | Run [Kimi’s programs](runs/2026-12-26-circuits/programs.md) and [protect selected weights](experiments/PERSISTENCE.md) during training. |
| [Byte modeling](ENWIK8.md) | Run the original enwik8 lab, Muon baseline and Kimi coach. |

**More offline replays** · [Science QA](runs/2026-12-26-arc/replay.html?raw=1) ·
[Feedback](runs/2026-12-26-feedback/replay.html?raw=1) ·
[Replication](runs/2026-12-26-replication/replay.html?raw=1) ·
[Protected weights](runs/2026-12-26-persistence/comparison.html?raw=1)

---

[Back to quickstart](#run-it) · [Security](SECURITY.md) · [MIT license](LICENSE)

Third-party datasets and provider APIs have their own terms.
