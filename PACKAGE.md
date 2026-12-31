# WeightSmith CLI

Run the [WeightSmith](https://github.com/matt-quant-heads-io/weightsmith) Sudoku and ARC experiments on a CPU.
Change a matrix entry, compare two runs, or follow the effect of 200 edits
on a science question. Both demos include their weights and run offline
without an API key or GPU. An [optional extra](#hugging-face-models) adds
support for Hugging Face checkpoints.

[Browser playground](https://matt-quant-heads-io.github.io/weightsmith/) ·
[Sudoku notebook](https://colab.research.google.com/github/matt-quant-heads-io/weightsmith/blob/main/notebooks/01_sudoku.ipynb) ·
[ARC notebook](https://colab.research.google.com/github/matt-quant-heads-io/weightsmith/blob/main/notebooks/02_arc.ipynb)

## Install

Use a fresh Python 3.10 or newer environment. The **distribution** is
`weightsmith-sdk`. The **command** is `weightsmith`. The PyPI package named
`weightsmith` belongs to another project. This release supports command-line use.

```bash
python -m pip install https://github.com/matt-quant-heads-io/weightsmith/archive/refs/tags/v0.4.0.zip
```

```bash
weightsmith --help
weightsmith demo sudoku
weightsmith demo sudoku --no-rollback
weightsmith demo arc
weightsmith playground
```

If the executable directory is outside your PATH, use `python -m weightsmith_cli`
in place of `weightsmith`. Use `weightsmith playground --no-open --output lab.html`
to save the self-contained browser playground on a headless machine.

### Try the one-weight challenge

Open the [playground](https://matt-quant-heads-io.github.io/weightsmith/) or run
`weightsmith playground`. Pick one of 1,024 output weights and change a
prediction while preserving six others. Three checks appear as you drag and
three more appear when you press **Test edit**. Each challenge uses saved
Qwen3-0.6B activations. The target token is absent from every input, so only
its output logit changes. The browser updates full-vocabulary probabilities.

**Share** creates a replay link. **Export edit** produces a configuration
for the target prompt. Install the optional dependencies below and run
`weightsmith experiment run edit.json` to verify it with the full model.
You can also switch to [Sudoku](https://matt-quant-heads-io.github.io/weightsmith/#sudoku)
to explore a recurrent transformer.

## Hugging Face models

Install the optional `hf` dependencies to run a reversible edit on a language
model. The first demo downloads Qwen3-0.6B (about 1.5 GB).

```bash
python -m pip install 'weightsmith-sdk[hf] @ https://github.com/matt-quant-heads-io/weightsmith/archive/refs/tags/v0.4.0.zip'
weightsmith demo hf
weightsmith tools
weightsmith inspect hf L0.wq --rows 2 --cols 4 --offline
```

The [tool guide](https://github.com/matt-quant-heads-io/weightsmith/blob/main/TOOLS.md)
includes twelve operations, a complete Qwen example and an interactive
JSON interface. Run `weightsmith tools --json` to print function schemas.
The optional subset optimizer requires `--allow-training` and separate data.

Pass `--model` with a public Hub ID or a local directory to choose a different
checkpoint. The [Hugging Face guide](https://github.com/matt-quant-heads-io/weightsmith/blob/main/HUGGINGFACE.md)
covers model initialization, weight layouts, JSONL evaluation and checkpoint export.

## Test a weight edit

The default puzzle takes **87 loops** to solve. Turn off rollback and the
network stops at loop 19 with an incomplete board. To try another puzzle, pass
`--puzzle` followed by 81 digits in row order, with `.` or `0` for blanks.
The default budget is 512 loops. Set `--loops 40000` for the research limit.

Inspect the rollback connection. With no matrix name, the command lists all
tensor shapes. Windows start at zero-based offsets and span up to 32 × 32 entries.

```bash
weightsmith inspect sudoku L3.down --row 0 --col 125 --rows 1 --cols 1
```

Save this as `edit.yaml` or download a JSON configuration from the Sudoku tab.

```yaml
task: sudoku
loops: 512
edits:
  - {matrix: L3.down, row: 0, col: 125, value: 0}
```

```bash
weightsmith experiment run edit.yaml --json
```

The CLI scores the original model, assigns the listed values in order, and
scores the edited copy on the same input. All changes are in memory. Each run
accepts 1–256 scalar assignments, with zero-based row and column indices in
the repository’s `x @ W` orientation. Configuration files contain data only.

## Replay the ARC study

Use `--arm feedback` or `--arm control` to select the Kimi session with or
without outcome feedback. Both programmers had edit memory. Select a checkpoint
with `--round` from 0 to 200. Supply a question and two or more choices to
replace the example.

```bash
weightsmith demo arc --arm feedback --round 50 --json
weightsmith demo arc "Which object gives Earth sunlight?" "the moon" "the sun" "a leaf"
weightsmith inspect arc L5.w2 --arm control --round 200 --row 0 --col 504
```

ARC scores are yes-minus-no logits rounded to four decimal places. All top ties
are marked. The scores rank options and have no probability calibration. To test an
intervention, save this configuration and run `weightsmith experiment run arc.yaml`.

```yaml
task: arc
arm: feedback
round: 200
question: Which object gives Earth sunlight?
choices: [the moon, the sun, a leaf]
edits:
  - {matrix: head, row: 511, col: 10180, value: 0}
```

## Reproducibility

GitHub Pages serves the standalone playground from the
[`gh-pages` branch](https://github.com/matt-quant-heads-io/weightsmith/tree/gh-pages).
From a checkout, run `python -m weightsmith_cli playground --no-open --output index.html`
to build the same page locally. **Share** links open the public playground
with the selected challenge, weight and change encoded in the URL.

The [export script](https://github.com/matt-quant-heads-io/weightsmith/blob/main/scripts/export_cli_weights.py)
compiles the published Sudoku program and checks the two sets of 200 ARC
checkpoints against the original PyTorch digests. The wheel stores sparse
numbers and reconstructs float32 matrices for NumPy inference. The browser
runs the Sudoku network directly in JavaScript. Small floating-point differences
can affect borderline scores and long trajectories. Use the
[research checkout](https://github.com/matt-quant-heads-io/weightsmith#research-setup) for the original PyTorch
implementation, full scoring protocols, training and teacher sessions.

[Sudoku study](https://github.com/matt-quant-heads-io/weightsmith/tree/main/runs/2026-12-26-sudoku) ·
[ARC study](https://github.com/matt-quant-heads-io/weightsmith/tree/main/runs/2026-12-26-feedback) ·
[Security](https://github.com/matt-quant-heads-io/weightsmith/blob/main/SECURITY.md) ·
[MIT license](https://github.com/matt-quant-heads-io/weightsmith/blob/main/LICENSE)
