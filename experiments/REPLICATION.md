# Repeating the Sudoku and LM50 studies

The [protocol](../runs/2026-12-26-replication/plan.md) defines the fixed samples, training schedules and comparisons. Run from the repository root using Python 3.11+, the [experiment dependencies](requirements.txt), and Linux with libseccomp2 for the Sudoku compiler. Use new working directories. Only the two sections that request new designs need an OpenRouter key and incur model charges.

## Sudoku

Get the pinned Sudoku-Extreme CSVs from the [original study](CIRCUITS.md#reproduce-sudoku). The original solver and three new designs use the same five recurrent blocks. We exclude the earlier 2,048 puzzles by row number and by their contents, then exclude the 16 training grids. For the AdamW reference the same transformer shapes run four times, with no hand-written constraint circuit. All 185,856 parameters are trainable.

### Re-evaluate the frozen programs

```sh
cp -R runs/2026-12-26-replication/sudoku lab-sudoku
python -m experiments.repeat_sudoku train --root lab-sudoku
python -m experiments.repeat_sudoku prepare --root lab-sudoku
python -m experiments.repeat_sudoku predict --root lab-sudoku --device cuda
python -m experiments.repeat_sudoku score --root lab-sudoku
```

CPU prediction is supported but can take a long time with the full 40,000-step limit. The inputs for prediction contain only the weight matrices and puzzles. Score joins the answers locally. Every missing fixed point, changed given, tie, non-finite prediction or failed reference or unit check counts as a miss. The fixed-depth supervised baseline is exempt from the fixed-point check. Its trainable weights are recreated from seeds. PyTorch version and hardware can affect numerical results.

### Request three new designs

Set `OPENROUTER_API_KEY` outside the repository. Use the unmodified prompt and controller. Each session has 12 API turns and at most six submitted programs. Record a failure to choose a solver even if one or more candidates were measured. The archived third session has its last measured attempt in `last.json` for diagnostic use only.

```sh
for i in 1 2 3; do
  python -m experiments.sudoku_design --out "lab/sudoku/run$i"
done
```

Use this new root for the four evaluation commands above. The predictions are indexed by source and sample row, with separate columns for unfinished programs.

## Science QA

Use the [pinned data files](FEEDBACK.md#reproduce-the-data-and-scores). The new sessions use the same development order and original memory interface as the earlier no-feedback study. Each session gets three labeled examples per turn and a record of its changes. It cannot inspect scores, gradients or test questions.

### Request five new programs

```sh
for pair in 77 78 79 80 81; do
  python -m experiments.repeat_program "$pair" --root lab/new-programs
done
```

The numbers identify the paired AdamW seeds. Kimi sampling is stochastic. Each program has its own folder and lock. To resume an incomplete session, invoke the same command with the same folder. Use `--programs lab/new-programs` for prepare, seal and score below when working with new programs.

### Reproduce all training runs using the archived Kimi programs

```sh
set -e
python -m experiments.repeat_arc prepare --verify-all
for pair in 77 78 79 80 81; do
  python -m experiments.repeat_train train --pair "$pair" --data lab/repeat/data --out lab/repeat/trained
done
python -m experiments.repeat_arc seal
for pair in 77 78 79 80 81; do
  python -m experiments.repeat_train test --pair "$pair" --data lab/repeat/data --out lab/repeat/trained
done
python -m experiments.repeat_arc score
```

Train and test default to CUDA. The reference uses PyTorch 2.8.0, BF16 autocasting during updates, FP32 parameters and FP32 inference with TF32 disabled. Keep about 10 GB free for checkpoints. The five pairs can run concurrently on separate devices. Train every pair before sealing the evaluation inputs. The test step validates all model digests. Only the final scoring step needs answer keys. It outputs aggregated scores, per-question credits and a log of training loss, learning rate and gradient norm in `lab/repeat/report`.

### Where each phase starts

| Output | First 200 steps | Next 200 steps | Labeled presentations |
|---|---|---|---:|
| program | Kimi, 3 questions | Stop | 600 |
| matched | AdamW, 3 questions | Stop | 600 |
| scratch | AdamW, 16 questions | Stop | 3,200 |
| hybrid3 | Kimi, 3 questions | New AdamW, 3 questions | 1,200 |
| restart3 | AdamW, 3 questions | New AdamW, 3 questions | 1,200 |
| continuous3 | AdamW, 3 questions | Same AdamW, 3 questions | 1,200 |
| hybrid16 | Kimi, 3 questions | New AdamW, 16 questions | 3,800 |
| restart16 | AdamW, 3 questions | New AdamW, 16 questions | 3,800 |
| continuous16 | AdamW, 3 questions | Same AdamW, 16 questions | 3,800 |

Every 200-step optimizer uses the original schedule. The uninterrupted arms keep their optimizer state and use one cosine decay over 400 steps. The three-question arms continue the original sequence from the 601st presentation. The larger second phase uses the original shuffled 16-question batches. Each hybrid starts with Kimi's full checkpoint, including its output rows. All layers are free to change. There is no intermediate selection or data-dependent stopping.

Report means and sample standard deviations over the five runs. The paired Student t intervals use four degrees of freedom and describe variation across those five pairs, conditional on the test set. They are approximate with such a small sample. The paired question bootstrap instead resamples question indices shared by all models and keeps the five actual pairs fixed. Neither procedure accounts for changing the task, prompts, scoring rules or teacher pretraining.

### Check all recorded edits and view the measurements

With the pinned development split, replay a whole session locally. The audit rebuilds the recorded changes one by one and checks every weight hash and development measurement. It makes no API calls. Replace 77 with any of 78 through 81 for the other sessions.

```sh
python -m experiments.feedback_audit --root runs/2026-12-26-replication/arc/77 --arm control --out lab/audit77.json
python -m experiments.replication_view --out lab/replay.html
```

The viewer works offline with the archived results alone. Select a split and scoring rule to compare all five pairs, including unique winners, tie rates and choice loss in nats. The training panel averages each group of ten steps over the five runs and shows gradient norms before clipping on a log scale.
