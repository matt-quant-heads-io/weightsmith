# Does programming LM50 give AdamW a head start?

**Kimi alone scored 33.21% on reserved ARC-Easy. Conventional training scored 28.17%.** Even the lowest of five new Kimi scores (32.22%) exceeded the highest of five conventional scores (28.90%). The advantage did not carry over to ARC-Challenge or OpenBookQA.

**Subsequent training reduced average ARC-Easy accuracy.** Adding 200 AdamW updates with three questions per batch lowered every programmed student's score. A larger batch preserved more of the advantage. Both approaches beat the corresponding AdamW-only control on average. With the smaller batch the margin was uncertain across runs.

[Download the offline plots](replay.html?raw=1) · [Protocol](plan.md) · [How to reproduce](../../experiments/REPLICATION.md) · [All five Kimi programs](arc/README.md) · [Fresh Sudoku study](sudoku/README.md)

## 1. Sudoku first

The [original solver](../2026-12-26-sudoku/README.md) solved 2,048 of 2,048 previously unused Sudoku-Extreme puzzles. Removing one rollback weight reduced that to 369. Three independent Kimi sessions produced two selected designs and one incomplete session. We froze the candidates before testing. Both selections solved the same 770 puzzles (37.60%). The last candidate from the unfinished session did the same. None recreated the original solver's performance.

Three supervised AdamW models trained on 16 puzzles each solved zero full held-out grids. They had four recurrent passes and no hand-built constraint logic, while the programmed solver had up to 40,000 passes and three human-designed blocks. See the [failure analysis, checks and controls](sudoku/README.md) for why this comparison cannot identify the better optimizer.

## 2. Repeat the science result

We ran the [prior memory condition](../2026-12-26-feedback/README.md) without outcome feedback five more times. Kimi K3.1 Pro saw the same 570 labeled development items, three at a time, and a record of its previous edits. Each session made 200 changes to a separate 50,331,648-parameter transformer. It could look up earlier actions. No scores or predictions went back to the programmer. The [audit](arc/README.md) verified 1,000 distinct states and showed that every change added one circuit. There were no revisions.

| Method | Fit on 570 | ARC-Easy | Fit minus Easy | Above uniform |
|---|---:|---:|---:|---:|
| Prior Kimi, one session | 41.73% | 34.51% | 7.22 pp | +9.50 pp |
| Prior AdamW, three seeds | 99.71% | 28.03% | 71.68 pp | +3.02 pp |
| New Kimi, five sessions | 37.06% | **33.21%** | 3.85 pp | +8.20 pp |
| New AdamW, five seeds, batch 16 | 99.65% | 28.17% | 71.48 pp | +3.16 pp |
| New AdamW, five seeds, batch 3 | 53.01% | 26.59% | 26.41 pp | +1.58 pp |

Uniform guessing averages 25.01% on these questions. Batch 16 reproduces the original AdamW setting with 3,200 labeled presentations. Batch 3 matches Kimi's 600 presentations in exactly the same order. The original study is excluded from the new estimates. Gaps are calculated before rounding. A small gap can also come from fitting very little. The evidence here is the higher held-out accuracy.

## 3. Replace each Kimi turn with one AdamW step

For every programmed model we continued from its exact weights, including the readout. The matched control spent its first 200 updates training from scratch on the same 200 triples. For the next 200 updates we started a new AdamW optimizer on **both** sides and used identical batches. All weights were trainable. The continuous controls used a single optimizer and learning-rate schedule over 400 updates. All results use final checkpoints.

The main 400-step comparison uses 1,200 labeled presentations per model. The larger-batch comparison uses the same first phase followed by batches of 16, for 3,800 total. Matching updates and presentations leaves teacher knowledge and compute costs unmatched.

| Steps and questions per step | Fit | Easy mean ± SD | Easy unique correct | Challenge | OpenBookQA |
|---|---:|---:|---:|---:|---:|
| 200 Kimi × 3 | 37.06% | **33.21 ± 1.22%** | 31.79% | 24.84% | 23.04% |
| 200 AdamW × 3 | 53.01% | 26.59 ± 1.01% | 26.03% | 24.66% | 23.80% |
| 200 AdamW × 16 | 99.65% | 28.17 ± 0.45% | 28.17% | 25.78% | 25.10% |
| Kimi → AdamW, 3 → 3 | 40.23% | **29.37 ± 0.97%** | 27.89% | 24.29% | 24.44% |
| AdamW reset, 3 → 3 | 71.96% | 27.43 ± 1.27% | 27.41% | 24.05% | 23.65% |
| AdamW continuous, 3 → 3 | 70.04% | 27.27 ± 0.49% | 27.26% | 23.58% | 23.57% |
| Kimi → AdamW, 3 → 16 | 96.03% | **32.18 ± 1.03%** | 32.10% | 25.16% | 25.82% |
| AdamW reset, 3 → 16 | 99.82% | 28.25 ± 0.90% | 28.25% | 24.43% | 24.38% |
| AdamW continuous, 3 → 16 | 97.86% | 27.67 ± 0.75% | 27.67% | 23.74% | 23.29% |

Each cell summarizes five trials. SD measures variation across runs in percentage points. LM50 ranks each candidate by its final yes minus no logit. The main metric rounds to four decimals and shares a point equally among tied top answers. Unique correct gives all ties zero credit. By this stricter rule, Kimi's standalone lead over ordinary batch-16 AdamW is **3.62 points**. The small-batch Kimi-first lead over reset AdamW drops to **0.49 points**. The large-batch lead remains **3.85 points**.

## How much can we trust the differences?

| ARC-Easy, left minus right | Mean pp | Wins | 95% across runs | 95% across questions |
|---|---:|---:|---:|---:|
| Kimi vs AdamW × 16 | +5.04 | 5/5 | +3.54 to +6.54 | +3.04 to +7.00 |
| Kimi vs AdamW × 3 | +6.62 | 5/5 | +5.16 to +8.07 | +4.82 to +8.35 |
| Kimi → AdamW × 3 vs reset | +1.94 | 4/5 | −0.33 to +4.21 | +0.50 to +3.31 |
| Kimi → AdamW × 3 vs continuous | +2.10 | 5/5 | +0.50 to +3.70 | +0.79 to +3.36 |
| Kimi → AdamW × 3 vs Kimi alone | −3.84 | 0/5 | −5.40 to −2.29 | −5.27 to −2.47 |
| Kimi → AdamW × 16 vs reset | +3.93 | 5/5 | +2.43 to +5.43 | +2.54 to +5.34 |
| Kimi → AdamW × 16 vs continuous | +4.52 | 5/5 | +2.99 to +6.04 | +3.04 to +5.96 |
| Kimi → AdamW × 16 vs Kimi alone | −1.03 | 1/5 | −2.96 to +0.90 | −2.75 to +0.68 |

The first interval uses paired Student t differences over five pairs with four degrees of freedom, keeping the questions fixed. It is approximate for such a small sample. The second uses 2,000 paired bootstrap resamples of the questions, keeping the students fixed. They describe separate sources of uncertainty. The secondary comparisons are descriptive and have no adjustment for multiplicity.

We reused the same reserved 2,225 ARC-Easy and 1,110 ARC-Challenge questions from the official training splits and 498 OpenBookQA test questions. The students fit on the official ARC-Easy validation split. All reserved items were hidden from this experiment's programmers and trainers. The earlier study had already reported results on them. The pretraining data of the teacher is unknown. New independent questions would test a different source of variation.

## What happened at the transition?

For the first three-question AdamW update after Kimi, gradient norms ranged from 184.79 to 2,267.25, compared with 0.06 to 0.42 for the matched AdamW-only checkpoints. All arms used gradient clipping at 1. The Kimi-first models' average loss over the final 20 training batches was 1.385 nats for batch 3 and 0.227 for batch 16. The batches have different sizes and the larger setting uses more examples.

We [reloaded two checkpoints on CPU](arc/cpu.json) for pair 77. On the first eight development questions, the ordinary full model and GPU scorer agreed on every winning option, with a maximum score difference under 0.000006. The programmed model started with 22,772 nonzero parameters. After 200 AdamW updates it had 2,557,628, compared with 43,998,130 for the paired AdamW-only checkpoint. All parameters were eligible for updates, but many initialized zeros stayed zero. These observations motivate testing how to preserve useful edits during training. They do not establish what caused the loss in accuracy.

## What this establishes

A pretrained teacher using a human-designed association compiler repeatedly improved accuracy on this particular multiple-choice task. The student has no general text pretraining. We did not test whether general language pretraining can be skipped or whether an LLM is a stronger optimizer across tasks.

The GPU worker trained all five groups before receiving any reserved inputs. We verified all 45 model hashes and 10,000 recorded optimizer updates. The results use full FP32 inference with TF32 disabled. The [program logs](arc/README.md) also contain the fast development evaluator's measurements, which can differ slightly near rounding boundaries.

We ran all five Kimi-only students through the original dense CPU evaluator on all 2,225 Easy questions. [The CPU and GPU checks](arc/inference-checks.json) gave 33.2127% and 33.2112% on average. Small numerical differences near rounding boundaries changed credit in 11 of 11,125 cases. The largest change for an individual model was 0.034 percentage points. We also compared the fast circuit evaluator against the GPU for every reserved split. Those diagnostics do not replace the GPU results.

[Per-question credit](arc/credits.csv) · [Loss, learning rate and gradient norm per step](arc/steps.csv) · [Scores, intervals and model hashes](arc/scores.json) · [ARC cost](arc/cost.json) · [Sudoku cost](sudoku/cost.json)

Estimated cost for both studies was $8.80 including teacher calls and time-based GPU rental, excluding transfer, storage and other fees. The Sudoku estimate includes the aborted job.
