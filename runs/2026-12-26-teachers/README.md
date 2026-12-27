# Five teachers, 50 weight edits

[Interactive results](replay.html?raw=1) · [Run it](../../experiments/TEACHERS.md) · [ARC plan](arc-plan.md) · [Sudoku plan](sudoku-plan.md) · [Model settings](models.json)

**The student programmed by Opus led on ARC-Easy. Its advantage over AdamW depended on how we scored ties.** With the planned shared-credit rule, it scored 38.00% against 26.19% for the mean of five AdamW runs. With ties counted as misses, it scored 25.53% against 26.08%.

After 200 further AdamW steps at batch size 16, the same student had just nine top ties. It scored **36.31% against 28.22%** for the control on unique answers. These results concern a multiple-choice ranking task with pretrained teachers and a task-specific compiler. They leave open whether programming can reduce the cost of general language pretraining.

## What does a teacher do?

Each round, the teacher gets three labeled science questions, can inspect weights or recall earlier edits, and changes one circuit in a 50,331,648-parameter transformer. A human-written [compiler](../../experiments/science_circuits.py) translates the circuit into tensor entries. The harness measures development accuracy after every change and keeps it hidden from the teacher. No student gradient, prediction or test question enters the programming prompt. Each teacher starts from an identical scaffold, gets its own history, and sees the same 150 examples in the same order.

[Watch the 22-second loop](weightsmith.gif). The curves show all 570 ARC-Easy development questions. At edit 50, Claude Opus 5.6 scored 41.23%, Gemini 4 Carbon scored 35.75%, GPT-6.3 Astra scored 35.70%, Qwen4 Max scored 33.25% and Kimi K3.1 Pro scored 32.68%. The 150 examples shown to the teachers are included. The board shows the [original Sudoku solver](../2026-12-26-sudoku/README.md) on a different network. The five [AI2 ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) examples show answer keys from the test split. Their IDs are listed below.

## The first 50 rounds

We froze all final programs before scoring the reserved questions. Each programmed student took zero optimizer steps. The control took 50 full-model AdamW steps on the same triples. Each AdamW row averages five random initializations, seeds 77–81. We used the [published schedule](../../experiments/teacher_train.py) and [full-model optimizer](../../experiments/repeat_train.py), with a peak learning rate of 0.0003 and gradient clipping at 1.0. The final column compares each programmed student to that mean on the primary endpoint.

| Initial method | 150 shown | Other 420 | ARC-Easy | Challenge | OpenBookQA | ARC-Easy vs AdamW, pp |
|---|---:|---:|---:|---:|---:|---:|
| Claude Opus 5.6 | 50.50% | **37.92%** | **38.00%** | **28.96%** | 25.79% | +11.81 [+9.84, +13.75] |
| Gemini 4 Carbon | 46.67% | 31.85% | 32.60% | 27.28% | **25.84%** | +6.41 [+4.68, +8.20] |
| GPT-6.3 Astra | 39.50% | 34.35% | 32.15% | 27.62% | 25.38% | +5.96 [+4.17, +7.72] |
| Kimi K3.1 Pro | 49.30% | 26.75% | 27.95% | 25.30% | 23.74% | +1.76 [+0.30, +3.17] |
| Qwen4 Max | 49.33% | 27.51% | 27.94% | 26.59% | 23.85% | +1.76 [+0.23, +3.22] |
| AdamW mean | **68.13%** | 24.60% | 26.19% | 24.75% | 24.58% | — |

The three reserved sets contain 2,225 ARC-Easy, 1,110 ARC-Challenge and 498 OpenBookQA questions. These are the filtered training splits from the [previous replication](../2026-12-26-replication/README.md), kept out of these sessions. The same questions have been scored before. “Other 420” refers to the rest of the development set. It is unseen only during the first 50 rounds.

Opus ranked first on reserved ARC-Easy and ARC-Challenge. With shared credit it led AdamW by 4.22 percentage points on Challenge (95% interval +1.62 to +6.97). The OpenBookQA difference was inconclusive at +1.21 points (−2.29 to +4.60). With ties counted as misses, Opus scored 15.86% on Challenge and 7.83% on OpenBookQA. AdamW averaged 24.58% and 24.54%, respectively.

The [original 30.49% Kimi result](../2026-12-26-arc/README.md) came from a different session with validation feedback, a different editing interface and the official 2,376-question ARC-Easy test split. This round’s Kimi result uses the same 50-edit protocol as its peers.

### What if a tie earns no credit?

Each option gets a separate forward pass. We rank by the final “yes” minus “no” logit and round to four decimals. If the correct option ties for first with `k` winners, it earns `1/k`. The table counts questions with any top tie. Unique accuracy only credits an outright correct winner. All columns below refer to the same 2,225 reserved ARC-Easy questions.

| After 50 rounds | Sole correct | Top ties | Shared | Unique only | Unrounded, shared |
|---|---:|---:|---:|---:|---:|
| Claude Opus 5.6 | 568 | 1,089 | 38.00% | 25.53% | 37.95% |
| Gemini 4 Carbon | 324 | 1,595 | 32.60% | 14.56% | 32.65% |
| GPT-6.3 Astra | 337 | 1,497 | 32.15% | 15.15% | 32.20% |
| Kimi K3.1 Pro | 154 | 1,863 | 27.95% | 6.92% | 27.81% |
| Qwen4 Max | 151 | 1,873 | 27.94% | 6.79% | 27.82% |
| AdamW mean | 580.2 | 8.6 | 26.19% | 26.08% | 26.20% |

## Does the head start survive training?

We started a fresh optimizer on both sides after round 50 and updated all parameters for another 200 steps. Each pair saw the same examples in the same order. The two continuation schedules use independent copies of the round-50 checkpoints. The development columns now include examples used in further training.

### Three questions per step

750 labeled presentations per path including the first 150.

| Initial method | 150 shown | Other 420 | ARC-Easy | Challenge | OpenBookQA | ARC-Easy vs AdamW, pp |
|---|---:|---:|---:|---:|---:|---:|
| Claude Opus 5.6 | 48.89% | 51.19% | **30.96%** | 25.35% | **29.48%** | +4.56 [+2.51, +6.73] |
| Gemini 4 Carbon | 45.89% | 34.05% | 29.54% | **25.88%** | 24.13% | +3.13 [+0.97, +5.33] |
| GPT-6.3 Astra | 41.50% | 47.02% | 26.01% | 23.53% | 22.36% | −0.39 [−2.28, +1.51] |
| Kimi K3.1 Pro | 35.50% | 52.02% | 26.84% | 25.22% | 28.15% | +0.44 [−1.49, +2.25] |
| Qwen4 Max | 48.83% | **54.46%** | 27.25% | 24.98% | 22.76% | +0.85 [−1.08, +2.74] |
| AdamW mean | **58.84%** | 54.14% | 26.40% | 24.40% | 24.97% | — |

### Sixteen questions per step

3,350 labeled presentations per path including the first 150.

| Initial method | 150 shown | Other 420 | ARC-Easy | Challenge | OpenBookQA | ARC-Easy vs AdamW, pp |
|---|---:|---:|---:|---:|---:|---:|
| Claude Opus 5.6 | 86.00% | 81.43% | **36.47%** | 27.28% | 26.57% | +8.25 [+6.10, +10.50] |
| Gemini 4 Carbon | 82.67% | 82.86% | 32.79% | **28.27%** | 24.77% | +4.56 [+2.44, +6.50] |
| GPT-6.3 Astra | 80.33% | 73.81% | 33.36% | 26.97% | **27.88%** | +5.13 [+2.93, +7.42] |
| Kimi K3.1 Pro | 86.00% | 82.38% | 29.53% | 26.52% | 25.94% | +1.30 [−0.51, +3.11] |
| Qwen4 Max | 90.00% | 90.00% | 29.74% | 24.35% | 22.93% | +1.51 [−0.23, +3.22] |
| AdamW mean | **99.87%** | **99.67%** | 28.22% | 26.07% | 24.26% | — |

Compared with the very same Opus student before training, shared-credit accuracy on ARC-Easy fell by 7.04 points at batch size 3 and 1.53 points at batch size 16. The paired intervals for those changes were [−9.24, −4.91] and [−3.59, +0.50]. Training also made ties much rarer. At batch size 16, the number of unique correct winners increased from 568 to 808 even as shared-credit accuracy fell.

| ARC-Easy scoring rule | Opus after 50 edits | AdamW after 50 steps | Opus then AdamW, batch 16 | AdamW then AdamW, batch 16 |
|---|---:|---:|---:|---:|
| Unique correct | 25.53% | 26.08% | 36.31% | 28.22% |
| Top ties, per model | 1,089 | 8.6 | 9 | 0 |

**How to read the comparisons.** Brackets are 95% paired bootstrap intervals, using 2,000 resamples of questions with the five control scores averaged per question. Differences are in percentage points. The across-seed standard deviations for the ARC-Easy controls were 0.68 points at 50 steps, 0.46 after the triples continuation and 0.48 after the 16-question continuation. Intervals do not measure uncertainty across teacher runs or adjust for multiple comparisons. There was one draw per teacher. The schedules match labels and updates. Compute, prior knowledge, the compiler and initialization differ.

## A separate Sudoku task

Astra, Opus and Carbon each wrote a different program that solved all 2,048 reserved puzzles. Kimi solved 770 and Qwen solved 721. Humans supplied three recurrent blocks. Teachers wrote the final two. The earlier Kimi solver solved 4,096 puzzles across three samples. Its perfect result did not repeat in this new Kimi session. See the [solver comparison and ablations](sudoku/README.md).

## Calls, costs and verification

| ARC ledger | Effort | API calls | Truncated | Circuits left | API minutes | Reported cost |
|---|---:|---:|---:|---:|---:|---:|
| [Claude Opus 5.6](arc/opus/control/ledger.jsonl) | max | 153 | 4 | 50 | 240.9 | $29.20 |
| [Gemini 4 Carbon](arc/carbon/control/ledger.jsonl) | high | 168 | 9 | 49 | 412.5 | $33.09 |
| [GPT-6.3 Astra](arc/astra/control/ledger.jsonl) | max | 150 | 0 | 49 | 29.8 | $5.25 |
| [Kimi K3.1 Pro](arc/kimi/control/ledger.jsonl) | max | 64 | 0 | 50 | 13.4 | $0.91 |
| [Qwen4 Max](arc/qwen/control/ledger.jsonl) | xhigh | 149 | 0 | 50 | 83.2 | $2.27 |

Every session had the same inspection and memory tools. Opus requested a separate weight window four times and Carbon twice. The other three made no such requests. All five saw their recent edits automatically. Explicit recall requests ranged from one for Kimi to 47 for Carbon. These counts describe behavior, without isolating the effect of memory or inspection.

We used the strongest reasoning setting offered for each model. Settings vary by provider. Every call had a 32,768-token limit. Carbon returned 9 truncated completions in its first 39 calls. From call 40 during edit 8 its system prompt included an [explicit reminder](arc/carbon/control/limit_notice.json) of the limits. None of its remaining 129 calls hit the cap. The cap and reasoning setting stayed fixed. Only Carbon received this change. Interruptions preserved earlier edits.

Logged ARC calls cost $70.73. A CUDA memory alignment error during development scoring for seed 80 ended the first four-GPU attempt before any reserved inputs were supplied. We discarded all partial results and repeated the identical numerical protocol on another host. The first rental cost an estimated $0.09. The successful 5 × RTX 4090 rental lasted about 7.8 minutes at $2.68/hour for the machine. The combined ARC estimate including both rentals is $71.17, excluding probes, pilot work, transfer fees and any unlogged calls. [Cost details](arc/cost.json)

The harness replayed all 250 edits, checked their weight hashes and development scores, and froze all 30 model hashes before giving the GPU worker the unlabeled reserved inputs. Labels were joined locally. Comparing the CPU circuit evaluator with the full GPU forward pass across 76,650 option scores changed shared credit on 7 of 19,165 question evaluations. The largest absolute difference in option scores was below 0.000816. The tables use the GPU scores. Two trained checkpoints reloaded on CPU agreed on the winning option for 16 of 16 checks.

- [Scores and paired intervals](arc/scores.json) · [Per-question credit](arc/credits.csv) · [Learning rates, losses and gradient norms](arc/steps.csv)
- [CPU circuit checks](arc/crosscheck.json) · [Checkpoint checks](arc/cpu.json) · [Training code](../../experiments/teacher_train.py) · [Scorer](../../experiments/teacher_arc.py)
- The animation uses AI2 ARC-Challenge examples `Mercury_7132020`, `Mercury_SC_401792`, `Mercury_415083`, `MEA_2011_8_19` and `Mercury_SC_400402` from [revision 210d026](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge). The reserved ARC-Challenge column uses a separate split.
