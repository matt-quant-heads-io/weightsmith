# Does seeing the consequences of its weight edits help Kimi?

[Download the interactive replay](replay.html?raw=1) · [Controller and reproduction steps](../../experiments/FEEDBACK.md) · [Programmer plan](plan.md) · [Training plan](training-plan.md)

**The feedback student led by 10.92 points on development. We found no advantage on the primary held-out evaluation.** After 200 weight changes the feedback student scored 52.65% on development and 34.09% on reserved ARC-Easy. Its counterpart without feedback scored 41.73% and 34.51%. Both sessions remembered their own work. This pair tests the value of seeing outcomes, leaving the independent effect of memory unmeasured.

## Same model, different ways to set its weights

Each student has 50,331,648 parameters, 12 causal transformer blocks, the same 12,288-piece tokenizer and the same scoring rule. Each answer option gets a separate forward pass with its question. Higher final “yes” minus “no” logits win. The students see no answer letters. We round the scores to four decimals, sharing one point equally among tied winners.

| Student | Labeled presentations | Development (570) | Easy (2,225) | Challenge (1,110) | OpenBookQA (498) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kimi with feedback | 600 | 52.65% | 34.09% | 23.82% | 22.54% |
| Kimi without feedback | 600 | 41.73% | 34.51% | 24.38% | 25.17% |
| AdamW from scratch | 3,200 | 99.71% | 28.03% | 24.71% | 23.83% |
| AdamW with matched presentations | 600 | 50.03% | 25.66% | 24.57% | 22.89% |
| English pretraining + AdamW | 3,200 | 47.81% | 26.94% | 26.20% | 26.10% |

The main ordinary-training comparison is full-model AdamW from scratch, averaged over three seeds. The two programmed students each had a single Kimi K3.1 Pro session and zero optimizer updates. The 570 development questions were available for fitting. The three evaluation columns use the fixed round-200 or step-200 model, with no selection using held-out results.

### What changed on new questions?

| Feedback minus | ARC-Easy | ARC-Challenge | OpenBookQA |
| --- | ---: | ---: | ---: |
| Kimi without feedback | −0.42 [−2.62, +1.72] | −0.56 [−3.37, +1.94] | −2.63 [−6.49, +0.95] |
| AdamW from scratch | +6.06 [+3.95, +8.16] | −0.89 [−3.61, +1.94] | −1.29 [−5.46, +2.96] |
| AdamW with matched presentations | +8.43 [+6.28, +10.37] | −0.75 [−3.37, +1.91] | −0.35 [−4.27, +3.46] |
| English pretraining + AdamW | +7.16 [+5.09, +9.14] | −2.38 [−4.92, +0.32] | −3.56 [−7.03, +0.03] |

All differences are percentage points for the feedback student minus the named comparator. Brackets show paired 95% bootstrap intervals over questions, with 2,000 resamples and seed 9231. Comparisons with AdamW use the mean credit of its three models on each question. These intervals condition on the actual models, so they exclude uncertainty from rerunning Kimi or training new seeds.

The [primary comparison](plan.md) called for a gain of at least two points over the other programmer on ARC-Easy, with an interval above zero. It missed both requirements. Measured against standard AdamW, the advantage on Easy depends on how ties are scored. The feedback student had 641 unique correct answers out of 2,225 (28.81%), compared with 728 (32.72%) for the other programmer and 28.03% for AdamW, which had no ties on this set. Counting only unique winners gives zero credit to all guesses among tied options.

| Ties and strict scores | ARC-Easy | ARC-Challenge | OpenBookQA |
| --- | ---: | ---: | ---: |
| Kimi with feedback · ties | 449 | 261 | 164 |
| Kimi without feedback · ties | 161 | 83 | 50 |
| Kimi with feedback · unique correct | 28.81% | 17.75% | 14.66% |
| Kimi without feedback · unique correct | 32.72% | 22.25% | 22.89% |

Rounding has little effect on the primary comparison. Without rounding, the two Easy accuracies are 34.34% and 34.60%. On Easy, the feedback student assigned less cross-entropy loss to the correct answers on average (1.367 vs 1.602 nats). The from-scratch AdamW models reached 99.71% on the fitting set and 5.549 nats of loss on reserved Easy.

### Is the model using the question?

| Additional checks | ARC-Easy | ARC-Challenge | OpenBookQA |
| --- | ---: | ---: | ---: |
| Uniform chance | 25.01% | 25.00% | 25.00% |
| Longest option in BPE tokens | 24.36% | 26.49% | 37.75% |
| Token overlap | 28.21% | 19.47% | 21.84% |
| Earlier eight-program student | 29.58% | 22.73% | 24.10% |
| Feedback with rotated questions | 27.83% | 24.14% | 21.23% |
| No feedback with rotated questions | 30.18% | 25.89% | 23.91% |

Rotation replaces each question with the next one while preserving all answer options and their correct index. On Easy the feedback model lost 6.27 points and the other model lost 4.34 points. On Challenge, both did slightly better after rotation. Both remained above chance with mismatched questions on Easy, suggesting that some of their performance comes from answer cues. The [eight-program study](../2026-12-26-arc/README.md) used different test items. Here the earlier model is rescored on the same reserved questions as all other students.

## What Kimi actually did with memory

The controller records a hypothesis, parent, edited slots, matrix digest and scorecard for each accepted change. A restart replays that ledger before continuing. Both programmers saw their own circuit names, the last four edits, the embedding rows and output weights just changed, and the same three labeled development questions. Only the feedback session received accuracy, loss, per-option predictions, active circuits, gains, regressions and the ten largest historical score changes. Neither received gradients or final evaluation data.

| After edit | With feedback | Without feedback |
|---:|---:|---:|
| 0 | 25.00% | 25.00% |
| 50 | 33.91% | 34.49% |
| 100 | 40.82% | 38.70% |
| 150 | 48.76% | 43.83% |
| 190 | 52.25% | 44.44% |
| 200 | 52.65% | 41.73% |

The feedback session made 16 requests to `wsp_recall` across 14 rounds and revised three existing circuits. The control made two recall requests and no revisions. The original logs record tool names and rounds, so they establish when a request occurred but do not identify the requested slots or prove how a decision was made. All three revision rounds included a recall request. In the replay, choose **Next revision** and follow the **Earlier version** link to compare them.

| Round | Earlier round | Change | Questions gaining / losing credit | Net development change |
|---:|---:|---|---:|---:|
| 162 | 65 | Narrowed electric motors to devices that produce motion | 1 / 2 | +0.044 pp |
| 172 | 10 | Narrowed photosynthesis outputs to sugars, oxygen and related products | 8 / 5 | −0.044 pp |
| 190 | 85 | Removed a broad renewable cue from the nonrenewable resource rule | 0 / 0 | 0.000 pp |

At round 162 the three questions on screen gained one point while the other 567 lost 0.75. Unequal amounts of credit per tie explain why the direction can differ from a simple count of gains and losses. Across all 200 edits the same decomposition is revealing.

| Change in development accuracy | With feedback | Without feedback |
|---|---:|---:|
| On the three questions visible during each edit | +24.99 pp | +17.69 pp |
| On the remaining 567 questions | +2.66 pp | −0.96 pp |
| Total | +27.65 pp | +16.73 pp |

For each transition we partitioned changes in per-question credit and divided both sums by 570. Together they recover the change from start to finish. This is a timing analysis, since the other 567 can include questions shown earlier. On the first pass, the feedback model averaged 30.18% immediately before a triple appeared and 53.54% after the corresponding edit. The other model averaged 30.34% and 47.64%. The pattern is consistent with fitting the currently visible examples.

## How far does this go?

WeightSmith supplied a [circuit compiler](../../experiments/science_circuits.py) with fixed question and answer separation, pooling, thresholded associations and a two-logit readout. Kimi chose BPE cues, association directions, layers, strengths and revisions. The resulting weights run in a standard transformer, with no teacher, program interpreter or lookup service at inference. The feedback programmer added 201 associations, placing 200 in block 4. The other added 200, placing 199 in block 5. Neither used conditional connections. Only 19,420 and 21,121 scalar weights respectively were nonzero, including the fixed components.

A pretrained teacher supplied the science knowledge. Kimi mainly associated words and prefixes in a task-specific design. Neither language generation nor general pretraining quality was tested. Public datasets may also be familiar to Kimi. These results support a narrow claim about transferring some science associations into weights.

## Controls, costs and audit

- Both sessions followed the same shuffled order of 570 ARC-Easy validation items, followed by the first 30 again. The matched AdamW arm used those same 600 labeled presentations (77,377 non-padding tokens). The larger batch arms used 3,200 presentations (413,660 tokens) with reshuffling. The pretrained arm started from plain Muon checkpoints after 131,072,000 English tokens apiece. All AdamW runs had 200 updates, no early stopping and a fixed learning rate schedule. The training controls were added during development, before held-out scoring.
- These budgets differ. The feedback programmer received measurements over all 570 items after each edit. Kimi also had pre-existing knowledge and a human-designed compiler. AdamW received gradients. The nine runs compare specific training recipes, with no hyperparameter sweep.
- [Split commitments](commitment.json) fix the evaluation membership. Easy and Challenge use previously reserved rows from the official training files. OpenBookQA uses the official test file. We excluded matching normalized question text across splits, previous evaluations and the earlier Easy examples. We froze both programs and recorded nine checkpoint hashes before sending the reserved questions for prediction. The GPU received the held-out inputs without answer keys.
- We replayed all 400 edits and verified each weight hash and scorecard. We compared the faster development evaluator with the dense scorer over 61,320 option scores, including rotations. The largest absolute logit difference was 0.000208. After rounding, the two paths assigned different credit on 7 of 15,332 predictions. The reported held-out scores use the dense scorer throughout. Development used the faster evaluator. We also reloaded the first checkpoint from each training arm and checked its hash and scores on 32 development options with the full CPU decoder. The largest absolute difference from the GPU was below 0.000012.
- OpenRouter reported $2.37 with feedback and $2.03 without. The RTX 4090 ran for about 8.2 minutes at $0.316/hour, including startup, transfers and waiting for the programmers. Estimated base rental was $0.043. All nine AdamW fits together took 120.9 seconds. These amounts exclude transfer charges, fees, local CPU use and the prior English training.

### Individual training seeds

| Recipe and seed | Development | ARC-Easy | ARC-Challenge | OpenBookQA |
| --- | ---: | ---: | ---: | ---: |
| scratch-74 | 99.82% | 27.69% | 24.86% | 24.10% |
| scratch-75 | 99.82% | 27.15% | 25.59% | 23.29% |
| scratch-76 | 99.47% | 29.26% | 23.69% | 24.10% |
| matched-74 | 54.12% | 25.55% | 25.41% | 23.90% |
| matched-75 | 58.95% | 26.34% | 23.51% | 19.48% |
| matched-76 | 37.02% | 25.10% | 24.79% | 25.30% |
| pretrained-0 | 47.98% | 25.62% | 24.55% | 28.31% |
| pretrained-1 | 41.23% | 27.17% | 25.50% | 24.30% |
| pretrained-2 | 54.21% | 28.02% | 28.56% | 25.70% |

[Feedback ledger](feedback/ledger.jsonl) · [Control ledger](control/ledger.jsonl) · [Feedback audit](feedback/audit.json) · [Control audit](control/audit.json) · [Program metrics](results.json) · [Training logs](training.json) · [Program credits](credits.csv) · [Training credits](training-credits.csv) · [Cost](cost.json)

Use the [offline instructions](../../experiments/FEEDBACK.md) to rebuild the weights or reconstruct what the programmer saw. The following commands need no API key.

```sh
python -m experiments.feedback_replay --arm feedback --round 162 --matrix L4.w2 --row 64 --col 504
python -m experiments.feedback_replay --arm feedback "What converts electricity into movement?" "a motor" "a candle" "a battery" "a light bulb"
python -m unittest tests.test_feedback_results
```
