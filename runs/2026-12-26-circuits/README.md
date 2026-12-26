# Kimi wrote a copy circuit into a 50M language model

**Before any training, the model picked the right continuation under both swaps on 71.1% of 32-token-gap probes.** Removing seven matching heads took that score to zero. The program missed our 20% token-saving target on all three seeds. It needed **4.4% more training tokens** to reach the same English validation target, averaging 102.67M tokens compared with 98.30M for ordinary initialization.

[Run both demos on CPU](../../experiments/CIRCUITS.md) · [Read Kimi’s programs](programs.md) · [See the exact prompts](prompts.md) · [Read the frozen plan](plan.md) · [Sudoku results](#sudoku-from-zero-weights)

![Copying across a 32-token gap and validation loss relative to the ordinary model](lm50/learning.png)

## How many tokens did it save?

Each cell below averages three paired model seeds on the same ordered FineWeb-Edu stream. Lower loss is better. Token savings refer to the first crossing of a fixed validation target. All runs continued to 4,000 steps for final comparisons.

| Initialization | Mean crossing step | Tokens saved vs A | Final validation | Fresh test | Test perplexity |
|---|---:|---:|---:|---:|---:|
| A · Ordinary initialization | 3,000 | +0.0% | 3.50258 | 3.49641 | 33.00 |
| B · Fixed attention initializer | 3,033 | -1.1% | 3.50385 | 3.49692 | 33.01 |
| C · Kimi’s circuit | 3,133 | -4.4% | 3.52276 | 3.51581 | 33.64 |
| D · Shuffled edits | 3,033 | -1.1% | 3.49783 | 3.49158 | 32.84 |

Kimi’s model had higher test loss on all three seeds. Its mean loss was 0.01940 nats per token above A, or 1.96% higher perplexity. The shuffled control had the lowest mean test loss, a small edge of 0.00483 nats that held on two of three seeds. That is weak evidence for shuffling as a general strategy.

For each seed, the target is A’s mean validation loss at steps 2,800, 2,900 and 3,000. We check the trailing three measurements every 100 steps without interpolation. Success requires at least 20% fewer tokens and no worse final validation loss. Each step uses 32,768 targets, so 100 steps are 3,276,800 tokens. Each model processes 131,072,000 training targets. Perplexity above is the exponential of the mean test loss.

| Seed | Target in nats/token | A step | B step | C step | D step | Test C minus A |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.701108 | 3,000 | 3,100 | 3,200 | 3,100 | +0.02863 |
| 1 | 3.712491 | 3,000 | 3,000 | 3,100 | 3,000 | +0.00710 |
| 2 | 3.704248 | 3,000 | 3,000 | 3,100 | 3,000 | +0.02247 |

Kimi’s paired test difference ranged from +0.00710 to +0.02863 nats per token. We also resampled 1,787 test documents 2,000 times, keeping the same documents across arms and averaging across seeds before resampling. The intervals below describe document uncertainty conditional on these three runs. With three initializations on a single stream, variation across other seeds and corpora remains uncertain.

| Final test comparison | Mean difference in nats/token | 95% document bootstrap interval |
|---|---:|---:|
| C minus A | +0.01940 | [+0.01861, +0.02014] |
| C minus D | +0.02423 | [+0.02342, +0.02502] |
| B minus A | +0.00052 | [-0.00014, +0.00119] |
| D minus A | -0.00483 | [-0.00558, -0.00407] |

## What did Kimi put in the model?

Our [brief](prompts.md) suggested a previous-token pointer and a readout. Kimi chose the channels, scales and matrix constructions. It changed 2,372,608 entries in ten matrices, including setting existing entries to zero. It received no pretrained donor or gradient tensors.

1. Reserve a constant embedding channel. Use shifted rotary phases in the first block to look back one position. Move a 64-channel token code into channels 64–127.
2. In the second block, compare the current token against the stored predecessor at each earlier position. Read the successor into channels 128–191. Each block uses seven active heads and subtracts a uniform reference head.
3. Connect the result to the vocabulary through the embedding transpose. The first readout was much too strong. Kimi multiplied it by 0.01 and ultimately selected that trial.

We gave the model sequences like `A B X C D Y … A B`, then exchanged X and Y. A pair counts only if the correct continuation outranks the other one on both prompts. A fixed preference for X cannot pass. There are 128 pairs per condition with fresh random token IDs, shared across seeds. The initial ordinary model has a zero output head and ties every comparison.

| Initial probe for C | Both swaps correct | Target ranked first in vocabulary | Mean log odds |
|---|---:|---:|---:|
| 4-token gap | 78.4% | 52.2% | +4.080 |
| 32-token gap | 71.1% | 37.4% | +2.737 |
| 96-token gap | 55.7% | 21.1% | +1.435 |
| 32-token gap, both prefixes end in B | 20.3% | 21.6% | -0.183 |

The last row uses `A B X C B Y … A B` and balances which prefix appears first. Kimi’s construction matches one preceding token. The harder condition shows the limits of that shortcut. In a separate CPU [ablation](lm50/ablation.json), disabling the seven matching heads in block 1 reduced ordinary 32-gap success from 71.1% to 0%. Disabling the seven previous-position heads in block 0 reduced it to 2.3%.

## What survived training?

The following columns compare paired success at a 32-token gap with changes in full feedback loss. Negative differences mean less loss. Feedback is a development split. The validation target and final test above are separate.

| Update | A paired | C paired | D paired | C minus A, nats | D minus A, nats |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0% | 71.1% | 0.5% | +0.0418 | +0.0716 |
| 25 | 0.0% | 51.6% | 1.6% | -0.0446 | -0.4054 |
| 100 | 0.3% | 0.3% | 0.5% | -0.0113 | -0.0264 |
| 500 | 0.5% | 0.3% | 0.5% | +0.0467 | +0.0090 |
| 1,000 | 14.8% | 15.1% | 13.0% | +0.0400 | -0.0055 |
| 2,400 | 30.7% | 52.9% | 29.7% | +0.0173 | -0.0046 |
| 3,000 | 50.3% | 68.0% | 44.8% | +0.0200 | -0.0041 |
| 4,000 | 67.7% | 79.4% | 63.0% | +0.0205 | -0.0041 |

At update 25, the shuffled control improved English loss more than the programmed circuit while showing very little copying. By update 100, the circuit’s original behavior had almost vanished. Copying emerged again later in training. These measurements do not establish that the original heads caused that recovery.

We also checked real feedback text. For each target we asked whether its preceding two tokens occurred earlier in the same document and chunk, and whether that earlier occurrence had the same successor. The table gives the change in mean loss for C relative to A in each group.

| Update | Same successor, 17,302 tokens | Different successor, 27,198 | No earlier match, 217,644 |
|---:|---:|---:|---:|
| 0 | -0.6964 | +0.0786 | +0.0958 |
| 25 | -0.5773 | +0.0750 | -0.0172 |
| 100 | -0.0594 | -0.0033 | -0.0085 |
| 500 | +0.1231 | +0.0507 | +0.0401 |
| 4,000 | +0.0024 | +0.0222 | +0.0218 |

Before training, the model benefited on exact repeats, which covered only 6.6% of positions. It paid a small penalty on the much larger remainder. A natural next test would condition the copy pathway on a longer, less ambiguous match and evaluate it past the first 100 updates before committing to a full run.

## Sudoku from zero weights

Kimi also wrote a separate recurrent transformer with **121,255 parameter slots and 1,638 nonzero weights**. It learned no weights by gradient descent. Attention aggregates row, column and box membership. ReLU operations remove impossible candidates and commit naked and hidden singles. The program has no backtracking. [Read the code](programs.md#sudoku) or inspect [all attempts](sudoku/trials.json).

| Measurement | Result |
|---|---:|
| Development, 16 puzzles from train | 8/8 with extra clues, 2/8 unmodified |
| Official test, first 1,024 rows | **31 solved grids (3.03%)** |
| Changed givens | 0 |
| Blanks correct by argmax | 11,957 / 56,958 (21.0%) |
| Blanks with a unique highest score | 6,287 correct, 0 wrong |
| Tied blanks | 50,671, of which 5,670 matched by defaulting to digit 1 |

All 31 solutions were tie-free and passed an independent row, column and box check. This is a limited deduction procedure. It stalled on most hard puzzles. We fixed the selection before scoring. Batches of 32 reached exact fixed points in 3–21 loops under a cap of 100, taking 3.12 seconds in total on two CPU threads, excluding compilation and data loading. A replay after fixing JSON serialization returned byte-identical predictions. The test prefix is a subset and may be ordered by difficulty. [Raw scores](sudoku/test.json)

## Protocol, costs and limitations

- The student has 50,331,648 parameters, a 12,288-token byte-level BPE and 1,024-token chunks. Muon updates the blocks and AdamW updates the embedding and head. See [optimizer and data details](../../experiments/README.md) and the [stream manifest](lm50/manifest.json).
- A starts from the ordinary model. B uses independent semi-orthogonal Q and K and a rectangular identity V per head, adapted from [Conditioned Initialization for Attention, §3.3](https://arxiv.org/abs/2609.07086). C applies the frozen Kimi recipe. D permutes each of C’s weight changes within its matrix. This preserves delta norms and destroys the spatial arrangement. It does not isolate every change to the optimizer’s behavior.
- Kimi K3.1 Pro used development seed 42. It made nine LM program calls, six of which produced measured candidates. Two calls hit an issue with array reductions inside the numeric process and one had a shape error. The runner now primes the reduction methods before confinement. Only trial 2 had both the ablation and paired rollout required for selection. The [trial record](lm50/trials.json) includes rejected edits.
- In the 25-step pilot the selected program gained 0.08066 nats on 32 feedback contexts. A second version with half the output scale gained a similar amount initially and lost 0.01452 by step 100. These short forks used 8,192,000 additional training targets counting both branches. They are excluded from the primary crossing metric. Full trajectories used 1,572,864,000 training targets in total. Evaluation passes are separate.
- Model initializations 0, 1 and 2 were held out of design. Seed 0 also appeared in an earlier study. There was no coaching during the full runs. All twelve checkpoints were locked before the fresh test stream was released to the workers. Its 2,097,152 tokens came from documents excluded from all earlier splits. The test uses float32. Validation uses bfloat16 autocast. Exact document hashes do not rule out near-duplicates.
- OpenRouter reported $0.201 for LM design and $0.864 for Sudoku. Estimated Vast rental was $2.62 for 3.98 reserved GPU-hours including the pilot, startup, transfer waits and two unreachable leases. This estimate excludes bandwidth and any separate fees. See the [cost record](cost.json).

[Per-seed scores](lm50/scores.json) · [Training and validation curves](lm50/learning.csv) · [Checkpoint hashes and probe measurements](lm50/evidence.json) · [Replay instructions](../../experiments/CIRCUITS.md)
