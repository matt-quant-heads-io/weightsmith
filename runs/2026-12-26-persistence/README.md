# Can a programmed circuit survive training?

**Freezing the circuit preserved copying early in training. It didn’t save English training tokens.** After 100 updates the protected two-token model (H) ranked the correct token above the distractor on both swaps in 93.2% of ambiguous pairs. Its top prediction across the vocabulary was correct on 11.8% of individual prompts. The same model trained without protection (U) solved 26.3%. Silencing H’s matching head dropped its score to 0.5%. By update 2,400 that intervention moved the score from 18.8% to 18.2%.

H took **12.2% more training tokens** than the ordinary model to reach the same English validation threshold. It finished with **3.5850 vs 3.5163 nats per token** on fresh test documents. No variant met the predeclared 20% savings goal in any seed.

![Ambiguous copy scores with and without the matching head, alongside relative English validation loss](retention.png)

[Download the interactive comparison](comparison.html?raw=1) · [Reproduce and explore](../../experiments/PERSISTENCE.md) · [Study plan](plan.md) · [Kimi’s prompts](prompts.md) · [Weight programs](programs.md) · [Trial measurements](trials.json)

## What changed

We used the same 12-block, 50,331,648-parameter decoder and 12,288-token BPE throughout. K and P replay [the earlier Kimi program](../2026-12-26-circuits/README.md). For the second design, we supplied a scaffold that shifts token codes by one and two positions, retrieves a successor, subtracts the prefix mean and routes the result to the vocabulary projection. S, L, G and H protect the same regions. U starts with H’s exact program and leaves everything trainable.

Two independent Kimi K3.1 Pro sessions on development seed 42 wrote the two-token matcher and the gate. The matcher compares the last **two tokens** with an earlier pair. The context window stays at 1,024. The gate uses paired squared ReLUs to suppress small coordinates of the centered retrieval. Kimi selected matcher trial 2 and gate trial 4 after seeing synthetic and feedback measurements. It tried four thresholds before selecting 1/32. Its explanation for that threshold is analytic, but the choice was informed by the observed trials. We combined the selected programs before training. Kimi had no access to validation or test losses.

We masked gradients and projected the selected values back after every update. The original mask fixes 7.3% of weights. The new mask fixes 10.1%. The remaining weights, including all ten later blocks, can learn. There are no extra forward-pass operations. The comparison includes the cost of reducing trainable capacity.

## English pretraining

Each of the 24 runs used the same ordered FineWeb-Edu stream for 4,000 updates of 32,768 targets each. That is 131,072,000 targets per run and 3,145,728,000 processed in total. The stream is reused across runs. We matched seeds 0, 1 and 2, which also appeared in the earlier study. Muon updated the blocks and AdamW updated the input and output tables. We left the programs alone after initialization apart from enforcing the masks.

| Arm | Model | Fixed weights | Target reached, M tokens | Extra vs A | Validation | Test | Test perplexity |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Ordinary initialization | 0 | 98.30 | — | 3.5021 | 3.5163 | 33.66 |
| K | Original Kimi program | 0 | 101.58 | +3.3% | 3.5212 | 3.5343 | 34.27 |
| P | Original, protected | 3,670,016 | 101.58 | +3.3% | 3.5203 | 3.5340 | 34.26 |
| S | One-token scaffold | 5,094,048 | 110.32 | +12.2% | 3.5796 | 3.5927 | 36.33 |
| L | Two-token matcher | 5,094,048 | 109.23 | +11.1% | 3.5733 | 3.5865 | 36.11 |
| G | One token with gate | 5,094,048 | 111.41 | +13.3% | 3.5841 | 3.5973 | 36.50 |
| H | Two tokens with gate, protected | 5,094,048 | 110.32 | +12.2% | 3.5719 | 3.5850 | 36.05 |
| U | Two tokens with gate, unlocked | 0 | 107.04 | +8.9% | 3.5486 | 3.5617 | 35.22 |

Mean across seeds. Losses are final nats per token and perplexity is the exponential of mean test loss. The target is A’s mean validation loss over updates 2,800 through 3,000 within each seed. We checked the trailing three measurements every 100 updates without interpolation. To pass, a model had to reach the target at least 20% sooner and finish with validation loss no higher than A.

| Seed | Target loss | A | K | P | S | L | G | H | U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.7007 | 3,000 | 3,100 | 3,100 | 3,400 | 3,300 | 3,400 | 3,300 | 3,300 |
| 1 | 3.7104 | 3,000 | 3,100 | 3,100 | 3,400 | 3,400 | 3,400 | 3,400 | 3,200 |
| 2 | 3.7051 | 3,000 | 3,100 | 3,100 | 3,300 | 3,300 | 3,400 | 3,400 | 3,300 |

These are **updates to target**. Each 100-update interval spans 3,276,800 targets. The smallest observed differences can therefore depend on the measurement grid.

## Did the programmed head still matter?

Each check uses 128 pairs of synthetic prompts at gap 32. In `A B X C B Y … A B`, the target X must beat Y. Exchange X and Y and the preference must follow the exchange. Half the examples reverse the order of the two triples. This tests the ability to resolve two occurrences of B. A pass requires both rankings. It does not require the target to beat every other vocabulary token. All arms and seeds use the same probe examples.

| Update | H | H head off | U | U head off | S | L | G | A |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100.0% | 0.0% | 100.0% | 0.0% | 23.4% | 100.0% | 21.4% | 0.0% |
| 25 | 99.7% | 0.0% | 99.0% | 0.0% | 10.4% | 100.0% | 4.4% | 0.0% |
| 100 | 93.2% | 0.5% | 26.3% | 0.3% | 4.9% | 92.2% | 2.9% | 0.3% |
| 500 | 17.7% | 0.3% | 2.9% | 1.6% | 1.3% | 26.0% | 2.9% | 0.3% |
| 1,000 | 23.4% | 2.6% | 10.2% | 1.0% | 2.1% | 25.5% | 1.8% | 5.2% |
| 2,400 | 18.8% | 18.2% | 12.8% | 2.9% | 11.2% | 22.4% | 8.6% | 10.7% |
| 3,000 | 32.8% | 32.6% | 20.1% | 6.5% | 21.9% | 34.6% | 20.8% | 15.4% |
| 4,000 | 43.5% | 43.8% | 27.6% | 7.8% | 28.1% | 45.3% | 27.1% | 24.5% |

At update 4,000, H’s target ranked first across the vocabulary on 10.9% of individual prompts. The nearly equal L and H scores at update 100 place most of the early improvement in the two-token matcher. The gate adds little here.

For the **original** Kimi program we used ordinary prompts with a distinct distractor suffix C D. We disabled the seven matching heads in block 1 together, leaving the reference head active. H and U instead have a single matching head in that block.

| Update | P | P heads off | K | K heads off | A |
|---:|---:|---:|---:|---:|---:|
| 0 | 66.9% | 0.0% | 66.9% | 0.0% | 0.0% |
| 100 | 3.9% | 0.5% | 0.3% | 0.5% | 0.0% |
| 500 | 1.0% | 0.5% | 0.8% | 1.8% | 0.5% |
| 1,000 | 53.6% | 53.9% | 19.5% | 19.3% | 16.7% |
| 2,400 | 84.9% | 84.9% | 59.1% | 45.1% | 35.7% |
| 4,000 | 90.9% | 91.4% | 83.9% | 55.5% | 75.3% |

P’s ordinary copying recovers even with the original matching heads switched off. These are temporary interventions at inference. They measure how much the model depends on that path at that point. They cannot establish whether the path influenced what other layers learned earlier.

## Where does the signal go?

An independent CPU replay found **0 changed values among 72,138,624 protected slots** across the 15 protected checkpoints. The training workers also checked exact equality at every validation point and around each head intervention.

### The matcher still finds the right token

For H, we inspected the final query on all 256 ambiguous prompts at initialization and after training. At the end the right successor still receives the largest attention weight on **100.0% of prompts**. But the magnitude of the gate output falls by a factor of about **143,246**. These [exploratory measurements](matcher.json) are averages over three seeds. RMS is root mean square across prompts and the indicated channels, measured at the final prompt position within each seed.

| Protected model H | Initial | Trained |
|---|---:|---:|
| Correct successor receives the most attention | 100.0% | 100.0% |
| Mean attention on the correct successor | 84.7% | 84.4% |
| Residual RMS after block 1 | 0.883 | 12.843 |
| Centered retrieval RMS | 0.9513 | 0.0654 |
| Residual RMS after block 2 | 0.993 | 16.531 |
| Gate output RMS | 1.13 | 7.9e-06 |
| Gate output RMS after normalization | 1.14 | 5.45e-07 |
| Logit margin from programmed channels at block 2 | 2.8 | 1.1e-06 |

The query and key vectors have their own per-head normalization. The retrieved values use the normalized residual, whose scale depends on the trainable channels. As those channels grow, a fixed token code accounts for a smaller share of the normalized input. The gate then squares the surviving signal after applying its threshold. This gives a concrete way for the readout to become negligible while the match stays accurate. A next test could rescale the readout based on measured activation magnitudes, with a separate control for how much capacity is frozen.

### What later blocks contribute

After training we projected the residual at several depths through the actual final RMS normalization and vocabulary head. The margin is the target logit minus the distractor logit. Its two contributions use the same normalization and sum to the full margin up to rounding. P uses ordinary pairs and output channels 128–191. H uses ambiguous pairs and channels 145–192. Block counts start at one here.

| Model | Blocks applied | Paired score | Designated channels | Other channels | Mean margin | Margin with matching off |
|---|---:|---:|---:|---:|---:|---:|
| P | 2 | 0.0% | +0.001 | +0.000 | +0.001 | +0.001 |
| P | 6 | 0.0% | +0.001 | +0.008 | +0.009 | +0.009 |
| P | 12 | 90.9% | +0.508 | +5.535 | +6.043 | +6.077 |
| H | 2 | 0.0% | +0.000 | +0.001 | +0.001 | +0.001 |
| H | 6 | 1.0% | +0.023 | +0.002 | +0.024 | -0.000 |
| H | 12 | 43.5% | +0.697 | +1.324 | +2.022 | +2.003 |

Only the final row of each model gives the actual output logits. The last column repeats the full calculation with the matching heads muted. This exploratory projection describes what is readable along the way. Later blocks can write to the same channels or change the relative scale of the residual. Muting the head gives a separate test of dependence on the original computation.

## What happened on real repeated phrases?

On 262,144 feedback targets, classify each two-token suffix by the most recent occurrence in the same context and document. There were 17,302 matching continuations, 27,198 conflicts and 217,644 other targets. Values are differences from A in nats per token. Negative values favor the program. This split was visible during design.

| Arm | Update | Same continuation | Conflict | New suffix | All |
|---|---:|---:|---:|---:|---:|
| P | 0 | -0.6964 | +0.0786 | +0.0958 | +0.0418 |
| L | 0 | -1.4067 | -0.0312 | -0.0364 | -0.1263 |
| H | 0 | -0.8185 | -0.0157 | -0.0122 | -0.0658 |
| U | 0 | -0.8185 | -0.0157 | -0.0122 | -0.0658 |
| P | 100 | -0.1481 | -0.0201 | -0.0219 | -0.0300 |
| L | 100 | -2.0131 | +0.0505 | +0.1420 | -0.0097 |
| H | 100 | -1.5669 | +0.0700 | +0.1435 | +0.0230 |
| U | 100 | -2.0888 | -0.1047 | +0.0169 | -0.1347 |
| P | 4,000 | +0.0018 | +0.0213 | +0.0174 | +0.0168 |
| L | 4,000 | +0.0462 | +0.0733 | +0.0723 | +0.0707 |
| H | 4,000 | +0.0464 | +0.0672 | +0.0690 | +0.0674 |
| U | 4,000 | +0.0700 | +0.0536 | +0.0428 | +0.0457 |

At update 100, H improved by 1.57 nats on exact repeats. These account for just 6.6% of the feedback tokens. The loss increase on new suffixes alone outweighed the gain. By the end H trailed A on all three groups.

## Fresh test and paired comparisons

We supplied the test stream only after all 24 checkpoints were locked. It contains 2,097,152 targets from 1,798 document IDs disjoint from the original splits and the second test. Distinct IDs do not rule out similar text across documents. Each checkpoint was evaluated once in float32. We averaged paired per-token differences over seeds and resampled documents 2,000 times with matching draws across configurations. These intervals describe document variation conditional on these seeds. They do not measure uncertainty over new initializations, training streams or tasks. Secondary comparisons are exploratory.

| Test comparison | Δ nats | 95% document interval | Range across seeds |
|---|---:|---:|---:|
| Combined protected vs baseline, H − A | +0.06866 | +0.06766 to +0.06979 | +0.06437 to +0.07238 |
| Protect combined, H − U | +0.02323 | +0.02211 to +0.02434 | +0.01250 to +0.02920 |
| Protect original, P − K | -0.00026 | -0.00096 to +0.00046 | -0.00419 to +0.00365 |
| Protected original vs baseline, P − A | +0.01772 | +0.01696 to +0.01846 | +0.01213 to +0.02344 |
| Two tokens without gate, L − S | -0.00614 | -0.00691 to -0.00531 | -0.01656 to +0.00006 |
| Two tokens with gate, H − G | -0.01229 | -0.01315 to -0.01147 | -0.02278 to -0.00679 |
| Gate with one token, G − S | +0.00461 | +0.00388 to +0.00535 | +0.00172 to +0.00838 |
| Gate with two tokens, H − L | -0.00154 | -0.00220 to -0.00087 | -0.00450 to +0.00353 |
| Average effect of two tokens | -0.00922 | -0.00987 to -0.00858 | -0.01967 to -0.00363 |
| Average effect of gate | +0.00153 | +0.00103 to +0.00201 | -0.00139 to +0.00596 |
| Interaction, (H − L) − (G − S) | -0.00615 | -0.00718 to -0.00514 | -0.00738 to -0.00485 |

Within the protected scaffold, matching two tokens lowered test loss by 0.0092 nats on average. Adding the gate had a smaller effect that varied across seeds. Protecting the combined program raised test loss by 0.0232 nats compared with training it freely. Neither version beat ordinary initialization.

## Reproduction and cost

Three eight-GPU RTX 5090 machines each ran one seed, one GPU per arm. An earlier machine failed during startup and was released. Including that attempt, startup, waiting and downloads, the time-based rental estimate is $5.70 for 7.37 reserved GPU-hours. OpenRouter reported $0.236 for the two new design sessions. The estimated total of $5.94 excludes bandwidth, fees and local CPU work. [Timing and rates](resources.json)

* [Training and validation curves](learning.csv) and [probe and feedback measurements](behavior.csv)
* [Full per-seed summaries](scores.json), [model and measurement records](evidence.json) and [training manifest](manifest.json)
* [Protected weight audit](audit.json), [layer projections](readout.json) and [frozen decision](decision.json)

The repository contains the programs, numeric evidence and checkpoint digests. The inference checkpoints, per-token test losses and raw corpus stay outside Git. The [reproduction guide](../../experiments/PERSISTENCE.md) includes the CPU demo and the command to build an interactive comparison from these files.
