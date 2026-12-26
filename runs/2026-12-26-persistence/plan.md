# Protection, context and gating in LM50

Plan fixed before opening the evaluation trajectories. Design uses seed 42, synthetic probes and authorized training and feedback views. A single source program from the earlier study is reused exactly. Two Kimi sessions separately construct a matcher and a gate on a shared scaffold. Freeze each session’s selected trial before training. All variants keep the original forward pass and 50,331,648 parameters. Each seed starts from a fresh random model with the same 12,288-token vocabulary and deterministic stream as the earlier LM50 study. The three seeds also appeared in that study.

| Arm | Start | Protected regions |
|---|---|---|
| A | Ordinary initialization | None |
| K | Original Kimi program | None |
| P | Original Kimi program | Original weights and codes |
| S | Redesigned single-token matcher and approximately linear readout | Shared |
| L | S with Kimi’s two-token matcher | Shared |
| G | S with Kimi’s gated readout | Shared |
| H | Both Kimi changes | Shared |
| U | Identical initialization to H | None |

Use matched seeds 0, 1, 2 and 4,000 updates of 32,768 targets per arm. The shared mask fixes the same embeddings, attention pathways, scratch channels in blocks 0 and 1, readout neurons and output rows in S, L, G and H. P fixes a different region. Count fixed slots, mask gradients and restore the designated values after each update. No additional intervention. The other parameters can learn, including the later blocks.

Primary endpoint for H versus A is the first trailing three-point validation mean at or below A’s average at updates 2,800, 2,900 and 3,000. Check every 100 steps with no interpolation. The goal is at least 20% fewer training targets with final validation loss no higher. Report each seed and mean. Show every arm. No selection on the new test. Use fresh documents in the test bucket excluding all original splits and the second test set. Score all 24 checkpoints once in float32 after all are locked. Report test nats, paired differences and intervals by resampling documents with the same indices across arms and seeds.

Secondary retention checks compare P to K on ordinary probes and H to U on ambiguous probes, primarily at update 100 when the previous circuit had nearly vanished. Each check uses 128 new paired examples at gap 32, shared across seeds. Measure the fraction that rank the target above the distractor under both swaps, mean log odds and top-1 accuracy. Also measure the change when the matching output rows are temporarily disabled. Probe at 0, 25, 100, 500, 1,000, 2,400, 3,000 and 4,000 updates. Inspect full feedback loss by exact repeat, conflicting continuation and new suffix.

Separate the effects of changing the matching rule (L versus S and H versus G), adding the gate (G versus S and H versus L) and protecting the combined program (H versus U). These comparisons measure complete interventions. The protected arms have less trainable capacity. This study cannot separate that cost from the mechanism of preservation.
