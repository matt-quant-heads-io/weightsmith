# Conventional training controls

We added these controls at the user's request during development, before either programmer reached 200 rounds or any new test scores were available. The original no-feedback program remains the comparison for the marginal value of feedback.

Use the identical 50,331,648-parameter causal decoder, tokenizer, independent option encodings, correct option labels, two-logit ranking, membership and tie protocol. Train all layers with AdamW on cross-entropy across each question's options. All three protocols stop after 200 updates without checkpoint selection. Report all seeds and their arithmetic mean.

| Name | Starting model | Questions per update | LR | Seeds |
|---|---|---:|---:|---|
| scratch | Ordinary untrained LM50 | 16 | 0.0003 | 74, 75, 76 |
| matched | Ordinary untrained LM50 | 3 | 0.0003 | 74, 75, 76 |
| pretrained | Prior plain Muon LM50, 131,072,000 FineWeb-Edu tokens | 16 | 0.00005 | 0, 1, 2 |

The main conventional training comparison is scratch. The matched baseline receives the same 600 presentations in the exact order shown to Kimi. The two batch-16 arms start with the same development permutation and reshuffle deterministically on further passes. Initialize the two scoring rows from a zero-mean normal distribution with standard deviation 0.02 in all arms. A preflight check with zero rows and zero block projections gave a vanishing initial ranking gradient because the final marker is identical across options. Use AdamW betas 0.9 and 0.95, weight decay 0.01, global gradient clipping at 1, a 20-update warmup and cosine decay to 10%. No student trainer receives the sealed questions until all nine checkpoints and both programmed students are locked. Train in BF16 mixed precision with FP32 parameters on the GPU, and score in FP32.

These are task comparisons with different resources. The feedback programmer gets 200 aggregate evaluations of 570 items as well as the displayed examples. Both programmers bring knowledge from a large pretrained teacher and a task-specific human scaffold. The conventional baselines have access to gradients. Their extra data and compute are reported separately.
