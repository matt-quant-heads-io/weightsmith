# Programming science associations into LM50

WeightSmith runs the same student in two roles. A programmer with feedback sees a scorecard, individual option scores, credit, and the circuits that fired. A control programmer sees the same labeled questions, its own prior work, and the same weight inspection tools. We score both after every change to make the curves comparable. Only the feedback scorecard goes back to the teacher.

The [plan](../runs/2026-12-26-feedback/plan.md) freezes the comparison. These are independent OpenRouter conversations. Each call gets the current state, a persistent index of live circuits, four recent edits, and three labeled development questions. The teacher can retrieve older notes and revise a prior circuit, branch from a prior round, or remove a feature. A model fingerprint must be new across all earlier rounds in that arm. Failed calls or repeated weights cost time and API tokens but leave the prior student intact.

## What a patch means

For this particular study, the programmer writes a declarative circuit and a compiler sets the corresponding matrix entries. An example for testing the interface locally is

```json
{
  "edits": [
    {"name":"solar heating","q":"earth light heat","a":"sun solar","layer":4,"strength":1.2},
    {"name":"reflecting sunlight","q":"moon visible night","a":"reflect reflected","layer":6,"strength":0.9}
  ],
  "note":"Distinguish emitting light from reflecting it."
}
```

This is one round, two circuits and many scalar writes. A later `{"edits":[{"slot":1,"strength":0.7}],"note":"Reduce broad matches"}` updates only the specified field. The example is illustrative. The actual sessions start with no science associations.

The [compiler](science_circuits.py) constructs ordinary, dense float32 LM50 matrices. All 50,331,648 parameter slots are cleared first. The fixed circuitry has no science vocabulary. It's a strong human-designed restriction on which functions the model can express. The previous [general numerical program interface](CIRCUITS.md) remains available outside this study.

1. **Embeddings.** The first lowercased, space-prefixed BPE of each cue writes a 1 to column `s-1`. Each target writes to column `255+s`. Token IDs can also be specified directly. Rare words can share a prefix and fire spuriously. This is an OR-like match across terms, with no exact phrase matching.
2. **Separation.** Each choice has its own sequence `[0] question [1] choice [0]`. One head in block 0 attends to the separator and sets an approximate marker at and after it. The head uses the slowest rotary frequency. No choice index enters the model.
3. **Pooling.** In block 1, four heads favor the question region and four favor the option region. The residual plus two squared-ReLU units per active channel approximately computes `x − (ReLU(x)² − ReLU(x−1)²)/2`, which saturates around 0.5 for positive signals. RMS normalization makes the actual response depend on the full vector.
4. **Association.** Each slot uses an MLP unit in its selected block 2–11. With normalized features q and a, the basic rule approximately adds `5 × strength × ReLU(q+a−0.57)²` to residual coordinate 511. A positive `mod` requires a second question feature. A negative one inhibits a match. A `send` writes an intermediate quantity into one of four shared residual coordinates. A later `read` can use that signal. These optional components let multiple rules participate in the same computation.
5. **Readout.** The final RMS-normalized marker projects into the vocabulary. Score each answer by the difference of logits for `" yes"` and `" no"`. We round to four decimal places, then share credit across winners. This study tests multiple-choice ranking. The network cannot use a search tool, teacher or external knowledge at inference.

The faster development evaluator uses only nonzero attention channels, pooled embeddings, and final-position MLP writes. The [final scorer](score_feedback.py) calls standard dense PyTorch transformer blocks. After the last attention write it can discard other positions, since the remaining MLPs operate independently. It checks the fast path against that reference. The offline single-question demo also runs the complete unmodified transformer.

## Replay and inspect

Run from the repository root on Linux with Python 3.11+ after `python -m pip install -r experiments/requirements.txt`. The bundled tokenizer and programs are enough for offline replay. These examples read public files, use no API keys and require no GPU.

```sh
python -m experiments.feedback_replay --arm feedback --round 50
python -m experiments.feedback_replay --arm control --round 200 --matrix L5.w2 --row 0 --col 504
python -m experiments.feedback_replay "Which object gives Earth sunlight?" "the moon" "the sun" "a leaf"
python -m experiments.feedback_replay --verify-all --save lab/feedback.pt
```

The saved file contains the ordinary student state dictionary under `net`, its config, the round and a digest. No optimizer, development examples or teacher are needed for inference. `--verify-all` checks each intermediate student digest. Use the same dependency versions as the run for byte-level comparisons.

## Reproduce the data and scores

The only dataset file that the design controller opens is ARC-Easy validation. It also reads a tokenizer, a plan and a file of split commitments with no questions. The two test sets from our previous experiment are used only to exclude repeated wording from the new evaluation.

```sh
mkdir -p data/arc data/arc-independent
arc=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
obqa=https://huggingface.co/datasets/allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454
for split in validation train test
do
  curl -fL "$arc/ARC-Easy/$split-00000-of-00001.parquet" -o "data/arc/$split.parquet"
done
curl -fL "$arc/ARC-Challenge/test-00000-of-00001.parquet" -o data/arc/challenge.parquet
curl -fL "$arc/ARC-Challenge/train-00000-of-00001.parquet" -o data/arc-independent/hard.parquet
curl -fL "$obqa/main/test-00000-of-00001.parquet" -o data/arc-independent/open.parquet
python -m experiments.feedback_data
python -m experiments.score_feedback --out lab/pair-score
```

To reconstruct Kimi’s opening view at a particular round, including the real questions and feedback, run the commands below locally. The tools and messages come from the session header and replayed edits. The view omits subsequent calls in that round and any private reasoning. The control log contains measurements for research, but the controller filters them out of both the initial message and memory retrieval.

```sh
python -m experiments.feedback_audit --arm feedback --round 40
python -m experiments.feedback_audit --arm control --round 40
python -m experiments.feedback_audit --arm feedback --out lab/feedback-audit.json
```

## Run a new pair

Set `OPENROUTER_API_KEY` outside the repository. Both design commands incur provider charges. Rerunning an interrupted command with the same output directory verifies the saved student history, then continues at the first unfinished round. Keep the two folders separate. The scorer refuses to start without both complete locks.

```sh
python -m experiments.feedback_loop feedback --out lab/pair/feedback
python -m experiments.feedback_loop control --out lab/pair/control
python -m experiments.score_feedback --root lab/pair --out lab/new-scores
```

Once test results are known, changes inspired by those results need a fresh test for an independent generalization claim. These public questions may also be familiar to a pretrained programmer.
