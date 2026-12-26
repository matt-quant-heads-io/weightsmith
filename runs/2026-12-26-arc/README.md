# Can a model learn science QA from weight edits alone?

**Eight programs produced six distinct models.** Kimi K3.1 Pro used WeightSmith to inspect and rewrite an untrained 50M-parameter transformer. The student took zero optimizer steps. The best model reached **34.99%** on the validation questions Kimi repeatedly used for feedback. We froze it and ran two tests. Its accuracy rose **5.48 percentage points above chance** on ARC-Easy and fell **3.86 points below chance** on ARC-Challenge.

[Download the interactive replay](replay.html?raw=1) · [Read Kimi’s prompts and tool calls](prompts.md) · [Inspect all eight programs](programs.md) · [Study plan](plan.md)

## What transferred?

| Choice rule | ARC-Easy test, 2,376 | ARC-Challenge test, 1,172 |
|---|---:|---:|
| Initial student, uniform ties | 25.02% | 25.02% |
| Kimi’s first program | 25.02% | 25.02% |
| Longest option by token count | 22.87% | **28.86%** |
| Question and option token overlap | 26.63% | 19.58% |
| Final program with a different question | 26.47% | 22.92% |
| Final program with the real question | **30.49%** | 21.16% |

On Easy, the point estimate cleared our five-point target and beat both simple rules. The 95% paired interval for the gain over chance was **+3.71 to +7.24 points**, so a smaller gain remains plausible. The advantage over token overlap was +3.86 points [+1.92, +5.89]. Supplying the next row’s question, wrapping at the end, reduced accuracy by 4.03 points [+2.23, +5.83]. The program used information in the question.

On Challenge, the interval for the difference from chance was **−6.13 to −1.75 points**. The difference from using a rotated question was −1.76 points [−4.16, +0.60]. This experiment gives no evidence of reliable reasoning on the harder questions.

These results measure one program on [AllenAI ARC](https://huggingface.co/datasets/allenai/ai2_arc) with our own multiple-choice scoring rule. They do not establish how much pretraining can be saved. Kimi was already pretrained and could have encountered this public benchmark. A tokenizer trained on 7,705 FineWeb-Edu documents also supplies prior information. The first program had a wiring error, so comparing the first and final programs cannot isolate the benefit of repeated feedback. A fair follow-up would give a second programmer the same budget without validation feedback, then compare both on new questions.

## What changed between attempts?

The harness exposed 2,251 labeled training questions. Kimi inspected eight distinct examples in 22 calls. It could read matrix statistics, small weight windows, token IDs, intermediate activations and logits. Each successful program ran against all 570 validation questions. Kimi received aggregate accuracy, ties, margins, loss, a breakdown by option length and the change from the parent trial. Each trial in this run built on the last. The final tests were unavailable to the programmer.

| Trial | Weights changed since parent | Validation | Unique correct | Ties | Loss, nats |
|---|---:|---:|---:|---:|---:|
| Initial | — | 25.00% | 0 | 570 | 1.387 |
| 1 | 11,010,722 | 25.00% | 0 | 570 | 1.387 |
| 2 | 0 | 25.00% | 0 | 570 | 1.387 |
| 3 | 0 | 25.00% | 0 | 570 | 1.387 |
| 4 | 674 | 22.81% | 130 | 2 | 128.746 |
| 5 | 246,191 | 27.43% | 99 | 210 | 1.386 |
| 6 | 2,066 | 31.51% | 151 | 96 | 1.382 |
| 7 | 75 | 31.96% | 154 | 88 | 1.383 |
| **8** | **2,820** | **34.99%** | **183** | **53** | **1.376** |

* **Trials 1–3** yielded byte-identical weights. The attention output indices were reversed. In block 1, only 16 of 224 channels written by the value projection were read by the output projection. The original tool reported changes from initialization, which hid the duplicates.
* **Trial 4** fixed both output projections. The model could now distinguish options, but token hashes and a very large readout produced confident errors.
* **Trial 5** replaced hashes with a small science lexicon and reduced the output coefficient from 100 to 0.02. The number of ties rose, while the loss returned near uniform.
* **Trials 6–8** changed only the embedding matrix. Kimi grouped related tokens and added signed features intended to handle contrasts and negation. The final model assigns nonzero features in channels 0–111 to 550 of 12,288 token IDs. Two attention blocks pool features, a squared-ReLU network combines them in block 2, and one vocabulary coefficient scores the result. The last nine blocks act as the identity.

Our [post-run audit](audit.json) compares each trial with its parent, including the full student weight digest and predictions on three new illustrative questions. Reversing “Which object goes around Earth?” to “Which object does Earth go around?” changes the correct answer from the Moon to the Sun. The final program picks the Moon both times. The replay shows the small score difference. These illustrations did not affect model selection.

After this run, we added duplicate detection and a new `wsp_qa_flow` tool for tracing the path from value channels to residual writes on a training choice. Future sessions must produce five distinct models. The [original opening request](opening.json) records exactly which tools and instructions Kimi saw in this session.

## Protocol and checks

* **Student.** LM50 is a 12-block causal decoder with 50,331,648 parameter slots, seed 74, width 512 and a 12,288-piece vocabulary. Random initialization includes zero residual output projections and a zero vocabulary head. Kimi used eight numerical `wsp_program` calls. No student gradients, optimizer steps, pretrained tensors, external lookups or inference-time Kimi calls were used. We suggested pooling features across the separator and using semantic associations in the prompt.
* **Scoring.** Each option is evaluated independently. Its input is `[0] + BPE(" " + question) + [1] + BPE(" " + option) + [0]` with both strings stripped and lowercased. There are no choice letters or option indices. The score is the last-position logit for `" yes"` minus the logit for `" no"`. We rank options by score. Loss is cross-entropy over options. Overlap uses cosine similarity of binary BPE sets.
* **Ties.** All three-, four- and five-choice items count. A correct option tied for first with a total of *k* winners earns 1/*k*. On Easy, 656 answers were uniquely correct and 257 questions had a tie for first. On Challenge, those counts were 214 and 155. Breaking ties by the first option gives 30.35% and 20.73%.
* **Selection.** Kimi chose trial 8 on turn 20. The local scoring launcher checked at least five measured trials, three linked patches and at least 30% validation accuracy before copying the decision. We ran one design session. The [locked recipe](decision.json) passed those checks before scoring. The same selected weights were used for both tests.
* **Uncertainty.** Intervals use 2,000 paired bootstrap samples of questions, seed 9231. They describe question sampling for this one frozen program. They omit variation across agents and runs.
* **Repeated wording.** The official IDs are disjoint. As a sensitivity check, we scanned Easy train, validation, test and then Challenge test, lowercasing and collapsing whitespace. Discarding each repeated question after its first occurrence left 2,364 Easy and 1,167 Challenge items, scoring **30.38%** and **21.25%**. No test question matched the wording of the eight training examples shown to Kimi. The headline results keep every official item.
* **Replay.** On the first eight training questions (32 choices), skipping identity blocks matched the full block stack exactly. Against individual full-vocabulary forward passes the largest logit-difference discrepancy was 1.35 × 10⁻⁷ or less with identical credit. The recorded environment used CPU float32, PyTorch 2.8.0 and NumPy 2.3.5. Very close rankings may vary on other hardware.
* **Cost.** OpenRouter reported $0.9582 for 20 turns and 631,993 tokens, including repeated context. The student ran locally on CPU. See [usage](usage.json), [scores and intervals](scores.json) and [per-question credit](outcomes.csv). Each CSV row uses the zero-based index in its official file. The test split is Easy and challenge is Challenge. No question text or answer keys are included.

## Try the frozen model on CPU

From the repository root, use Python 3.11+ on Linux with libseccomp2. The demo includes the tokenizer and frozen programs. After installing dependencies, it works offline.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.qa_demo
python -m experiments.qa_demo --trial 4 --trace 1
python -m experiments.qa_demo "Which object does Earth go around?" "the sun" "the moon" "a muscle" "a leaf"
python -m experiments.qa_demo --save lab/arc-student.pt
python -m unittest tests.test_qa_loop
```

To reproduce the scores, fetch the pinned dataset and use a new output directory. The [scorer](../../experiments/score_arc.py) checks each file digest, saves local option scores and labels and regenerates the credit table. Omit `--fast` to evaluate all blocks.

```sh
mkdir -p data/arc
base=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
for split in train validation test
do
  curl -fL "$base/ARC-Easy/$split-00000-of-00001.parquet" -o "data/arc/$split.parquet"
done
curl -fL "$base/ARC-Challenge/test-00000-of-00001.parquet" -o data/arc/challenge.parquet
python -m experiments.score_arc --fast --out lab/arc-replay
```

To run a new [design loop](../../experiments/qa_loop.py), set `OPENROUTER_API_KEY` in your environment. The design step incurs charges and needs only the training and validation files. Keep local traces private because they include training examples. A new session can branch from any previous trial. Repeated work informed by the published test scores should use a fresh evaluation set for a new generalization claim.

```sh
python -m experiments.qa_loop --out lab/arc-design
python -m experiments.score_arc --decision lab/arc-design/decision.json --fast --out lab/arc-score
```
