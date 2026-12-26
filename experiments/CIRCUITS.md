# Program and test a circuit

[Results](../runs/2026-12-26-circuits/README.md) · [Kimi’s original prompts](../runs/2026-12-26-circuits/prompts.md) · [The selected programs](../runs/2026-12-26-circuits/programs.md)

WeightSmith lets an agent construct a computation in tensors, run it on a real network and remove individual parts to test what they do. Two experiments use the same numeric runner. The Sudoku agent starts from zeros and builds an entire recurrent network. The LM50 agent programs an initialization, then ordinary training takes over.

The Sudoku design draws on [Looped Weight-Space Programming](https://arxiv.org/abs/2612.41432). The LM probe builds on the [induction head](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) pattern. We used independently generated weights in both cases.

## Try the frozen programs on CPU

These commands run from the repository root on Linux with Python 3.11+ and `libseccomp.so.2` (Debian or Ubuntu package `libseccomp2`). The demos need no account, external data or training.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.circuit_demo sudoku
python -m experiments.circuit_demo lm50
```

Use `--puzzle` with 81 digits in row order and zeros for blanks. The demo shows unresolved cells as dots. It includes one simple illustration outside the benchmark. The LM demo shows how often the model ranks the desired successor higher under **both** swaps, first intact and then with two different sets of heads disabled. It samples 16 pairs for speed. Use `--pairs 128` to repeat the seed-0 measurement.

## What the agent can do

[The circuit lab](circuit_tools.py) extends the [LM50 diagnostics](README.md#what-kimi-sees) with these calls. All coordinates use zero-based `x @ W` layout, with half-open bounds. For attention head h, columns 64h through 64h+63 in Q, K and V correspond to the same rows in O.

| Tool | Input and effect |
|---|---|
| `wsp_write` | Overwrite a whole matrix or rectangular slice with a scalar, dense values or sparse triples. Row and column indices in sparse triples are relative to the slice. |
| `wsp_rank_update` | Add a product of two factors with inner dimension up to 64, optionally scaled. A contrast ID can supply a rank-one factor. |
| `wsp_circuit` | Stage up to 48 ordered writes or rank updates across matrices together. An invalid edit rejects the entire group. |
| `wsp_program` | Construct weights with a bounded numeric program. Name every input and output matrix. This is the scalable path for large structured edits. |
| `wsp_activations` | Compare the last position of two prompts after a block. Receive cosine similarity, norm, strongest channels, a window and an ID for the full difference. |
| `wsp_ablate` | Zero selected heads’ output rows on a copy. Compare the same feedback and copying measurements with the heads enabled and disabled. |
| `wsp_rollout` | Fork the same optimizer, random state and training stream. Run original and candidate for up to 100 updates on disposable copies. Report feedback loss and the combined number of training tokens. |
| `wsp_copy` | Draw random token sequences, swap the two candidate successors and measure paired success, top-1 accuracy and mean log odds. |

A successful edit becomes the active trial. Omit `parent` to start from the original model or supply a trial ID to extend its recipe. A rejected edit leaves the active trial unchanged. `wsp_revert` puts diagnostics back on the original. `wsp_finish` chooses any eligible measured trial by ID. LM50 design requires a structured edit, ablation and rollout on the selected trial. The session allows 24 turns, 12 attempts to stage an LM50 trial, two paired rollouts and up to six calls per turn. The original diagnostic calls retain their own 24-call limit.

For example, on the original model call `wsp_activations` with the following arguments.

```json
{"first":"The answer is yes","second":"The answer is no","layer":2}
```

If the returned ID is 1, a `wsp_rank_update` can add a small multiple of that entire 512-dimensional difference to vocabulary column 7.

```json
{"name":"head","cols":[7,8],"left":{"difference":1},"right":[[0.001]]}
```

The factor must come from the same parent as the edit. The recipe records the two sequences of IDs and the layer, so replay recomputes the vector using each new initialization. This convenience was added after the study. The [archived schemas](../runs/2026-12-26-circuits/lm50/opening.json) show exactly what Kimi had. For dense edits, the following `wsp_program` request connects the first 64 embedding channels to their output columns in one operation.

```json
{"names":["emb","head"],"source":"W['head'][:64, :] = 0.001 * W['emb'][:, :64].T"}
```

The examples show the interface. Measure any proposed edit before retaining it. Agent programs receive only the matrices they declare. [The child process](../wsp/_numeric.py) runs with restricted syntax, selected builtins, numeric APIs, resource limits and a Linux syscall allowlist. [The parent](../wsp/program.py) transfers fixed-shape float32 buffers, rejects nonfinite results and times out stalled programs. The implementation fails closed if confinement cannot be set up. Treat generated programs as untrusted, use an isolated worker and keep credentials outside the child. This is a research harness without an independent security audit.

## Reproduce Sudoku

Use the pinned [Sudoku-Extreme dataset](https://huggingface.co/datasets/sapientinc/sudoku-extreme/tree/58942f96baeb572ca3127e2a9e9c70f330783d6b). Only the test CSV is needed to replay the selection.

```sh
mkdir -p data/sudoku lab/sudoku
base=https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b
curl -fL "$base/test.csv" -o data/sudoku/test.csv
echo 'a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8  data/sudoku/test.csv' | sha256sum -c -
cp runs/2026-12-26-circuits/sudoku/decision.json lab/sudoku/
python -m experiments.sudoku test --out lab/sudoku --count 1024
```

[The forward pass](looped.py) takes a sequence of 81 symbols. A repeated block performs unmasked attention, residual additions and ReLU feed-forward computations. Only a whole-batch exact fixed point can stop the loop early. The benchmark emits a digit at every position, counts ties separately and saves the weights, predictions and per-batch loop counts.

## Reproduce the LM50 comparison

First [prepare the pinned corpus and tokenizer](README.md#prepare-the-corpus-once). Compare your packed manifest to the [archived manifest](../runs/2026-12-26-circuits/lm50/manifest.json). The second test set skips every document ID in the earlier four streams. The manifest and scores record checksums. Near-duplicate content may remain.

```sh
set -e
python -m experiments.fresh_test
mkdir -p lab/induction
cp runs/2026-12-26-circuits/lm50/decision.json lab/induction/
python -m experiments.induction ablate --device cpu --out lab/induction
for seed in 0 1 2
do
  for arm in A B C D
  do
    python -m experiments.induction train --arm "$arm" --seed "$seed" \
      --decision lab/induction/decision.json --out "lab/induction/$seed/$arm"
  done
done
for seed in 0 1 2
do
  for arm in A B C D
  do
    python -m experiments.induction test --out "lab/induction/$seed/$arm"
  done
done
python -m experiments.score_induction --out lab/induction
python -m experiments.plot_induction lab/induction
```

Training and scoring default to CUDA. Training uses bfloat16 autocast and the test runs in float32. The commands work sequentially on one GPU. Each training command can run independently on a separate GPU. Keep the test stream outside the workers until all twelve checkpoints are locked. The scorer checks the data, decisions, checkpoints and per-token losses before comparing matched runs. The chart can also be regenerated directly with `python -m experiments.plot_induction runs/2026-12-26-circuits/lm50`.

A, B, C and D here mean ordinary initialization, fixed conditioned attention, Kimi’s initialization and its shuffled control. The [older LM50 coaching study](README.md) has different arm labels and remains available unchanged. No gradient tensors enter this design session. The optimizer runs only inside measured forks and the subsequent training runs. Use the older coaching protocol to compare gradient access during training.

## Ask Kimi to design another program

These commands require `OPENROUTER_API_KEY` in the controller environment and incur provider charges. Use fresh directories and hold out new evaluation data for subsequent development.

```sh
base=https://huggingface.co/datasets/sapientinc/sudoku-extreme/resolve/58942f96baeb572ca3127e2a9e9c70f330783d6b
mkdir -p data/sudoku
curl -fL "$base/train.csv" -o data/sudoku/train.csv
echo '64b46674db0148e0d73a16346dadeb2b1c00824d3fca3f85b2ae7037f6b4b38e  data/sudoku/train.csv' | sha256sum -c -
python -m experiments.sudoku design --out lab/new-sudoku
python -m experiments.induction design --device cuda --out lab/new-induction
```

The controller saves tool definitions, calls, returned measurements and provider usage in `trace.json`. These local traces can contain corpus excerpts. Review them before sharing. The selected `decision.json` can be replayed offline. The exact path through the design session depends on agent output. The published study used CPU diagnostics and a separate RTX 4090 for matched rollouts. Small numerical differences across devices are expected.
