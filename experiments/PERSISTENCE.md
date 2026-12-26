# Keeping a weight program in place during training

[Results and limits](../runs/2026-12-26-persistence/README.md) · [Frozen programs](../runs/2026-12-26-persistence/programs.md) · [Prompts and tools](../runs/2026-12-26-persistence/prompts.md)

A language model can learn to ignore a piece of computation even if the optimizer never changes the weights that implement it. This experiment checks the weights, the behavior, the need for the programmed head and the cost in English pretraining tokens separately.

## Run the initial model on CPU

Use Linux with `libseccomp2`, Python 3.11 or newer and PyTorch. Run from the repository root. The demo needs no corpus, API keys or training.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.persistence_demo --arm S
python -m experiments.persistence_demo --arm H
python -m experiments.persistence_demo --arm H --pairs 128 --seed 0
```

Consider the two strings below. Letters represent token IDs. The last two tokens are always A B.

```text
A B X   C B Y   [32 filler tokens]   A B    expect X over Y
A B Y   C B X   [32 filler tokens]   A B    expect Y over X
```

The **ambiguous** check gives both candidate successors the same preceding token B. The matching example comes second in half the pairs. The **ordinary** check uses C D in the distractor. A pair counts only when both swaps rank correctly. The demo also reports the mean target minus distractor logit and the fraction of individual prompts where the target beats the entire 12,288-token vocabulary. The second pass temporarily zeros the matching output rows in block 1. The reference head stays active.

The shared [scaffold](persistence_design.py) uses 48 signed coordinates for each token, one constant and two shifted copies of 24 coordinates. A matching head retrieves a successor and a second head subtracts the prefix average. Paired squared-ReLU units write to channels 145 through 192. Kimi wrote two changes to this scaffold.

* The matcher uses both the current and previous tokens in the query and the one-back and two-back codes in the key. Sixteen slowly rotating RoPE pairs carry the comparison.
* The gate suppresses each centered retrieval coordinate below 1/32 of the constant channel in magnitude. The two branches implement `sign(x) max(|x| − t, 0)² / (1 − t)²` when the constant input is one. RMS normalization also affects the scale in the running model. The threshold applies per coordinate and does not estimate a calibrated probability of a correct match.

The recipes write existing weights. Inference uses the same decoder as the baseline.

## Protect a region in another experiment

Create [WeightLocks](protection.py) after installing the program. For a live LM50 trainer and its training stream, use the wrapper for each update you want to constrain.

```python
from experiments.protection import WeightLocks

locks = WeightLocks(trainer, [
    {"matrix": "wq", "layers": [0, 1], "heads": [0]},
    {"matrix": "head", "rows": [128, 192]},
])
loss = locks.update(stream)
locks.verify()
print(locks.size)
```

The same [selectors](edits.py) handle full matrices, multiple layers, heads and rectangular slices. Omit layers to select all blocks. Bounds are zero-based and half-open in `x @ W` layout. Q, K and V use columns for heads. O uses rows. The lock rejects overlapping regions and invalid bounds. Use an empty list for ordinary training. Recreate the locks after loading a model.

The optional observer in `locks.update(stream, observe)` sees the accumulated gradients before masking. The wrapper then zeros selected gradients and restores the original values after the optimizer step. This last step matters because Muon mixes coordinates and optimizer momentum can move values even when their gradients are zero. Optimizer state can still evolve. The study keeps its masks fixed throughout training. Each validation and each head ablation checks exact equality against the saved values.

## Explore the published measurements

Download [the standalone comparison](../runs/2026-12-26-persistence/comparison.html?raw=1) or build it from the archived measurements. Open the resulting HTML file locally to compare any two runs, switch between seeds, move across updates or inspect losses by repetition type.

```sh
python -m experiments.explore_persistence runs/2026-12-26-persistence --output comparison.html
python -m unittest tests.test_protection tests.test_persistence_results
```

## Reproduce the training experiment

Follow [corpus preparation](README.md#prepare-the-corpus-once) and install a CUDA build of PyTorch that supports BF16. Make the second test stream if missing. The third stream excludes that stream and every split in the original manifest. Use a new output directory. The example runs serially on one GPU. Independent seed and arm pairs can train concurrently.

```sh
set -e
if [ ! -f data/lm50/heldout2/test.json ]; then
  python -m experiments.fresh_test
fi
python -m experiments.fresh_test --exclude data/lm50/heldout2 --dest data/lm50/heldout3
mkdir -p lab/preserve
cp runs/2026-12-26-persistence/decision.json lab/preserve/
for i in 0 1 2; do
  for a in A K P S L G H U; do
    python -m experiments.persistence train --seed "$i" --arm "$a" \
      --decision lab/preserve/decision.json --out "lab/preserve/$i/$a"
  done
done
```

Keep test data away from training workers until all 24 runs have finished and saved checkpoint hashes. The published study supplied the test stream at that point. Local commands enforce the checkpoint lock individually. Each checkpoint contains the model and identifying metadata for evaluation and omits the optimizer state.

```sh
set -e
for i in 0 1 2; do
  for a in A K P S L G H U; do
    python -m experiments.persistence test --out "lab/preserve/$i/$a"
  done
done
python -m experiments.score_persistence --out lab/preserve
python -m experiments.audit_persistence --out lab/preserve
python -m experiments.trace_persistence --out lab/preserve
python -m experiments.trace_matcher --out lab/preserve
python -m experiments.plot_persistence lab/preserve
python -m experiments.explore_persistence lab/preserve --output comparison.html
```

[Scoring](score_persistence.py) checks the test document IDs, masks, curve completeness and hashes of the programs, weights and loss vectors. [The audit](audit_persistence.py) independently rebuilds the selected weights on CPU for comparison with each final model. [The readout trace](trace_persistence.py) applies the final RMS normalization and vocabulary head at each depth, with the matching heads switched on and off. Only the last layer gives the actual output. The [matcher trace](trace_matcher.py) compares attention, retrieval and gate magnitudes before and after training. Both traces are exploratory diagnostics.

## Have Kimi try new designs

The frozen programs above reproduce the selected edits without a provider call. To run a new design session, set `OPENROUTER_API_KEY` in the environment and use a separate directory. Provider calls incur charges and can return different programs.

```sh
python -m experiments.persistence_design long --out lab/design
python -m experiments.persistence_design gate --out lab/design
python -m experiments.persistence_design bundle --out lab/design
```

Each session begins on seed 42 and can inspect the accessible data, probe ordinary and ambiguous prompts, stage up to five candidate patches, ablate heads and choose a measured candidate. The controller checks the matrix names and exact allowed windows. The two sessions work independently. The bundle retains the original Kimi program as a control. Choose the bundle before evaluating a new set of trajectories and reserve fresh test documents for a new claim.
