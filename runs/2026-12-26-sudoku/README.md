# A Sudoku solver in 1,976 nonzero weights

**The network solved all 1,024 puzzles in a fresh sample of Sudoku-Extreme.** It also solved the entire 1,024-puzzle prefix used in our earlier study. Every solution matched the reference, preserved every given, had a unique highest logit in every cell and passed an independent check of all 27 rows, columns and boxes.

[Download the step-by-step replay](replay.html?raw=1) · [Read both weight programs](programs.md) · [See Kimi’s brief and tools](opening.json) · [Study plan](plan.md)

The student took zero optimizer steps. We designed the Sudoku representation, constraint checks, smallest-domain heuristic and decision signals. Kimi K3.1 Pro wrote the last two layers in the WeightSmith harness. They place digits, remember guesses, undo a failed branch and choose the next candidate. The logic lives in a domain-specific recurrent transformer. This result says nothing directly about how much language model pretraining can be skipped.

## Change one weight

| Frozen program | Fresh 1,024 | Earlier 1,024 |
|---|---:|---:|
| Original Kimi singles program | 42 (4.1%) | 31 (3.0%) |
| New network with branching disabled | 100 (9.8%) | 110 (10.7%) |
| New network with rollback disabled | 157 (15.3%) | 162 (15.8%) |
| Full network | **1,024 (100%)** | **1,024 (100%)** |

Setting `L3.down[2,127]` to zero stops new guesses. Setting `L3.down[0,125]` to zero prevents rollback. Each ablation removes exactly one nonzero weight. Both use the full loop budget. The original program uses its own architecture and 100-loop limit. Its failure on this benchmark motivated the new design.

The fresh sample accounted for 57,031 blanks. The full network reached a fixed point by the median check at 248 loops, the 95th percentile at 1,816 and the maximum at 4,984. The budget was 40,000. The earlier sample’s median was 232 and maximum was 4,240. Checking every eight loops rounds counts up by at most seven. No puzzle hit the cap. The benchmark has 422,786 test rows and we evaluated two disjoint subsets. This sample does not prove the solver will finish every puzzle within budget.

## What the transformer computes

Start with 81 cell tokens, ten input symbols, 128 residual coordinates, five blocks and a nine-class readout. All 185,856 parameter slots begin at zero. The [scaffold](../../experiments/sudoku_scaffold.py) and [Kimi’s selected program](decision.json) set the weights in a restricted numerical runtime. Neither program receives any puzzles. The forward pass has no Sudoku-specific operations.

1. Three attention heads collect neighboring assignments by row, column and box. Another head counts active guesses. ReLUs mark legal digits and conflicts.
2. Attention sums possible locations for each digit. ReLUs propose forced placements and the smallest available candidate for a guess.
3. A head selects a blank with the fewest options. A second broadcasts contradictions, forced moves and retries. Position breaks ties.
4. Kimi’s first block sets three control bits for rollback, retry and branching.
5. Its second block updates the assignments and depth labels. On conflict it clears placements made at the most recent decision depth and rules out the failed digit and all earlier choices at the guessed cell. It clears the temporary channels before the next loop.

The same blocks run again. The [runner](../../experiments/looped.py) removes a puzzle from the active batch only when its entire state repeats exactly. Once inference is complete, the separate evaluator checks the reference and unit constraints. Inference never calls a search routine outside the transformer. The network implements search internally, so additional inference compute is part of the result.

## Development and independent checks

The agent used the first 16 unmodified training puzzles. Its first code submission was rejected by the numeric sandbox. Three valid submissions each solved 15 of 16 within the 1,500-loop development limit. Kimi selected trial 4. We kept those weights and applied the larger evaluation budget. [Trial records](trials.json) include the attempted programs and measurements. The [original prompt](opening.json) specifies the cell state and intended algorithm, so this is a test of translating a supplied design into working weights.

We drew the fresh sample without replacement from rows 1,024 onward with NumPy seed 740912. The full model ran on one RTX 4090 and received only puzzle inputs and weights. Controls and validation ran locally. A separate CPU replay of 30 random puzzles plus the slowest puzzle in each sample produced **identical float32 logits** for all 32, using the original whole-batch stopping rule.

* [Per-puzzle outcomes](results.csv) use zero-based indices in the pinned test CSV.
* [Raw scores and weight hashes](scores.json) include fixed points, ties and blank accuracy.
* [CPU comparisons](cpu_replay.json) and [costs](cost.json) document independent checks and usage. OpenRouter reported $0.277 and the time-based GPU estimate was $0.006, excluding transfers and fees.

## Reproduce it

From the repository root on Linux, use Python 3.11+ and libseccomp2. The demo has an example from the training split, works offline and accepts another board via `--puzzle` with 81 digits and `.` or `0` for each blank.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.sudoku_demo --html replay.html
python -m unittest tests.test_sudoku_search
```

For the benchmark, [download the pinned test CSV](../../experiments/CIRCUITS.md#reproduce-sudoku). The evaluator verifies its digest. You can select CPU or CUDA and adjust batch size for device memory.

```sh
python -m experiments.sudoku_search --device cpu --out lab/sudoku-search
```

To try a new program, put `train.csv` from the same revision in `data/sudoku`, set `OPENROUTER_API_KEY` and run `python -m experiments.sudoku_design --out lab/sudoku-design`. Provider calls incur charges. New programs may use different control channels. Check the two ablations against the selected source before interpreting them.
