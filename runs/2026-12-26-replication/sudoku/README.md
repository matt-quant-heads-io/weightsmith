# Can Kimi write the Sudoku solver again?

**The frozen solver solved all 2,048 new puzzles. None of three new Kimi sessions recreated that result.** Two sessions chose a program. Those programs had different weights but solved the same 770 puzzles. Session 3 ran out of turns without a selection. We measured its last candidate separately under the [diagnostic rule](../sudoku-note.md).

| Program | Exact grids | Exact % | Correct blanks with a unique winner |
|---|---:|---:|---:|
| [Original solver](../../2026-12-26-sudoku/decision.json) | 2,048 | 100.00% | 100.00% |
| Original with one rollback weight zeroed | 369 | 18.02% | 39.69% |
| [New session 1](run1/attempts.json) | 770 | 37.60% | 50.60% |
| [New session 2](run2/attempts.json) | 770 | 37.60% | 50.60% |
| [Session 3, unselected candidate](run3/attempts.json) | 770 | 37.60% | 50.57% |
| AdamW from scratch, three seeds | 0 each | 0.00% | 11.48–11.67% |

## What repeated

The [original solver](../../2026-12-26-sudoku/README.md) has now solved 4,096 distinct test rows over two studies. On this new sample, it reached a fixed point after a median of 216 iterations, a 95th percentile of 1,632 and a maximum of 6,976, checked every eight iterations. A [CPU check](cpu.json) ran 24 puzzles independently, selected by NumPy default_rng(10023) without replacement. All 24 matched the reference with unique answers. The fixed-point counts agree after rounding up to the next check.

We used the same 16 development puzzles, prompt, three human-written blocks and two blocks for Kimi to program. Each session had 12 turns. The two new selections each solved 7 of 16 during development. The earlier solver had solved 15. New design sessions remain a source of uncertainty even when scoring a frozen solver is deterministic.

## Where the new programs failed

Both selections reached a valid numerical fixed point on 1,049 grids. Of those, 279 failed the solution check. The remaining 999 grids had no usable fixed point by 40,000 iterations. Six of those 999 produced non-finite outputs in each selected program. The unselected candidate produced ten. Our first GPU job stopped on a non-finite result. We reran the same frozen weights and puzzles with an option to count each invalid grid as a miss and keep the denominator fixed.

We reproduced one concrete error on training puzzle 1 (zero-based), loop 15. In a contradictory branch, one cell had two forced digits and was never guessed. During rollback the new programs incorrectly ruled out digits 1 and 2 for that cell. The original cleared both restrictions. A [regression test](../../../tests/test_replication.py) isolates that state. We have not attributed every failure to this bug.

## What the training control measures

Three AdamW models used the same 185,856 parameter slots, random initialization, the same 16 labeled puzzles and 200 full-batch updates. They fit 11, 7 and 14 training grids respectively. They had four recurrent passes per prediction, compared with up to 40,000 and a hand-written constraint checker for the programmed networks. This is a reference for low-data training with limited inference compute. It cannot isolate the effect of the optimizer.

[Protocol and sample selection](../plan.md) · [Reproduce the study](../../../experiments/REPLICATION.md) · [Hashes](locked.json) · [Per-puzzle scores](results.csv) · [Full metrics](scores.json) · [Estimated costs](cost.json)
