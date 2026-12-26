# Five teachers program the same Sudoku network

**GPT-6.3 Astra, Claude Opus 5.6 and Gemini 4 Carbon each solved 2,048 of 2,048 reserved Sudoku-Extreme puzzles.** Every correct answer had a unique winning digit in each cell, preserved the givens, matched the reference and passed all 27 unit checks. A fixed point was required within 40,000 passes.

| Teacher | Highest effort | Development grids | Exact grids | Correct | Fixed points | Nonzero weights | API cost |
|---|---|---:|---:|---:|---:|---:|---:|
| [GPT-6.3 Astra](astra/attempts.json) | max | 15/16 | 2,048 | 100% | 2,048 | 1,955 | $0.56 |
| [Claude Opus 5.6](opus/attempts.json) | max | 15/16 | 2,048 | 100% | 2,048 | 2,251 | $2.59 |
| [Gemini 4 Carbon](carbon/attempts.json) | high | 15/16 | 2,048 | 100% | 2,048 | 1,931 | $4.90 |
| [Kimi K3.1 Pro](kimi/attempts.json) | max | 7/16 | 770 | 37.60% | 1,049 | 1,992 | $0.44 |
| [Qwen4 Max](qwen/attempts.json) | xhigh | 8/16 | 721 | 35.21% | 957 | 1,888 | $0.50 |

Each teacher had one session, 12 API turns and up to six submissions. They received the same detailed instructions to implement depth-first search by setting the last two MLPs of the same five-block recurrent transformer. The three human-written blocks implement candidate tracking and the signals needed to make and reverse guesses. Kimi had previously produced a [perfect solver](../../2026-12-26-sudoku/README.md) under this scaffold. These draws measure individual programs. They cannot establish the probability that a particular teacher will reproduce one.

## What the programs do differently

The three perfect solvers have different weight hashes. All three reached the fixed point at the same eight-loop check on every grid as the original solver. The median was 216 iterations, the 95th percentile was 1,632 and the maximum was 6,976. Eight puzzles sampled with NumPy default_rng(122625) without replacement were also run on CPU for each solver. All 40 outcomes matched, including loop counts.

The new maximum-effort Kimi program solved the same 770 grids as each selected Kimi program in the [previous replication](../../2026-12-26-replication/sudoku/README.md). Qwen solved 610 of those plus 111 other grids. Six Kimi outputs and five Qwen outputs were non-finite and counted as misses.

We applied the [existing rollback check](../../../tests/test_teacher_results.py) to each pair of teacher-written blocks. In a contradictory branch, a cell that was never guessed had two forced digits. It should be cleared without banning any candidates. The three perfect programs cleared the cell correctly. Kimi also banned digits 1 and 2, and Qwen banned 1 through 3. This isolates one failure mechanism. It does not explain every miss.

Carbon used six turns that reached the 32,768-token completion ceiling before returning its first measured program. Every session finished with an explicit selection. No evaluation score was available to the teachers. The evaluation reused the previous 2,048 puzzles. We recorded all choices and hashes before scoring.

[Protocol](../sudoku-plan.md) · [Reproduce](../../../experiments/TEACHERS.md) · [Per-grid results](results.csv) · [Scores](scores.json) · [Frozen weights and inputs](locked.json) · [CPU checks](cpu.json) · [Costs](cost.json)
