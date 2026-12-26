# Maximum-reasoning Sudoku comparison

Use one independent session for each of the [five pinned models](models.json), including Kimi. The effort is the highest offered by OpenRouter for that specific model on the run date. Follow the original 12-turn, six-submission [programming task](../../experiments/sudoku_design.py), with the same three human-written recurrent blocks, 16 development puzzles, measurement tools and selection criteria. No extra hints or manual program repairs. Count failure to choose a working solver as a failed session. Restrict automatic retries to transport errors.

Freeze every selection before testing. Use the same 2,048 puzzles as the [replication](../2026-12-26-replication/sudoku/README.md) to compare directly. The data was scored previously and remains inaccessible to these sessions. Count a solution only when all cells are unambiguous, the reference and all units match, givens are preserved and the network reaches a fixed point in at most 40,000 iterations. Count nonfinite outputs as misses.

The first comparison measures these specific generated programs. One sample per model gives no estimate of how frequently a teacher will succeed.
