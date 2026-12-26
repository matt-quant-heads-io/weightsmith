# Sudoku before language modeling

The question is whether a weight program alone can solve hard 9 by 9 Sudokus, including cases where the original program stalled. Keep the existing float32 recurrent transformer and the original 16M slot, 40,000 loop maximum. No gradient updates, examples embedded in weights, or external decision procedure at inference. Every token corresponds to a cell. Every loop applies attention, residual additions and ReLU layers. Only exact fixed points may stop early.

WeightSmith supplies the position encoding, candidate calculations, unit checks, proposed singles, minimum remaining values selection and signals for state updates. Kimi programs the final two ReLU blocks that commit and roll back moves. All weight code runs on zero arrays in the restricted numeric runtime. Development uses unmodified training puzzles. Freeze the program before scoring.

The primary evaluation is 1,024 distinct rows drawn without replacement from rows 1,024 through 422,785 of the pinned Sudoku-Extreme test CSV, zero based. Use NumPy default_rng(740912). Also compare on rows 0 through 1,023 to reproduce the previous result. Report each group separately. Use the same puzzles for the original 100-loop singles program, the new program with branching disabled, the program with retries disabled and the full program. Count only exact answers without ties that preserve every clue and independently satisfy all 27 units. Report blank decisions, mistakes and fixed points. Count unfinished puzzles as misses.

The target is at least 95% exact on the fresh sample, with zero altered givens and a clear improvement over the controls. This is a domain-specific recurrent computation. Its results do not establish reduced pretraining in a causal language model.
