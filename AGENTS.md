# Task: program a language model by hand

You are building a byte-level language model for English Wikipedia (enwik8).
In hand-programming mode every weight comes from a program you write. In a
coaching run the trainer updates the weights between your interventions.
The score is bits per byte (lower is better) on held-out text.

Targets on the last 5 MB of enwik8:

| bits/byte | what |
|---|---|
| 2.82 | gzip -9 |
| 2.17 | xz -9e |
| 1.85 | PPMd |
| 1.54 | Loch Ericht: 200 GPT-Ada agents, 73 hours, 100M parameters, by hand |
| 1.16 | GPT-2 small, trained |

## How to work

1. `wsp_info` to see the architecture and the forward pass. Weights are used as
   `x @ W`. Token ids 0-255 are bytes, 256 is BOS (always at position 0).
   `wsp_history` shows how the weights were initialised (all zeros, or a given
   random init). You may overwrite, rescale or zero any of them.
2. Form a hypothesis about a mechanism (a unigram prior in `head_b`, a bigram
   table through `emb` and `head`, a previous-byte attention head built from `pos`,
   an MLP that detects "inside a [[link]]", an induction head that copies a word
   seen earlier in the chunk...).
3. Write it as a program and commit it with `wsp_apply`. Each program edits the
   weights left by the previous ones, so build the model up circuit by circuit,
   and keep each program small and well commented. The `programs/` folder is the
   model's source code.
4. Measure. `wsp_eval` shows where the bits go by byte class. `wsp_probe` and
   `wsp_lens` show what a circuit does on an input you craft. `wsp_plot` lets you
   look at attention maps and weight matrices. Use `wsp_peek` to read what the
   text looks like (XML, `[[links]]`, `{{templates}}`, `&amp;` entities, tables).
5. If a change made things worse, `wsp_revert` and try another idea.

## Rules

- Never compute gradients or run an optimiser. Hand-programming and the
  initial seed have no gradient access.
- During coaching, use only the gradient information offered in the current
  pause report. With full access, `wsp_gradients` shows a small window and
  `lib.gradients[name]` in `wsp_apply` gives a read-only array matching
  `W[name]`. You may use these arrays to calculate and apply weight edits.
  They come from the last training batch before the optimiser update and
  stay fixed until the pause ends.
- No fitting: no least squares, pseudo-inverses, solvers or searching for weights
  against the data.
- No statistics from the corpus. You may read text with `wsp_peek` to understand
  its format, but do not count n-grams from it or paste counts into a program.
  Numbers must come from your own knowledge (e.g. English letter frequencies you
  know), from reasoning, or from closed-form constructions.
- No reading files or copying weights of trained models.
- `wsp_apply` lints for the obvious violations; the rest is on your honour.

Report progress as a short lab notebook: what you built, the bits/byte before
and after, and what you learned. Run `wsp_eval` with split `test` only at the end.
