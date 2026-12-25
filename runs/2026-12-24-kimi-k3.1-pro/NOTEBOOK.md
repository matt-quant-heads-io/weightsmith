## Lab notebook

Final model: **v025**, with source programs in `programs/` and unsuccessful experiments in `programs/_reverted/`.

| Model | Bits/byte |
|---|---:|
| Random initialization | 8.0056 |
| Byte unigram prior | 5.0009 |
| Hand-written bigram table | 4.3559 |
| Best 128 KB dev checkpoint | 4.1089 |
| **Full 512 KB dev** | **4.2002** |
| **5 MB test** | **4.4873** |

The model did **not** reach gzip’s 2.82 target.

### What was built

- One-hot byte embeddings and an exact unigram output prior.
- A smoothed English/Wikipedia bigram table.
- Three RoPE attention heads extracting bytes at offsets 1–3.
- Six MLPs implementing hierarchical 2–5-gram corrections from a hand-written lexicon and synthetic text.
- Odds-preserving corrections for:
  - Wiki markup and punctuation
  - Digit runs
  - Common English and capital-initial bigrams
  - Word endings and spaces
- Boundary repairs preventing lowercase n-grams from suppressing capitals and digits.
- Bounded inside-link/template circuits for closing delimiters.
- BOS attention and first-byte prior fixes.
- Western European UTF-8 continuation priors.
- Very weak three-byte induction for local repetitions.

### What I learned

- Rare-byte tail probability is crucial: several sharper or more detailed tables regressed by over-suppressing capitals and punctuation.
- Attention-value normalization and BOS handling materially affect n-gram gate behavior.
- Odds-only changes were substantially safer than replacing entire conditional rows.
- The hand-written synthetic language prior gave useful but limited improvements; hashed induction and grammatical circuits provided only small gains.
- Test markup and uppercase losses, 7.322 and 8.929 respectively, show significant distribution shift and remain major weaknesses.
