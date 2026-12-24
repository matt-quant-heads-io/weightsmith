## Lab notebook: hand-programmed byte LM

**Result: 2.927 bits/byte on test (the last 5 MB), 2.915 on the first 128 KB of dev. I did not beat gzip (2.82); I'm 0.11 short.** xz (2.17) and PPMd (1.85) are much further off.

### What the model is
| Part | What it does |
|---|---|
| Embedding and output | A 32-d code for each byte, a bigram table, and 188 direct logit dimensions |
| L0 attention (7 heads) | Fetch the previous 7 bytes using sinusoidal positions |
| MLPs (7,936 neurons) | Each matches one exact context of 2–8 bytes and adds `logP(context) − logP(shorter context)` |
| L1 attention (8 heads), L2 (5 heads) | Induction: find an earlier match and vote for the byte that followed it |
| L3 MLP (188 neurons) | Turn those votes into logits |
| L2 attention (3 heads) | In-chunk byte, pair and triple statistics |
| L3 attention | Unused |

The source is in `programs/`.

### Progress (dev)
| Step | Bits/byte |
|---|---|
| All zero weights | 8.000 |
| Layout, shift heads, unigram prior | 5.245 |
| Bigram table and n-gram neurons | 3.826 |
| Induction, first try | 3.822 |
| **Fix: attention divides by √32** | 3.249 |
| Calibration and capital/punctuation priors | 3.166 |
| **Fix: positional aliasing** | 2.946 |
| Temperature, local statistics, copy tuning | **2.915** |

### What I learned
- **The two big wins were bug fixes, worth 0.79 together.** Attention was about 5.7× softer than designed. My position frequencies also repeated at a distance of 182 bytes, which silenced the long-context neurons for much of each chunk. A crafted long string showed it.
- **More copy heads need a rescaled readout.** Adding them cost 0.10 until I raised the threshold and lowered the gain, and then they were about neutral.
- **Folding in extra hand-written text did not help.** All my attempts made it worse (+0.06 to +0.28; the +0.28 one had a bug).
- **Tuning is exhausted.** The last several knob changes moved dev by 0.005 or less.

### Where the loss is (test)
- **Lowercase letters:** 63% of the loss, at 2.72 bits each.
- **Capitals:** 6.66 bits each, 10% of the loss.
- **Markup and punctuation:** about 16% of the loss.

### Judgement calls to check against the rules
- **Where the n-gram numbers come from:** the program counts n-grams in a word list, markup samples and prose that I typed from memory. I did not count or paste anything from enwik8, though I did read a sample to learn the format.
- **Tuning on dev:** I kept or reverted gains, thresholds and temperatures according to the dev score. This is coarse hand-tuning, but it is still choosing numbers against data.
- **Position frequencies:** I picked them from 4,000 random draws, scored only on how much the position code repeats. No text was involved.
- **URLs:** the linter rejects the literal URL scheme as "network". I left it out rather than disguise it, so the model has less knowledge of URLs.

### What I would try next
I haven't tested any of these, and I can't say they would close the gap.
1. **Rebuild the knowledge program** with a much larger hand-written lexicon and prose, choosing neurons with link and name contexts in mind.
2. **Case folding:** give upper- and lowercase letters related codes, so that word neurons also fire on capitalised words.
3. **Markup state:** use the idle L3 heads to track "inside `[[…]]`" or "inside a tag".
