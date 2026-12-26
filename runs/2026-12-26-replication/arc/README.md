# Five independent Kimi programs

The five sessions used the [earlier no-feedback condition](../../2026-12-26-feedback/README.md) and the same [programming interface](../../../experiments/FEEDBACK.md). Each had access to the 570 development questions, their correct answers, recent edits, a live index of its circuits and weight values. The model could retrieve older work. It could not see validation scores, gradients, predictions or the reserved questions. The harness still logged the results of each action for an offline audit.

We used the original LM50 scaffold and tokenizer. Each accepted change had to yield a new model. The compiler translated declarative question and answer associations into real matrix entries. All five sessions added exactly one circuit per turn and never revised, removed or branched. The logs contain 13 successful memory lookups, four lexicon requests and no separate matrix inspection requests. Kimi also saw the most recent weight writes automatically.

| Session | Calls | Explicit recalls | On-screen gain | Other questions | Final fit |
|---|---:|---:|---:|---:|---:|
| [77](77/control/audit.json) | 227 | 0 | +15.39 | −6.49 | 33.90% |
| [78](78/control/audit.json) | 216 | 1 | +15.95 | −6.30 | 34.65% |
| [79](79/control/audit.json) | 214 | 4 | +15.79 | −5.19 | 35.60% |
| [80](80/control/audit.json) | 233 | 5 | +18.07 | +5.41 | 48.48% |
| [81](81/control/audit.json) | 221 | 3 | +14.00 | −6.23 | 32.76% |

The two gain columns sum the changes in development accuracy in percentage points over 200 turns. At each turn we separate credit changes on the three visible questions from changes on the other 567. Add both columns to the initial 24.997% to recover the final fit, up to rounding. The other questions include items seen on different turns. Only the separate evaluation splits measure held-out performance.

The five programs required 1,111 calls to Kimi K3.1 Pro, including repairs and reads. The 1,094 write calls comprised 1,077 patch proposals and 17 single-circuit repair calls. The harness accepted exactly 1,000 writes with 1,000 distinct resulting model hashes. Every session completed on its first launch. We replayed every edit locally, checking all weights and development measurements against the original records before evaluating on reserved questions.

## Inspect a session

The numbered folders contain the exact opening request, accepted edits with public notes, aggregate tool usage, explicit recall requests where present, final weights as a reproducible program, and the replay audit. The numbers identify the paired AdamW seeds. They do not seed the API. The directory name `control` follows the original comparison between two programmers with different feedback access.

[Results](../README.md) · [Protocol](../plan.md) · [Reproduction instructions](../../../experiments/REPLICATION.md) · [Example opening](77/control/header.json) · [Edit history](77/control/ledger.jsonl) · [Final program](77/control/lock.json)
