# Compare five weight programmers

All five teachers share the student, task, tools and data order. The controller checks the [pinned model profiles](../runs/2026-12-26-teachers/models.json) against OpenRouter's live catalog before starting a new session. It takes the highest entry in [supported_efforts](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens#discovering-reasoning-support). Actual compute varies with the model and the task. A 32,768-token completion ceiling applies to each call.

| CLI name | OpenRouter model | Effort |
|---|---|---|
| astra | openai/gpt-6.3-astra | max |
| opus | anthropic/claude-opus-5.6 | max |
| qwen | qwen/qwen4-max | xhigh |
| carbon | google/gemini-4-carbon | high |
| kimi | moonshotai/kimi-k3.1-pro | max |

Run the following commands from the repository root with the [experiment dependencies](requirements.txt) and the [pinned datasets](REPLICATION.md). Use Python 3.11 or later. Sudoku program compilation requires Linux and libseccomp2. A new session sends development examples and the model's own work to OpenRouter. Only the generation commands use the environment variable `OPENROUTER_API_KEY` and incur model charges. Keep the key outside the repository. Use separate working directories for new studies.

## Run the ARC programmers in parallel

```sh
for teacher in astra opus qwen carbon kimi; do
    python -m experiments.teacher_program "$teacher" --root lab/teachers/arc &
done
wait
```

A model call can inspect a weight window, look up token IDs or recall earlier work. A round advances only when the teacher changes a single circuit and produces weights distinct from all of its previous students. All five start with the same empty science scaffold. The persistent index and recent edits belong to a single session. No teacher sees its own score or the other sessions. Each uses the first 150 development labels, in 50 triples. The other 420 development questions are available for retrospective analysis. The [protocol](../runs/2026-12-26-teachers/arc-plan.md) specifies the primary and secondary endpoints.

Reissue the same command for an interrupted teacher to replay its accepted edits from disk and resume. The harness rejects mismatched settings and completed sessions. The previous Kimi replication command still uses the original effort, instructions and 200-round budget.

Add `--show-limits` to tell the programmer the token budget and field lengths in every system prompt, including repair calls. The session saves the exact text, first call and edit number in `control/limit_notice.json` and keeps the reminder on subsequent resumes. In the December comparison, only Carbon received the reminder, starting on call 40 during edit 8 after several truncated responses. The 32,768-token cap and reasoning settings stayed the same throughout. To keep prompts identical in a new comparison, use the same flag setting for all five teachers from the start.

## Recreate the ARC results from frozen programs

The default program directory holds the published ledgers. For new sessions, add `--programs lab/teachers/arc` to every `teacher_arc` command. Use a fresh directory for the numerical checkpoints. Plan for about 6 GB of checkpoint storage plus temporary files. Adjust device indices to match the available GPUs. The example below uses five, with one teacher per GPU. Running the same jobs sequentially with fewer devices also works.

```sh
set -e
data=lab/teachers/training
python -m experiments.teacher_arc prepare --data "$data"
for phase in train test; do
    if [ "$phase" = test ]; then
        python -m experiments.teacher_arc seal --data "$data"
    fi
    for pair in 77 78 79 80 81; do
        CUDA_VISIBLE_DEVICES=$((pair-77)) python -m experiments.teacher_train "$phase" \
            --pair "$pair" --data "$data" --out "$data" &
    done
    wait
done
python -m experiments.teacher_arc score --data "$data" --dest lab/teachers/report
```

Preparation replays all 250 accepted edits and checks each student digest and development measurement. The worker needs the compressed programs, training packet and source manifest. It receives unlabeled reserved inputs only after the 30 checkpoint hashes are frozen. The final scoring command joins labels locally. The seed numbers identify five AdamW initializations. They do not seed the external API. The analysis averages each control over all five seeds. For each comparison, it resamples the same questions for both sides using 2,000 paired bootstrap draws.

## Run the Sudoku programmers in parallel

```sh
for teacher in astra opus qwen carbon kimi; do
    python -m experiments.sudoku_design --teacher "$teacher" --out "lab/teachers/sudoku/$teacher" &
done
wait
python -m experiments.teacher_sudoku freeze --root lab/teachers/sudoku
```

The [Sudoku protocol](../runs/2026-12-26-teachers/sudoku-plan.md) uses separate 12-turn sessions. Each teacher can submit up to six programs and must explicitly choose a valid measured program. A session with no selection remains unscored. Freezing retains the measured public programs and costs. The private local traces include development examples and should stay outside the repository.

To evaluate frozen programs, copy the archived Sudoku folder into a clean working directory or use the newly frozen folder. The scoring code requires valid, unambiguous fixed points and compares the same 2,048 grids across models.

```sh
root=lab/teachers/sudoku
python -m experiments.teacher_sudoku prepare --root "$root"
python -m experiments.teacher_sudoku predict --root "$root" --device cuda
python -m experiments.teacher_sudoku score --root "$root"
```
