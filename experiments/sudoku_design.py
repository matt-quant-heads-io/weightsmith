"""Let an agent program the recurrent state transition for Sudoku in two zeroed MLPs."""

import argparse
from pathlib import Path

import torch

from wsp.program import LANGUAGE, construct

from .circuit_agent import session, tool
from .looped import compile_block, run
from .sudoku import puzzles, readout_scores
from .sudoku_scaffold import HEADS, HIDDEN, SOURCE, WIDTH
from .tool_specs import integer

PROMPT = (
    """Write the final two MLPs of a recurrent neural network to solve standard 9x9 Sudoku by
depth-first search. All numbers must be constructed in the weights, with no optimizer and no solver
outside the forward pass. We will test on unseen official Sudoku-Extreme puzzles from sapientinc.
We count only exactly solved grids with no tied logits and no changed givens. You see training puzzles
only. Each of 81 tokens is one cell in row-major order. Width 128. All float32. Recurrent state starts
with given digit one-hots, position features and zeros elsewhere. Output logits are channels 0:9.
One loop applies the same five blocks to every cell in parallel. We have programmed the first three
blocks to extract features with attention and ReLU. YOU must implement the whole move, rollback and
stack update logic in the last two blocks. Their only operation is
X += ReLU(X @ W['L3.up'] + W['L3.b']) @ W['L3.down'] followed by the same for L4.
Layer 3 has 32 neurons and layer 4 has 192. Shapes up [128,m], b [m], down [m,128].
Only these 6 arrays are available. All start at zero. ReLU is elementwise. All changes are additive.
Keep exact Boolean state, use margins on approximate values. No scratch persists except 0:20.

Per-cell channels entering layer 3 (zero-based, slice ends excluded):
0:9 A, one-hot assignment (given or placed), zero when blank.
9 G, bit indicating a guessed assignment that may need rollback.
10 time, decision depth when assigned. 0 for givens and forced moves before any guesses.
11:20 B, banned prefix of digits for one pending retry. Channel 11=1 iff this is the retry cell.
20 constant 1, 21 cell index, 22:49 static position features. Leave 20:49 untouched.
49:128 nonnegative scratch features which must ALL be cleared to zero by end of L4,
e.g. one neuron per channel subtracting its positive part. They include:
58 current depth D=sum of G across cells, accurate within 0.001 and between 0 and 81.
59:68 legal digit bits, excluding banned digits and zero at filled cells.
96:105 F, forced digit flags from naked and hidden singles. If multiple forced for a cell,
committing all is fine because next loop detects the contradiction.
105:114 M, one-hot lowest legal digit or all zero.
114 TOP, bit for time approximately equal to D. True also at depth zero for givens.
119 absolute index distance to the selected minimum-candidate blank, 0 at the winner.
If all filled one assigned cell wins, so ALWAYS exclude assigned cells when branching.
120 OK, globally 1 if no contradiction. 121 NF, globally 1 if no forced moves.
122 NR, globally 1 if no retry. 123 NL, locally 1 if this cell has no forced move.
124 ROOT, 1 iff D=0. 125,126,127 are free zeros for flags written by L3, cleared in L4.

When OK=0, undo ALL assignments at the latest decision depth (never depth zero).
Only for the undone guessed cell set a new prefix ban for every digit <= its undone digit.
Do not carry older pending bans. On the next valid loop a retry takes priority over everything.
Guess the next lowest legal digit there and clear its bans. A retry with no choices already sets OK=0.
Otherwise propagate forced moves simultaneously if any, else make exactly one guess at the winner.
A guess has G=1 and timestamp D+1. A forced assignment has G=0 and timestamp D.
Use D directly with conditional large offsets, don't accumulate numerical error from the previous time.
The only stopping logic outside the network is exact equality of successive states or a loop limit.
Call wsp_peek and wsp_info, then wsp_program to install your numeric source and measure on training.
You may inspect a trace and a weight slice. Revise with a new complete source if needed.
Select a successful measured trial with wsp_finish alone. Maximum six trials and 12 turns.
"""
    + LANGUAGE
)


def base():
    return compile_block(SOURCE, width=WIDTH, heads=HEADS, hidden=HIDDEN)


def install(state, source):
    keys = [f"L{i}.{k}" for i in (3, 4) for k in ("up", "b", "down")]
    values = construct(source, {k: state[k] for k in keys})
    return {**state, **values}


class SearchLab:
    def __init__(self, data):
        self.state = base()
        self.q, self.a = puzzles(data / "train.csv", 16)
        self.trials = {}
        self.attempts = 0
        self.tools = {
            f["name"]: f
            for f in [
                tool(
                    "wsp_peek",
                    "Read an unmodified training puzzle and reference.",
                    dict(index=integer(0, 15)),
                    ["index"],
                ),
                tool("wsp_info", "Read dimensions and nonzero counts for the scaffold.", {}),
                tool(
                    "wsp_program",
                    "Install new weight code and run all 16 training puzzles.",
                    dict(source=dict(type="string", minLength=1, maxLength=14000), loops=integer(20, 1500)),
                    ["source", "loops"],
                ),
                tool(
                    "wsp_trace",
                    "Observe puzzle output and unique cell decisions after chosen loops.",
                    dict(index=integer(0, 15), trial=integer(1, 6), steps=integer(1, 2000)),
                    ["index", "trial", "steps"],
                ),
                tool(
                    "wsp_inspect",
                    "Inspect a 6 by 6 patch of a programmed weight matrix.",
                    dict(
                        trial=integer(1, 6),
                        name=dict(type="string", enum=["L3.up", "L3.down", "L4.up", "L4.down"]),
                        row=integer(0, 191),
                        col=integer(0, 191),
                    ),
                    ["trial", "name", "row", "col"],
                ),
            ]
        }

    def call(self, name, args):
        if name == "wsp_info":
            return dict(
                width=WIDTH,
                hidden=HIDDEN,
                heads=HEADS,
                weights={k: [list(x.shape), int((x != 0).sum())] for k, x in self.state.items()},
            )
        if name == "wsp_peek":
            i = args["index"]
            return dict(question=self.q[i].tolist(), answer=self.a[i].tolist())
        if name == "wsp_program":
            if self.attempts >= 6:
                raise ValueError("trial budget exhausted")
            self.attempts += 1
            weights = install(self.state, args["source"])
            logits, n = run(weights, self.q, args["loops"], timeout=75)
            row = dict(
                trial=self.attempts,
                steps=n,
                score=readout_scores(self.q, self.a, logits),
                per_grid_correct=((logits.argmax(-1) + 1) == self.a).sum(1).tolist(),
                per_grid_placed=(logits.amax(-1) > 0).sum(1).tolist(),
                nonzero=sum(int((v != 0).sum()) for v in weights.values()),
            )
            self.trials[self.attempts] = dict(**args, measurement=row)
            return row
        weights = install(self.state, self.trials[args["trial"]]["source"])
        if name == "wsp_inspect":
            r, c = args["row"], args["col"]
            return dict(values=weights[args["name"]][r : r + 6, c : c + 6].tolist())
        if name != "wsp_trace":
            raise ValueError("unknown tool")
        i = args["index"]
        logits, steps = run(weights, self.q[i : i + 1], args["steps"])
        v, ix = logits[0].topk(2, dim=-1)
        return dict(
            steps=steps, digits=torch.where(v[:, 0] > v[:, 1], ix[:, 0] + 1, 0).tolist(), peak=float(v.max())
        )

    def finish(self, trial, rationale):
        item = self.trials[trial]
        if not item["measurement"]["score"]["solved"] or item["measurement"]["score"]["changed_givens"]:
            raise ValueError("select a working trial that preserves the givens")
        return dict(trial=trial, **item, rationale=rationale)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/sudoku"))
    from .teachers import MODELS, Gateway, select

    p.add_argument("--teacher", choices=MODELS, help="use this model's highest supported reasoning effort")
    args = p.parse_args()
    torch.set_num_threads(2)
    opts = {}
    if args.teacher:
        profile = select(args.teacher)
        opts = dict(profile=profile, completion=Gateway(profile))
    session(SearchLab(args.data), PROMPT, args.out, turns=12, **opts)
