"""Design two separable edits to the same attention and readout scaffold on development seed 42."""

import argparse
import json
from pathlib import Path

import torch

from wsp.model import wsp_views
from wsp.program import LANGUAGE

from .agent import SYSTEM
from .circuit_agent import session
from .circuit_tools import CircuitLab
from .circuits import induction, install
from .induction import setup
from .run_lm50 import load_tokens, write
from .tools_lm50 import load_tokenizer

SOURCE = """# Signed token codes, a constant, two time shifts, a retrieval bus and an output bus.
W['emb'][:, :48] = np.where(W['emb'][:, :48] >= 0, 1., -1.)
W['emb'][:,48] = 1.
W['emb'][:,49:193] = 0.
for l in ['L0.', 'L1.']:
    for m in ['wq','wk','wv']:
        W[l+m][:,:128] = 0.
    W[l+'wo'][:128,:] = 0.
for h in range(2):
    # Six high-frequency rotary pairs concentrate attention near lag one or two.
    for j in range(6):
        angle = (h+1)*10000.0**(-2*j/64)
        W['L0.wq'][48,64*h+2*j] = np.cos(angle)
        W['L0.wq'][48,64*h+2*j+1] = -np.sin(angle)
        W['L0.wk'][48,64*h+2*j] = 1.
    W['L0.wv'][:24,64*h:64*h+24] = np.eye(24)
    W['L0.wo'][64*h:64*h+24,49+24*h:73+24*h] = np.eye(24)
    W['L1.wv'][:48,64*h:64*h+48] = np.eye(48)
    W['L1.wo'][64*h:64*h+48,97:145] = (1.-2.*h)*np.eye(48)
# Match one previous token and center retrieved values by subtracting the uniform head.
W['L1.wq'][:24,40:64] = np.eye(24)
W['L1.wk'][49:73,40:64] = np.eye(24)
# A signed pair of squared ReLUs is linear in the signal when both branches are active.
W['L1.w1'][:,:96] = 0.
W['L1.w1'][97:145,:48] = np.eye(48)
W['L1.w1'][97:145,48:96] = -np.eye(48)
W['L1.w1'][48,:96] = 3.
W['L1.w2'][:96,:] = 0.
W['L1.w2'][:48,145:193] = np.eye(48)/12.
W['L1.w2'][48:96,145:193] = -np.eye(48)/12.
W['head'][145:193,:] = 0.06*W['emb'][:,:48].T"""
BASE = dict(
    kind="program",
    names=["emb", "head", "L1.w1", "L1.w2"] + [f"L{i}.w{m}" for i in (0, 1) for m in "qkvo"],
    source=SOURCE,
)
WINDOWS = {"long": {"L1.wq": (1, 64), "L1.wk": (1, 64)}, "gate": {"L1.w1": (1, 96), "L1.w2": (0, 96)}}

COMMON = (
    SYSTEM.split("How to change weights")[0]
    + """
This is a new controlled study. You program ONE mechanism in a redesigned copy circuit.
The ordinary zero-output initialization described above has already received the scaffold below.
All selected weights will be replayed on three training seeds. In the protected arm we will keep
the code channels, pointer heads, matching heads and gate neurons fixed while other weights train.
No optimizer during design. No data fitting, counting corpus statistics, pretrained weights or external code.
The new private test has 2,097,152 tokens from documents excluded from all earlier splits.
Use synthetic prompts A B X C D Y [random gap] A B. Prefer X to Y, and switch preference
when X and Y switch places. Challenge prompts use C B Y instead of C D Y and balance order.
A one-token lookup cannot consistently resolve the challenge. Evaluate on 32 fresh pairs per gap.
Head 0 of layer 0 reads the previous token, head 1 reads two back. At layer 1, head 0 retrieves
successors, head 1 subtracts the uniform average. A token has 48 bipolar code coordinates, 48 is constant 1,
49:73 is the previous code and 73:97 is two back, 97:145 is the centered retrieval.
The first 96 squared-ReLU neurons of layer 1 route this signal into 145:193 for the vocabulary head.
Attention uses RMS-normalized inputs and per-head Q and K. RoPE rotates adjacent pairs j by
position * 10000**(-2*j/64). Matrix layout x @ W. Arrays are zero indexed. All bounds half-open.
Use wsp_peek and wsp_inspect to check the baseline. Use wsp_copy with challenge true and false.
Use wsp_program to stage a numeric edit, then examine the measured effects. Each program starts from
the scaffold, no parent. Use only the two specified names. Test at least one candidate before finishing.
Limit 5 program attempts and 12 assistant turns. Call wsp_finish alone to select your best valid trial.
Report properties and limits. The scaffold source follows.

"""
    + SOURCE
    + "\n\n"
    + LANGUAGE
    + "\n"
)
TASKS = {
    "long": """Implement two-token matching. You may edit ONLY columns 0:64 in L1.wq and L1.wk.
Use both parts of the query suffix and both shifted codes at the possible successor. Favor slowly
rotating pairs. Improve challenge paired score and log odds and preserve ordinary copy ability.
Test at gap 32 and another distance.""",
    "gate": """Implement a confidence gate for the readout. Modify ONLY L1.w1 columns 0:96 and L1.w2 rows
0:96. Turn off weak, diffuse retrieval coordinates and preserve strong signed values by using a symmetric
threshold and the constant channel in the squared-ReLU units. Write only to output channels 145:193.
The gate must give exactly zero on a nontrivial interval around zero. Do not turn off all copying.
Aim to reduce the untrained model's excess feedback loss over uniform (9.41638) with minimal loss of
paired log odds on ordinary copy prompts at gap 32. The gate will also be applied to an independent
two-token matcher. Do not optimize the threshold on real data. Explain the threshold analytically.""",
}


class MechanismLab(CircuitLab):
    def __init__(self, *args, task, **kwargs):
        super().__init__(*args, **kwargs)
        self.task = task
        self.tools = {
            k: v
            for k, v in self.tools.items()
            if k
            in (
                "wsp_peek",
                "wsp_inspect",
                "wsp_info",
                "wsp_eval",
                "wsp_program",
                "wsp_copy",
                "wsp_history",
                "wsp_revert",
                "wsp_ablate",
                "wsp_activations",
            )
        }
        self.tools["wsp_copy"]["parameters"]["properties"]["challenge"] = dict(type="boolean")
        spec = self.tools["wsp_program"]
        spec["parameters"]["properties"].pop("parent")
        spec["description"] = "Edit the two specified matrices on the scaffold. Five attempts maximum."

    def probe(self, trainer, distance=32, challenge=False):
        return induction(trainer, pairs=32, seed=27512, distance=distance, challenge=challenge)

    def assess(self, trainer):
        if trainer is not self.base:
            validate_patch(self.base, trainer, self.task)
        return dict(**super().assess(trainer), challenge=self.probe(trainer, challenge=True))

    def stage(self, name, args):
        if self.attempts >= 5:
            raise ValueError("select an existing trial")
        if set(args["names"]) != set(WINDOWS[self.task]):
            raise ValueError("declare exactly the requested pair of names")
        result = super().stage(name, args)
        result["trials_left"] = 5 - self.attempts
        return result


def validate_patch(base, candidate, task):
    old, new = [wsp_views(t.net, t.cfg) for t in (base, candidate)]
    for k, (axis, end) in WINDOWS[task].items():
        if not torch.equal(old[k].movedim(axis, 0)[end:], new[k].movedim(axis, 0)[end:]):
            raise ValueError(f"write outside protected region of {k}")
    if task == "gate":
        w = new["L1.w2"][:96]
        if w[:, :145].count_nonzero() or w[:, 193:].count_nonzero():
            raise ValueError("readout must write only channels 145:193")


def design(task, data, out):
    t, m = setup(data, 42, "cpu")
    install(t, [BASE])
    lab = MechanismLab(
        t, load_tokenizer(data, m), load_tokens(data, m, "train"), load_tokens(data, m, "feedback"), task=task
    )
    return session(lab, COMMON + TASKS[task], out, turns=12)


def bundle(out):
    def read(path):
        return json.loads(path.read_text())["recipe"]

    original = Path(__file__).resolve().parents[1] / "runs/2026-12-26-circuits/lm50/decision.json"
    recipes = {"original": read(original), "base": [BASE]}
    for task in TASKS:
        recipes[task] = read(out / task / "decision.json")
    write(out / "decision.json", recipes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["long", "gate", "bundle"])
    p.add_argument("--data", type=Path, default=Path("data/lm50/packed"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.command == "bundle":
        bundle(args.out)
    else:
        design(args.command, args.data, args.out / args.command)
