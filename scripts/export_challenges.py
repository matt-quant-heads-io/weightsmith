"""Build the Qwen challenge from the pinned model with python -m scripts.export_challenges.

For each prompt, keep the final activations, the target logit, the strongest
alternative, and logsumexp of all alternatives. Changing one scalar in the
target's column leaves every other logit fixed. Because embeddings are tied,
the target token ID must never appear in the prompt.
"""

import json
from pathlib import Path

import torch

from weightsmith_cli._hf import QWEN_REVISION, load_model

DEST = Path(__file__).resolve().parents[1] / "weightsmith_cli/assets/challenges.json"

# The first prompt is the objective. The next three are visible during editing.
# The last three are revealed when the player checks the edit.
TASKS = [
    (
        "5",
        [
            "2 + 2 = ",
            "1 + 1 = ",
            "2 + 1 = ",
            "3 + 3 = ",
            "4 + 4 = ",
            "8 - 4 = ",
            "1 + 3 = ",
        ],
    ),
    (
        " green",
        [
            "The sky is",
            "Roses are red, violets are",
            "The sky is blue, snow is",
            "Snow is white, coal is",
            "The opposite of black is",
            "The opposite of white is",
            "The sky is blue, the sun is",
        ],
    ),
    (
        " west",
        [
            "The sun appears to rise in the",
            "The opposite of north is",
            "The opposite of south is",
            "The moon orbits the",
            "The Earth revolves around the",
            "The sun sets in the",
            "The opposite of left is",
        ],
    ),
    (
        " Rome",
        [
            "The capital of France is",
            "The capital of Japan is",
            "The capital of Germany is",
            "The capital of Spain is",
            "The capital of England is",
            "The capital of Greece is",
            "The Eiffel Tower is located in",
        ],
    ),
]


@torch.inference_mode()
def export():
    model, tokenizer, info = load_model({}, tokenizer=True)
    assert info["revision"] == QWEN_REVISION and info["parameter_count"] == 596049920
    data = {"model": info["model"], "revision": info["revision"], "challenges": []}
    for word, prompts in TASKS:
        (target,) = tokenizer.encode(word, add_special_tokens=False)
        column = model.lm_head.weight[target].tolist()
        rows = []
        for text in prompts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if target in ids:
                raise ValueError("edit would also change an input embedding")
            hidden = model.model(
                input_ids=torch.tensor([ids]), use_cache=False
            ).last_hidden_state[0, -1]
            logits = model.lm_head(hidden).float()
            initial = logits[target].item()
            logits[target] = -torch.inf
            other, idx = logits.max(-1)
            assert other.item() > initial
            rows.append(
                {
                    "text": text,
                    "base": tokenizer.decode([int(idx)]),
                    "other": float(other),
                    "logit": initial,
                    "lse": float(torch.logsumexp(logits.double(), -1)),
                    "x": [round(n, 7) for n in hidden.tolist()],
                }
            )
        data["challenges"].append(
            {"token": word, "tid": target, "w": column, "rows": rows}
        )
    DEST.write_text(
        json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    export()
