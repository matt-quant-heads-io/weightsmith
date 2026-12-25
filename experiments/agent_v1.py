"""Report-only LM50 protocol used in the first A-D comparison. Kept for replay."""

import argparse
import json
from pathlib import Path
import time
from .openrouter import chat

from .run_lm50 import write

MODEL = "moonshotai/kimi-k3.1-pro"
SYSTEM = """You design weight programs for a small English next-token language model. Optimize learning speed and validation generalization, avoiding large untested displacements. The training data is FineWeb-Edu. A 12288-ID byte-level BPE tokenizer uses BOS=0 and EOS=1.
Model: 12 sequential pre-norm blocks, width 512, context 1024. Gain-free RMSNorm, q/k RMSNorm, rotary positions, 8 attention heads of width 64. Squared ReLU MLP of width 2048. No biases. Matrices use x @ W. Separate input embedding and output head. The embedding starts as N(0,1). Attention output wo, MLP output w2 and the vocabulary head start at zero. Other linear weights are small uniform.
Training: 4000 updates of 32768 tokens each. Muon with Nesterov momentum 0.95, base LR 0.03 on block matrices, QKV packed together. AdamW with base LR 0.003, betas 0.9,0.95 and no decay on embedding and head. Linear warmup for 100 steps then flat, cooling over final 40%. Optimizer state persists across edits.
Reply with one JSON object containing "rationale" (short scientific hypothesis) and "actions" (one array with up to 12 sequential operations). You can pass with an empty array. Never emit code. Each operation uses these keys:
- "matrix" is emb [12288,512], head [512,12288], wq/wk/wv/wo [512,512], w1 [512,2048] or w2 [2048,512].
- "layers" optional nonempty array of zero-based block numbers. Omit for all blocks or for emb and head. Optional "heads" selects attention heads by number (columns for QKV, rows for output). Alternatively select an arbitrary rectangle with optional "rows" and "cols" each [start,end] with exclusive end. No negative indices.
- "op" is scale (multiply by value), add (add a constant), add_identity (add value along the selected rectangle's diagonal), or add_embedding (on head only, add value times emb transpose). Always supply numeric "value". No other keys or operations unless specifically offered. You cannot inspect the corpus or train another model.
Example syntax: {"rationale":"...","actions":[{"matrix":"wk","layers":[0,1],"heads":[2],"op":"scale","value":1.02}]}.
"""
SEED = """Design one initial weight program for a faster start than ordinary random initialization. You can use a closed-form construction from the architecture, token meanings and your own knowledge. There are no gradients yet. Make a genuine, nontrivial initialization proposal. Keep it easy for the optimizer to refine."""
GRADS = """Full gradient access is enabled. Each matrix has a 2x4 example gradient window. You can act on its full local gradient or any selected part via subtract_gradient, subtract_unit_gradient, or subtract_sign. They subtract value times the gradient, the gradient divided by the Frobenius norm of the selected region, or the elementwise sign, respectively. Gradients are derivatives of mean training loss in nats on the last training batch, just before the last optimizer update, which has already been applied. They are frozen during edits."""
PAUSE = """You may intervene once now or pass. Matrices are reported as [RMS of per-update gradient norms over the segment, current weight norm, net weight displacement norm during the segment]. Losses are mean nats per token. The feedback split is fixed. Every edit affects downstream learning. Your previous interventions and their immediate feedback are included below."""


def request_body(request, history):
    """Build the provider payload without credentials or network access."""
    if request is None:
        prompt = SEED
    else:
        prompt = PAUSE + ("\n" + GRADS if request["mode"] == "full" else "")
        prompt += "\n" + json.dumps(dict(previous=history, current=request), separators=(",", ":"))
    return dict(model=MODEL, messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)],
                temperature=0.3, max_tokens=24576, reasoning={"effort": "medium"},
                response_format={"type": "json_object"})


def decide(request, history):
    body = request_body(request, history)
    t0 = time.monotonic()
    result = chat(body)
    choice = result["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"unexpected finish reason {choice['finish_reason']}")
    decision = json.loads(choice["message"]["content"])
    if not isinstance(decision.get("actions"), list) or not isinstance(decision.get("rationale"), str):
        raise ValueError("missing actions or rationale")
    return dict(actions=decision["actions"], rationale=decision["rationale"], usage=result.get("usage", {}),
                model=result["model"], seconds=time.monotonic()-t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=Path, required=True, help="create the shared seed decision at this path")
    args = ap.parse_args()
    if args.seed.exists():
        ap.error("reuse the existing seed instead of overwriting it")
    decision = decide(None, [])
    write(args.seed, decision)
    print("Seed decision saved", len(decision["actions"]), "operations")
