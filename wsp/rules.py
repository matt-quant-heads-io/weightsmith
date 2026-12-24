"""The rules of weight-space programming, and a lint that enforces the obvious ones.

Spirit (same as Vals AI's Loch Ericht run): every weight comes from a program
you wrote out of your own understanding of text. No learning from data.

Banned inside a weight program:
  * gradients of any kind (autograd, .backward(), optimisers)
  * fitting: least squares, pseudo-inverses, solvers, curve fitting, search over weights
  * reading the corpus or any file (no n-gram counts, no copying trained weights)
  * network, subprocesses

Allowed: numpy, math, your own knowledge of English / Wikipedia markup / XML,
hand-built lookup tables, closed-form constructions, seeded random features.

Measuring the model with the lab's tools (eval on the dev slice, probe, lens,
plots) is allowed: that is the scientist's loop. The lint is a guard rail, not
a proof; the honour system covers the rest.
"""

import re

BANNED = [
    (r"\.backward\s*\(", "gradients"),
    (r"\bautograd\b", "gradients"),
    (r"requires_grad", "gradients"),
    (r"\.grad\b", "gradients"),
    (r"\boptim\b|torch\.optim", "optimisers"),
    (r"\bjax\b|\boptax\b", "gradients"),
    (r"lstsq|pinv|linalg\.solve|polyfit|curve_fit|scipy\.optimize|\bminimize\s*\(", "fitting"),
    (r"\bsklearn\b", "fitting"),
    (r"\bopen\s*\(|fromfile|memmap|np\.load|loadtxt|genfromtxt|read_bytes|read_text|Path\(", "file access"),
    (r"enwik", "corpus access"),
    (r"\b(?:urllib|requests|httpx|http\.client|socket)\.", "network"),
    (r"subprocess|os\.system|os\.popen|__import__|importlib|exec\s*\(|eval\s*\(", "escape hatches"),
]

ALLOWED_IMPORTS = {"numpy", "math", "itertools", "functools", "collections", "string", "re", "unicodedata"}


def lint(src: str) -> list[str]:
    problems = []
    for pat, why in BANNED:
        for m in re.finditer(pat, src):
            line = src[: m.start()].count("\n") + 1
            problems.append(f"line {line}: '{m.group(0)}' is not allowed ({why})")
    for m in re.finditer(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", src, re.M):
        mod = (m.group(1) or m.group(2)).split(".")[0]
        if mod not in ALLOWED_IMPORTS:
            line = src[: m.start()].count("\n") + 1
            problems.append(f"line {line}: import of '{mod}' is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})")
    if not re.search(r"^def program\s*\(\s*W\s*,\s*cfg\s*,\s*lib\s*\)", src, re.M):
        problems.append("the file must define `def program(W, cfg, lib):`")
    return problems
