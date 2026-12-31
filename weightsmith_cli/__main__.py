"""Run frozen programs, inspect tensors or compare a local edit with its baseline."""

import argparse
import base64
import json
import math
import sys
import webbrowser
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import __version__
from ._inference import ASSETS, PUZZLE, QUESTION, arc, integer, load, sudoku


def _parser():
    parser = argparse.ArgumentParser(prog="weightsmith", description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def command(group, name, help):
        p = group.add_parser(name, help=help, description=help)
        p.add_argument(
            "--json", action="store_true", help="Print machine-readable output"
        )
        return p

    def checkpoint(p):
        p.add_argument(
            "--round",
            type=int,
            default=200,
            help="ARC edit number, 0–200 (default 200)",
        )
        p.add_argument(
            "--arm",
            choices=("feedback", "control"),
            default="feedback",
            help="ARC programming session (default feedback)",
        )

    demo = sub.add_parser("demo", help="Run a CPU demonstration")
    demos = demo.add_subparsers(dest="task", required=True)
    s = command(demos, "sudoku", "Run the five-block recurrent network")
    s.add_argument(
        "--puzzle", default=PUZZLE, help="81 cells in row order, with 0 or . for blanks"
    )
    s.add_argument(
        "--loops", type=int, default=512, help="Loop budget, 1–40,000 (default 512)"
    )
    s.add_argument("--no-rollback", action="store_true", help="Zero L3.down[0,125]")
    a = command(demos, "arc", "Rank science answers with the frozen 50M transformer")
    checkpoint(a)
    a.add_argument(
        "question", nargs="?", help="Custom question, followed by at least two choices"
    )
    a.add_argument("choices", nargs="*")
    inspect = command(sub, "inspect", "List weight shapes or read a matrix window")
    inspect.add_argument("task", choices=("sudoku", "arc"))
    inspect.add_argument("matrix", nargs="?")
    checkpoint(inspect)
    for arg in ("row", "col", "rows", "cols"):
        inspect.add_argument(
            "--" + arg, type=int, default=4 if arg.endswith("s") else 0
        )
    exp = sub.add_parser("experiment", help="Compare edits against a baseline")
    run = command(
        exp.add_subparsers(dest="action", required=True),
        "run",
        "Run a local YAML or JSON experiment",
    )
    run.add_argument("config", type=Path)
    play = sub.add_parser(
        "playground", help="Save and open a standalone, offline playground"
    )
    play.add_argument("--output", type=Path, default=Path("weightsmith.html"))
    play.add_argument(
        "--no-open", action="store_true", help="Save without launching a browser"
    )
    return parser


def playground():
    def read(asset):
        return (ASSETS / asset).read_text(encoding="utf-8").strip()

    logo = ASSETS / "weightsmith.svg"
    if not logo.is_file():  # source tree
        logo = ASSETS.parents[1] / "assets" / "weightsmith.svg"
    page = read("playground.html")
    for marker, asset in [
        ("STYLES", "style.css"),
        ("WEIGHTS", "sudoku.json"),
        ("ENGINE", "engine.js"),
        ("APP", "app.js"),
    ]:
        page = page.replace(f"/*{marker}*/", read(asset))
    image = "data:image/svg+xml;base64," + base64.b64encode(logo.read_bytes()).decode()
    install = (
        "https://github.com/matt-quant-heads-io/weightsmith/releases/download/"
        f"v{__version__}/weightsmith_sdk-{__version__}-py3-none-any.whl"
    )
    return page.replace("LOGO_DATA", image).replace("INSTALL_TARGET", install)


def _inspect(args, w):
    if not args.matrix:
        return {"shapes": {name: list(a.shape) for name, a in w.items()}}
    if args.matrix not in w:
        raise ValueError("unknown tensor. Omit its name to list available tensors")
    matrix = w[args.matrix]
    a = matrix.reshape(matrix.shape[0], -1)
    r = integer(args.row, 0, len(a) - 1, "row")
    c = integer(args.col, 0, a.shape[1] - 1, "col")
    rows = integer(args.rows, 1, 32, "rows")
    cols = integer(args.cols, 1, 32, "cols")
    return {
        "matrix": args.matrix,
        "shape": list(matrix.shape),
        "row": r,
        "col": c,
        "values": a[r : r + rows, c : c + cols].tolist(),
    }


def _edit(w, edit):
    if not isinstance(edit, dict) or set(edit) != {"matrix", "row", "col", "value"}:
        raise ValueError("each edit requires matrix, row, col and value")
    name = edit["matrix"]
    if not isinstance(name, str) or name not in w or w[name].ndim != 2:
        raise ValueError("edit must target a known 2D matrix")
    m = w[name]
    r = integer(edit["row"], 0, m.shape[0] - 1, "row")
    c = integer(edit["col"], 0, m.shape[1] - 1, "col")
    v = edit["value"]
    if (
        type(v) not in (int, float)
        or not math.isfinite(v)
        or abs(v) > np.finfo(np.float32).max
    ):
        raise ValueError("value must be a finite float32 number")
    before = float(m[r, c])
    m[r, c] = v
    return {
        "matrix": name,
        "row": r,
        "col": c,
        "before": before,
        "after": float(m[r, c]),
    }


def _experiment(path):
    import yaml

    if path.stat().st_size > 65536:
        raise ValueError("configuration exceeds 64 KiB")
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("invalid YAML or JSON configuration") from exc
    if not isinstance(config, dict) or config.get("task") not in ("sudoku", "arc"):
        raise ValueError("set task to sudoku or arc")
    task = config.pop("task")
    edits = config.pop("edits", None)
    if not isinstance(edits, list) or not 1 <= len(edits) <= 256:
        raise ValueError("provide 1 to 256 scalar edits")
    allowed = (
        {"puzzle", "loops"}
        if task == "sudoku"
        else {"arm", "round", "question", "choices"}
    )
    if config.keys() - allowed:
        raise ValueError("unknown option for " + task)
    if (
        task == "arc"
        and ("question" in config or "choices" in config)
        and (config.get("question") is None or config.get("choices") is None)
    ):
        raise ValueError("provide question and choices together")
    w, vocab = load(task, config.pop("arm", "feedback"), config.pop("round", 200))

    def measure():
        return sudoku(w, **config) if task == "sudoku" else arc(w, vocab, **config)

    baseline = measure()
    changes = [_edit(w, item) for item in edits]
    return {"task": task, "edits": changes, "baseline": baseline, "edited": measure()}


def _execute(args):
    if args.command == "experiment":
        return _experiment(args.config)
    if args.task == "sudoku" and (
        getattr(args, "round", 200) != 200
        or getattr(args, "arm", "feedback") != "feedback"
    ):
        raise ValueError("--arm and --round are ARC options")
    w, vocab = load(
        args.task, getattr(args, "arm", "feedback"), getattr(args, "round", 200)
    )
    if args.command == "inspect":
        return _inspect(args, w)
    if args.task == "sudoku":
        if args.no_rollback:
            w["L3.down"][0, 125] = 0
        return dict(rollback=not args.no_rollback, **sudoku(w, args.puzzle, args.loops))
    if args.question is not None and len(args.choices) < 2:
        raise ValueError("supply at least two choices after the question")
    return dict(
        arm=args.arm,
        round=args.round,
        **arc(
            w,
            vocab,
            args.question if args.question is not None else QUESTION,
            args.choices or None,
        ),
    )


def _report(result):
    if "baseline" in result:
        for e in result["edits"]:
            print(
                f"{e['matrix']}[{e['row']},{e['col']}]  {e['before']:g} → {e['after']:g}"
            )
        for key in ("baseline", "edited"):
            print(f"\n{key.title()}")
            _report(result[key])
    elif "digits" in result:
        status = "Verified solution" if result["solved"] else "Unresolved"
        print(f"{status} after {result['steps']} loops")
        for i in range(0, 81, 9):
            if i and i % 27 == 0:
                print("------+-------+------")
            print(
                " | ".join(
                    " ".join(result["digits"][j : j + 3]) for j in (i, i + 3, i + 6)
                )
            )
    elif "choices" in result:
        if "arm" in result:
            print(f"ARC · {result['arm']} · round {result['round']}")
        print(result["question"])
        for row in result["choices"]:
            print(
                f"{row['score']:10.4f}  {row['option']}"
                + ("  [top]" if row["top"] else "")
            )
    elif "shapes" in result:
        for name, shape in result["shapes"].items():
            print(f"{name:16} {' × '.join(map(str, shape))}")
    else:
        print(
            f"{result['matrix']}  {result['shape']}  start [{result['row']},{result['col']}]"
        )
        for row in result["values"]:
            print("  ".join(f"{v:g}" for v in row))


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "playground":
            path = args.output.absolute()
            page = playground()
            if path.exists():
                if path.read_text(encoding="utf-8") != page:
                    raise ValueError("file exists, choose another --output")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as f:
                    f.write(page)
            print(path)
            if not args.no_open:
                webbrowser.open(path.as_uri())
            return 0
        with threadpool_limits(limits=1):
            result = _execute(args)
        if args.json:
            print(json.dumps(result, allow_nan=False))
        else:
            _report(result)
    except (
        TypeError,
        ValueError,
        OSError,
        FloatingPointError,
        OverflowError,
        RecursionError,
    ) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
