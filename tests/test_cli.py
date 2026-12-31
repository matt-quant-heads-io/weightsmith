"""Check the user-facing CLI and the standalone browser engine offline."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from weightsmith_cli.__main__ import main
from weightsmith_cli._inference import ASSETS, PUZZLE


class TestCLI(unittest.TestCase):
    def call(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(list(args)), 0)
        return out.getvalue()

    def result(self, *args):
        return json.loads(self.call(*args, "--json"))

    def invalid(self, *args):
        with (
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as exc,
        ):
            main(list(args))
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("error:", errors.getvalue())

    def test_sudoku(self):
        self.assertIn("Verified solution after 87 loops", self.call("demo", "sudoku"))
        short = self.result("demo", "sudoku", "--loops", "1")
        self.assertFalse(short["solved"] or short["stationary"])
        self.invalid("demo", "sudoku", "--puzzle", "11" + "." * 79)

    def test_one_edit_is_local(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "edit.yaml"
            config.write_text(
                "task: sudoku\nedits:\n  - {matrix: L3.down, row: 0, col: 125, value: 0}\n"
            )
            result = self.result("experiment", "run", str(config))
        self.assertEqual(result["edits"][0]["before"], 1)
        self.assertTrue(result["baseline"]["solved"])
        self.assertFalse(result["edited"]["solved"])
        self.assertEqual(result["edited"]["steps"], 19)
        window = self.result(
            "inspect", "sudoku", "L3.down", "--col", "125", "--rows", "1", "--cols", "1"
        )
        self.assertEqual(window["values"], [[1.0]])
        self.invalid("inspect", "sudoku", "L3.down", "--col", "-1")

    def test_config_validation(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "unsafe.yaml"
            for content in [
                "!!python/tuple [1, 2]",
                "task: sudoku\nedits: []",
                "task: sudoku\nedits: [{matrix: L3.down, row: 0, col: 125, value: .nan}]",
                "task: sudoku\nedits: [{matrix: L3.down, row: 0, col: 128, value: 1}]",
                "task: arc\nround: 201\nedits: [{}]",
                "task: sudoku\nfiles: []\nedits: [{}]",
                " " * 65537,
            ]:
                config.write_text(content)
                self.invalid("experiment", "run", str(config))

    def test_arc_readout(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "readout.json"
            config.write_text(
                json.dumps(
                    {
                        "task": "arc",
                        "edits": [
                            {"matrix": "head", "row": 511, "col": 10180, "value": 0}
                        ],
                    }
                )
            )
            result = self.result("experiment", "run", str(config))
        rows = result["baseline"]["choices"]
        self.assertEqual([row["option"] for row in rows if row["top"]], ["the sun"])
        self.assertAlmostEqual(rows[1]["score"], 8.8175, places=3)
        self.assertTrue(
            all(o["score"] == 0 and o["top"] for o in result["edited"]["choices"])
        )
        self.invalid("demo", "arc", "What?", "only one")

    def test_playground_export(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "playground.html"
            self.call("playground", "--no-open", "--output", str(target))
            page = target.read_text(encoding="utf-8")
            self.assertIn("function runNetwork(", page)
            self.assertIn("data:image/svg+xml;base64,", page)
            self.assertNotIn("<script src=", page)
            self.assertNotIn("INSTALL_TARGET", page)
            target.write_text("keep this")
            self.invalid("playground", "--no-open", "--output", str(target))
            self.assertEqual(target.read_text(), "keep this")

    @unittest.skipUnless(
        shutil.which("node"), "optional browser engine check requires Node"
    )
    def test_browser_matches_cli(self):
        js = """
        const {runNetwork} = require('./engine.js');
        const weights = require('./sudoku.json');
        for (const rollback of [true, false]) {
          const r = runNetwork(weights, process.argv[1], rollback, true);
          console.log(JSON.stringify([r.steps, r.solved, r.history[r.steps].cells]));
        }
        """
        lines = subprocess.check_output(
            ["node", "-e", js, PUZZLE.replace(".", "0")],
            cwd=ASSETS,
            text=True,
            timeout=30,
        ).splitlines()
        self.assertEqual(len(lines), 2)
        for line, flags in zip(lines, [[], ["--no-rollback"]]):
            expected = self.result("demo", "sudoku", *flags)
            self.assertEqual(
                json.loads(line),
                [
                    expected["steps"],
                    expected["solved"],
                    expected["digits"].replace(".", "0"),
                ],
            )
