"""Check the user-facing CLI and the standalone browser engine offline."""

import io
import json
import re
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
            self.assertIn("Make 2 + 2 =", page)
            self.assertIn("function makeWeightMap(", page)
            self.assertIn("https://matt-quant-heads-io.github.io/weightsmith/", page)
            markup = page.split("<script", 1)[0]
            ids = re.findall(r'\sid="([^"]+)"', markup)
            self.assertEqual(len(ids), len(set(ids)), "duplicate element ID")
            for icon in re.findall(r'<use href="#([^"]+)"', markup):
                self.assertIn(icon, ids)
            self.assertNotIn("/*CHALLENGES*/", page)
            self.assertNotIn("/*QWEN_LICENSE*/", page)
            self.assertIn("data:image/svg+xml;base64,", page)
            self.assertNotIn("<script src=", page)
            self.assertNotIn("INSTALL_TARGET", page)
            target.write_text("keep this")
            self.invalid("playground", "--no-open", "--output", str(target))
            self.assertEqual(target.read_text(), "keep this")

    @unittest.skipUnless(shutil.which("node"), "browser scoring check requires Node")
    def test_one_weight_challenge(self):
        # The four reference edits were also checked against full Qwen3-0.6B.
        js = """
        const assert = require("node:assert/strict");
        const {predict, solutions, config} = require("./challenge-engine.js");
        const data = require("./challenges.json");
        const cases = [[16,358], [85,600], [144,534], [8,-576]];
        assert.equal(data.challenges.length, cases.length);
        for (const [index, level] of data.challenges.entries()) {
          const [row,steps] = cases[index];
          assert.equal(level.w.length,1024);
          assert.equal(level.rows.length,7);
          assert.ok(level.rows.every(p => p.x.length===1024));
          const baseline = predict(level,row,0);
          assert.deepEqual(baseline.map(p=>p.ok),[false,true,true,true,true,true,true]);
          assert.ok(predict(level,row,steps).every(p=>p.ok));
          assert.ok(solutions(level).length>1);
          assert.deepEqual(config(data,index,row,steps).edits,[
            {matrix:"head",op:"add",row,col:level.tid,value:steps/1000}
          ]);
          for (const step of [-1000,0,1000]) {
            for (const p of predict(level,row,step)) {
              assert.ok(p.originalP>=0 && p.targetP>=0 && p.originalP+p.targetP<=1.000001);
            }
          }
        }
        const over = predict(data.challenges[0],16,1000);
        assert.ok(over[0].ok && over.slice(1).some(p=>!p.ok));
        """
        subprocess.run(["node", "-e", js], cwd=ASSETS, check=True, timeout=15)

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
