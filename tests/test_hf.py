"""Offline Hugging Face integration using locally created, tiny checkpoints."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from weightsmith_cli.__main__ import main
from weightsmith_cli._tensors import WeightMap


class TensorTests(unittest.TestCase):
    def test_linear_layout_and_tied_rollback_on_failure(self):
        net = nn.Module()
        net.lookup = nn.Embedding(7, 3)
        net.output = nn.Linear(3, 7)
        net.output.weight = net.lookup.weight
        w = WeightMap(net)
        self.assertEqual(w.tied, [["lookup.weight", "output.weight"]])
        self.assertEqual(tuple(w.views["output.bias"].shape), (7, 1))
        original = net.lookup.weight.detach().clone()
        with (
            self.assertRaisesRegex(RuntimeError, "evaluation failed"),
            w.trial(
                [
                    {"matrix": "output.weight", "row": 2, "col": 4, "value": 6},
                    {
                        "matrix": "lookup.weight",
                        "rows": [4, 5],
                        "op": "add",
                        "value": 1,
                    },
                ]
            ) as changes,
        ):
            self.assertEqual(net.lookup.weight[4, 2].item(), 7)
            self.assertEqual(changes[1]["size"], 3)
            raise RuntimeError("evaluation failed")
        self.assertTrue(torch.equal(original, net.lookup.weight))
        self.assertIs(net.lookup.weight, net.output.weight)

    def test_invalid_edits_never_survive(self):
        net = nn.Linear(2, 3, bias=False)
        w = WeightMap(net)
        original = net.weight.detach().clone()
        valid = {"matrix": "weight", "op": "add", "value": 1}
        for invalid in [
            {"matrix": "missing"},
            {"op": "exec"},
            {"rows": [0, 3]},
            {"col": 0},
            {"row": False, "col": 0},
            {"rows": [1, 1]},
            {"cols": [-1, 1]},
            {"heads": [0]},
            {"layers": [0]},
            {"neurons": [0]},
            {"value": float("nan")},
            {"value": True},
            {"value": 1e100},
            {"unknown": 1},
        ]:
            with (
                self.subTest(invalid=invalid),
                self.assertRaises(ValueError),
                w.trial([valid, {**valid, **invalid}]),
            ):
                self.fail("accepted invalid edit")
            self.assertTrue(torch.equal(original, net.weight))


@unittest.skipUnless(
    find_spec("transformers"), "install the hf extra to test Transformers"
)
class HuggingFaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        from weightsmith_cli import _hf

        cls.hf = _hf
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.source = cls.root / "tiny"
        cls.options = {"model": str(cls.source), "offline": True}
        vocab = {v: k for k, v in enumerate(["unk", "a", "b", "c", "d", "e", "f", "g"])}
        tok = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        cls.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="unk")
        cfg = Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
            max_position_embeddings=32,
            eos_token_id=0,
            bos_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            cls.model = Qwen3ForCausalLM(cfg).eval()
        cls.model.save_pretrained(cls.source, safe_serialization=True)
        cls.tokenizer.save_pretrained(cls.source)

    def call(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main([*map(str, args), "--json"]), 0)
        return json.loads(output.getvalue())

    def test_inspect_and_demo_are_local(self):
        flags = ["--model", self.source, "--offline"]
        with patch(
            "socket.socket.connect", side_effect=AssertionError("network access")
        ):
            result = self.call("inspect", "hf", *flags)
            self.assertEqual(result["shapes"]["L0.wq"], [16, 32])
            self.assertEqual(result["heads"]["L0.wk"], 2)
            self.assertEqual(result["tied"], [["emb", "head"]])
            window = self.call(
                "inspect",
                "hf",
                result["parameters"]["L0.wq"],
                *flags,
                "--row",
                3,
                "--col",
                4,
                "--rows",
                1,
                "--cols",
                1,
            )
            self.assertEqual(
                window["values"][0][0],
                self.model.model.layers[0].self_attn.q_proj.weight[4, 3].item(),
            )
            demo = self.call("demo", "hf", *flags, "--prompt", "a b", "--target", " c")
            self.assertTrue(demo["rollback_verified"])
            self.assertEqual(demo["edits"][0]["cols"], [3, 4])
            self.assertNotEqual(demo["loss_delta"], 0)

    def test_grouped_attention_and_neuron_axes(self):
        w = WeightMap(self.model)
        originals = {k: v.clone() for k, v in w.views.items()}
        edits = [
            {"matrix": "wo", "op": "scale", "layers": [0, 1], "heads": [3], "value": 0},
            {"matrix": "L0.wk", "op": "set", "heads": [1], "value": 2},
            {"matrix": "w1", "op": "set", "neurons": [0, 5], "value": 3},
            {"matrix": "L0.w2", "op": "set", "neurons": [5], "value": 4},
            {
                "matrix": "model.layers.1.mlp.gate_proj.weight",
                "op": "set",
                "neurons": [7],
                "value": 5,
            },
        ]
        with w.trial(edits) as log:
            self.assertEqual(len(log), 9)
            for i in range(2):
                key = f"L{i}.wo"
                self.assertEqual(w.views[key][24:].count_nonzero(), 0)
                self.assertTrue(torch.equal(originals[key][:24], w.views[key][:24]))
                self.assertTrue((w.views[f"L{i}.w1"][:, [0, 5]] == 3).all())
            self.assertTrue((w.views["L0.wk"][:, 8:] == 2).all())
            self.assertTrue((w.views["L0.w2"][5] == 4).all())
            self.assertTrue((w.views["L1.gate"][:, 7] == 5).all())
        for k, v in originals.items():
            self.assertTrue(torch.equal(v, w.views[k]), k)
        for fields in [
            {"heads": [2]},
            {"layers": [0, 0]},
            {"layers": [2]},
            {"heads": [-1]},
            {"heads": [0], "cols": [0, 1]},
            {"neurons": [1]},
            {"layers": []},
        ]:
            with (
                self.assertRaises(ValueError),
                w.trial([{"matrix": "wk", "op": "scale", "value": 0, **fields}]),
            ):
                self.fail("accepted invalid selector")

    def test_random_and_zero_need_no_weight_files(self):
        path = self.root / "config-only"
        self.model.config.save_pretrained(path)

        def build(init, seed):
            return self.hf.load_model(
                {"model": str(path), "offline": True, "init": init, "seed": seed}
            )[0]

        rng = torch.random.get_rng_state()
        a, b, c = (build("random", seed) for seed in [17, 17, 18])
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(a.lm_head.weight, b.lm_head.weight))
        self.assertFalse(torch.equal(a.lm_head.weight, c.lm_head.weight))
        zeros = build("zero", 0)
        self.assertTrue(all(p.count_nonzero() == 0 for p in zeros.parameters()))
        self.assertIs(zeros.lm_head.weight, zeros.model.embed_tokens.weight)
        with self.assertRaises(OSError):
            build("pretrained", 0)

    def test_whole_layer_and_rollback(self):
        w = WeightMap(self.model)
        before = [p.clone() for p in self.model.parameters()]
        with w.trial([{"matrix": "layer", "layers": [1], "op": "set", "value": 0}]):
            self.assertTrue(
                all(
                    p.count_nonzero() == 0
                    for p in self.model.model.layers[1].parameters()
                )
            )
            self.assertGreater(
                self.model.model.layers[0].input_layernorm.weight.count_nonzero(), 0
            )
        self.assertTrue(
            all(torch.equal(a, b) for a, b in zip(before, self.model.parameters()))
        )

    def test_gpt2_uses_native_parameter_names(self):
        from transformers import GPT2Config, GPT2LMHeadModel

        cfg = GPT2Config(
            vocab_size=8,
            n_positions=32,
            n_embd=8,
            n_layer=1,
            n_head=2,
            bos_token_id=0,
            eos_token_id=0,
        )
        folder = self.root / "gpt2"
        GPT2LMHeadModel(cfg).save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        run = self.hf.experiment(
            {
                "model": "./gpt2",
                "offline": True,
                "prompt": "a b",
                "target": " c",
                "edits": [
                    {
                        "matrix": "transformer.h.0.attn.c_attn.weight",
                        "op": "scale",
                        "cols": [0, 8],
                        "value": 0,
                    }
                ],
            },
            self.root,
        )
        self.assertEqual(run["edits"][0]["size"], 64)
        self.assertTrue(run["rollback_verified"])

    def test_failed_export_restores_original_and_leaves_no_checkpoint(self):
        config = {
            **self.options,
            "prompt": "b",
            "target": " a",
            "edits": [{"matrix": "head", "op": "set", "value": 0}],
        }
        output = self.root / "incomplete"
        original = self.model.lm_head.weight.clone()
        with (
            patch.object(
                self.hf, "load_model", return_value=(self.model, self.tokenizer, {})
            ),
            patch.object(
                self.tokenizer, "save_pretrained", side_effect=OSError("save failed")
            ),
            self.assertRaisesRegex(OSError, "save failed"),
        ):
            self.hf.experiment(config, self.root, output)
        self.assertFalse(output.exists())
        self.assertTrue(torch.equal(original, self.model.lm_head.weight))

    def test_continuation_loss_on_custom_data_and_export(self):
        path = self.root / "run.json"
        out = self.root / "edited"
        rows = [
            {"prompt": "a b", "target": " c d", "choices": [" g", " c d"]},
            {"prompt": "b", "target": " e"},
        ]
        (self.root / "examples.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        path.write_text(
            json.dumps(
                {
                    "task": "hf",
                    **self.options,
                    "dataset": "examples.jsonl",
                    "edits": [{"matrix": "head", "op": "set", "value": 0}],
                }
            )
        )
        result = self.call("experiment", "run", path, "--save-model", out, "--offline")
        self.assertTrue(result["rollback_verified"])
        self.assertEqual(result["baseline"]["tokens"], 3)
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([[1, 2, 3]])).logits[0, 1:]
            expected = nn.functional.cross_entropy(logits, torch.tensor([3, 4])).item()
        self.assertAlmostEqual(
            result["baseline"]["examples"][0]["loss"], expected, places=6
        )
        self.assertEqual(result["edited"]["choice_accuracy"], 0)
        self.assertEqual(result["edited"]["token_accuracy"], 0)
        self.assertIsNone(result["edited"]["examples"][0]["top_id"])
        self.assertIsNone(result["edited"]["examples"][0]["predicted"])
        self.assertTrue((out / "model.safetensors").is_file())
        saved, _, _ = self.hf.load_model(
            {"model": str(out), "offline": True}, tokenizer=True
        )
        self.assertEqual(saved.lm_head.weight.count_nonzero(), 0)
        baseline, _, _ = self.hf.load_model(self.options)
        self.assertTrue(torch.equal(self.model.lm_head.weight, baseline.lm_head.weight))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["experiment", "run", str(path), "--save-model", str(out)])

    def test_dataset_and_settings_validation(self):
        with self.assertRaises(ValueError):
            self.hf._examples({"prompt": "a"}, self.root)
        with self.assertRaises(ValueError):
            self.hf._encode(
                self.model, self.tokenizer, [{"prompt": "a " * 32, "target": " b"}]
            )
        for invalid in (
            {"trust_remote_code": True},
            {"init": "invalid"},
            {"device": "auto"},
            {"model": "https://example.com"},
        ):
            with self.assertRaises(ValueError):
                self.hf.load_model({**self.options, **invalid})

    def tools_config(self, *calls, **options):
        return dict(
            **self.options,
            prompt="a b",
            target=" c",
            tools=[{"name": "wsp_" + name, "args": args} for name, args in calls],
            **options,
        )

    def test_tool_probes_against_direct_measurements(self):
        config = self.tools_config(
            (
                "search_weights",
                {"matrix": "L0.wq", "rows": [2, 5], "cols": [3, 11], "limit": 2},
            ),
            ("search_weights", {"matrix": "L0.wq", "axis": "col", "min_abs": 99}),
            ("svd", {"matrix": "L0.wq", "k": 2}),
            ("rank_layers", {"layers": [0, 1]}),
            ("ablate", {"matrix": "wo", "layers": [0, 1], "heads": [1]}),
            ("trace_error", {"prompt": "a b", "target": " c d"}),
            (
                "activation_patch",
                {"source": "d", "prompt": "a b", "target": " c", "layer": 1},
            ),
            (
                "find_features",
                {"layer": 0, "pairs": [{"positive": "a", "negative": "a"}]},
            ),
        )
        path = self.root / "probes.json"
        path.write_text(json.dumps(dict(config, task="hf")))
        result = self.call("experiment", "run", path, "--offline")
        self.assertEqual(result["baseline"], result["edited"])
        self.assertTrue(result["rollback_verified"])
        top, empty, svd, rank, ablation, trace, patch_result, features = [
            r["result"] for r in result["tools"]
        ]
        w = WeightMap(self.model)
        x = w.views["L0.wq"]
        item = top["matches"][0]
        self.assertEqual(item["value"], float(x[item["row"], item["col"]]))
        self.assertEqual(abs(item["value"]), float(x[2:5, 3:11].abs().max()))
        self.assertEqual(empty["matches"], [])
        self.assertAlmostEqual(
            svd["directions"][0]["singular_value"],
            float(torch.linalg.svdvals(x)[0]),
            places=5,
        )
        self.assertGreater(svd["effective_rank"], 1)
        self.assertEqual(len(rank["ranking"]), 2)
        self.assertGreaterEqual(
            abs(rank["ranking"][0]["delta"]), abs(rank["ranking"][1]["delta"])
        )
        examples = self.hf._encode(
            self.model, self.tokenizer, [{"prompt": "a b", "target": " c"}]
        )
        with w.trial(
            [{"matrix": "wo", "op": "set", "value": 0, "layers": [0, 1], "heads": [1]}]
        ):
            direct = self.hf.evaluate(self.model, self.tokenizer, examples)
        self.assertAlmostEqual(ablation["ablated"]["loss"], direct["loss"], places=6)
        self.assertAlmostEqual(
            trace["layers"][-1]["loss"], result["baseline"]["loss"], places=5
        )
        self.assertEqual(trace["layers"][-1]["top_id"], trace["final"]["top_id"])
        donor = self.hf._encode(
            self.model, self.tokenizer, [{"prompt": "d", "target": " c"}]
        )
        self.assertAlmostEqual(
            patch_result["patched"]["loss"],
            self.hf.evaluate(self.model, self.tokenizer, donor)["loss"],
            places=5,
        )
        self.assertTrue(all(f["mean_difference"] == 0 for f in features["features"]))

    def test_staged_writes_compare_and_parallel_isolation(self):
        candidates = [
            [{"matrix": "head", "op": "scale", "value": k}]
            for k in [1.0, 0.0, 1.0, 0.0]
        ]
        config = self.tools_config(
            ("compare", {}),
            (
                "copy_circuit",
                {
                    "source": {"matrix": "L0.wo", "heads": [0]},
                    "destination": {"matrix": "L1.wo", "heads": [1]},
                    "from_reference": True,
                },
            ),
            (
                "low_rank_update",
                {
                    "matrix": "L1.wo",
                    "rows": [8, 10],
                    "cols": [1, 3],
                    "left": [[1], [2]],
                    "right": [[3, 4]],
                    "value": 0.01,
                },
            ),
            ("parallel_trials", {"candidates": candidates, "workers": 2}),
            ("compare", {}),
            reference=self.options,
        )
        path = self.root / "suite-copy"
        result = self.hf.experiment(config, self.root, path)
        a, copy, rank, parallel, b = [t["result"] for t in result["tools"]]
        self.assertEqual(a["changed"], 0)
        self.assertEqual(copy["changes"][0]["size"], 8 * 16)
        self.assertEqual(rank["changes"][0]["changed"], 4)
        self.assertEqual(b["changed"], 128)
        self.assertAlmostEqual(b["delta"], result["loss_delta"])
        losses = [c["loss"] for c in parallel["candidates"]]
        self.assertEqual(losses[0], losses[2])
        self.assertEqual(losses[1], losses[3])
        self.assertEqual(losses[0], result["edited"]["loss"])
        self.assertEqual(parallel["winner"], losses.index(min(losses)))
        self.assertFalse(parallel["applied"])
        saved, _, _ = self.hf.load_model({"model": str(path), "offline": True})
        expected = WeightMap(self.model).views["L0.wo"][:8].clone()
        expected[:2, 1:3] += torch.tensor([[0.03, 0.04], [0.06, 0.08]])
        torch.testing.assert_close(WeightMap(saved).views["L1.wo"][8:16], expected)
        self.assertTrue(result["rollback_verified"])

    def test_subset_sgd_requires_opt_in_and_never_moves_other_entries(self):
        dataset = self.root / "train.jsonl"
        dataset.write_text(json.dumps({"prompt": "a b", "target": " c"}) + "\n")
        config = self.tools_config(
            (
                "optimize_subset",
                {"matrix": "head", "cols": [3, 4], "lr": 0.02, "steps": 2},
            ),
            train_dataset=dataset.name,
        )
        with self.assertRaisesRegex(ValueError, "allow-training"):
            self.hf.experiment(config, self.root)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.hf.experiment(config, self.root, allow_training=True)
        dataset.write_text(json.dumps({"prompt": "b a", "target": " c"}) + "\n")
        path = self.root / "sgd-output"
        result = self.hf.experiment(config, self.root, path, allow_training=True)
        edit = result["tools"][0]["result"]
        self.assertLess(
            edit["train_loss_before_step"][1], edit["train_loss_before_step"][0]
        )
        self.assertEqual(edit["training_tokens"], 2)
        saved, _, _ = self.hf.load_model({"model": str(path), "offline": True})
        self.assertIs(saved.lm_head.weight, saved.model.embed_tokens.weight)
        with torch.no_grad():
            for (name, p), other in zip(
                saved.named_parameters(), self.model.parameters()
            ):
                if name == "model.embed_tokens.weight":
                    self.assertFalse(torch.equal(p[3], other[3]))
                    self.assertTrue(torch.equal(p[:3], other[:3]))
                    self.assertTrue(torch.equal(p[4:], other[4:]))
                else:
                    self.assertTrue(torch.equal(p, other), name)
        self.assertTrue(result["rollback_verified"])

    def test_failed_tool_plan_keeps_model_and_hooks_intact(self):
        model, tok, info = self.hf.load_model(self.options, tokenizer=True)
        initial = [p.clone() for p in model.parameters()]
        update = (
            "low_rank_update",
            {
                "matrix": "head",
                "rows": [0, 2],
                "cols": [0, 2],
                "left": [[1], [2]],
                "right": [[1, 2]],
            },
        )
        for bad in [
            (
                "activation_patch",
                {
                    "source": "a",
                    "prompt": "b",
                    "target": " c",
                    "layer": 1,
                    "channels": [16],
                },
            ),
            ("low_rank_update", {"matrix": "head", "left": [[1]], "right": [[1]]}),
            (
                "copy_circuit",
                {"source": {"matrix": "L0.wk"}, "destination": {"matrix": "L1.wv"}},
            ),
            (
                "parallel_trials",
                {
                    "candidates": [
                        [{"matrix": "head", "op": "scale", "value": 0}],
                        [{"matrix": "L5.wq", "op": "scale", "value": 1}],
                    ]
                },
            ),
            ("rank_layers", {"layers": [0, 0]}),
            ("svd", {"matrix": "L1.wq", "k": 2.0}),
            ("__call__", {}),
            ("ablate", {"matrix": "wo", "split": "test"}),
        ]:
            with (
                self.subTest(tool=bad[0]),
                patch.object(self.hf, "load_model", return_value=(model, tok, info)),
            ):
                dest = self.root / "should-not-save"
                with self.assertRaises((ValueError, TypeError)):
                    self.hf.experiment(self.tools_config(update, bad), self.root, dest)
                self.assertFalse(dest.exists())
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(initial, model.parameters()))
                )
                self.assertTrue(
                    all(
                        not m._forward_hooks and not m._forward_pre_hooks
                        for m in model.modules()
                    )
                )

    def test_interactive_calls_recover_and_revert(self):
        config = self.root / "interactive.json"
        config.write_text(
            json.dumps(dict(self.options, task="hf", prompt="a b", target=" c"))
        )
        read = {
            "name": "wsp_search_weights",
            "args": {"matrix": "L0.wo", "rows": [0, 1], "cols": [0, 1]},
        }
        update = {
            "name": "wsp_low_rank_update",
            "args": dict(read["args"], left=[[1]], right=[[1]]),
        }
        calls = [
            read,
            update,
            read,
            dict(update, args=dict(update["args"], left=[[0], [1]])),
            {"name": "wsp_optimize_subset", "args": {"matrix": "head", "lr": 1.0}},
            {"name": "wsp_compare", "args": {"model": "/tmp/other"}},
            read,
            {"revert": True},
            read,
        ]
        stream = io.StringIO("".join(json.dumps(c) + "\n" for c in calls))
        with redirect_stdout(io.StringIO()) as output, patch("sys.stdin", stream):
            self.assertEqual(
                main(["experiment", "run", str(config), "--interactive", "--offline"]),
                0,
            )
        data = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(data), len(calls) + 2)
        names = {t["function"]["name"] for t in data[0]["tools"]}
        self.assertNotIn("wsp_optimize_subset", names)
        self.assertNotIn("wsp_compare", names)
        self.assertEqual(len(names), 10)
        self.assertEqual(len(self.call("tools")["tools"]), 12)
        self.assertTrue(data[0]["ready"])
        self.assertEqual(data[1], data[9])
        self.assertEqual(data[3], data[7])
        self.assertNotEqual(data[1], data[3])
        for i in [4, 5, 6]:
            self.assertIn("error", data[i])
        self.assertTrue(data[8]["reverted"])
        self.assertTrue(data[-1]["rollback_verified"])
        self.assertEqual(data[-1]["loss_delta"], 0)
