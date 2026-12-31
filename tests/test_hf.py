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
