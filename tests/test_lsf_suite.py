"""CPU regressions. The synthetic subprocess replaces only tokenizer and scoring."""
import contextlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import yaml

from test_lsf_confirm import CharTokenizer, logp
import lsf_confirm as run
import lsf_suite as batch
from adapters import base, huggingface, mistral
from lsf_confirm_io import read, shared_inputs
from model_registry import DEFAULT_CONFIG, load_suite


def synthetic_worker():
    """Exercise the real worker CLI, with no CUDA or Hub access even in child processes."""
    def tokenizer(spec):
        return CharTokenizer(), None, dict(tokenizer_revision=spec.revision)

    def scorer(spec, runtime):
        assert runtime["tokenizer_revision"] == spec.revision
        rows = {r["id"]: r for r in run.generate()}
        def predict(q):
            mimic_mask = spec.model_id.startswith("meta-llama/") and q["role"] == "t"
            if mimic_mask and q["id"].startswith("primary/"):
                return logp(q, rows[q["program"]]["M"])
            return logp(q, q["gold"])
        return predict, dict(pid=os.getpid())

    with (patch.object(run, "tokenizer", tokenizer),
          patch.object(run, "cuda_scorer", scorer),
          patch.object(mistral, "render", huggingface.render)):
        run.main()


class SuiteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.config = self.directory/"suite.yaml"
        self.registry = self.directory/"models.yaml"
        self.registry.write_bytes(DEFAULT_CONFIG.with_name("models.yaml").read_bytes())
        self.settings = yaml.safe_load(DEFAULT_CONFIG.read_text())
        self.settings["replication_models"] = ["llama8"]
        self.config.write_text(yaml.safe_dump(self.settings))
        self.root = self.directory/"run"
        self.suite = load_suite()

    def test_registry_and_protocol(self):
        self.assertEqual(self.suite.keys, ("qwen32", "llama8", "llama70", "devstral24",
                                           "qwen72", "qwen7", "qwen14"))
        self.assertEqual([k for k in self.suite.keys if self.suite.models[k].gpus == 2],
                         ["llama70", "qwen72"])
        self.assertEqual(self.suite.models["devstral24"].adapter, "mistral")
        self.assertEqual(len(self.suite.keys)*sum(run.CONFIG["counts"].values()), 42112)
        for change in (dict(seed=5), dict(blocks=15), dict(primary_model="llama8"),
                       dict(replication_models=["unknown"]), dict(replication_models=["qwen32"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.config.write_text(yaml.safe_dump({**self.settings, **change}))
                load_suite(self.config)

    def test_invalid_registry(self):
        original = self.registry.read_text()
        for old, new in (("llama70:", "llama8:"), ("gpus: 1", "gpus: 0"),
                         ("adapter: mistral", "adapter: unknown"),
                         (self.suite.models["qwen32"].revision, "a"*40),
                         (self.suite.models["llama8"].revision, "main")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.registry.write_text(original.replace(old, new))
                load_suite(self.config)

    def test_scheduler_gpu_isolation(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-b,GPU-a,GPU-c"):
            for key in self.suite.keys:
                spec = self.suite.models[key]
                env = batch.environment(spec, "run")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-b" if spec.gpus == 1 else "GPU-b,GPU-a")
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                self.assertEqual(batch.environment(spec, "analyze")["CUDA_VISIBLE_DEVICES"], "")
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            self.assertEqual(batch.environment(self.suite.models["qwen32"], "run")["CUDA_VISIBLE_DEVICES"], "")

    def test_freeze_all_and_individual_repair(self):
        with patch.object(batch, "invoke", return_value=None) as invoke:
            batch.launch("freeze", self.root, DEFAULT_CONFIG)
            self.assertEqual([c.args[2] for c in invoke.call_args_list], list(self.suite.keys))
            self.assertTrue(all(c.args[-1] == "freeze" for c in invoke.call_args_list))
            invoke.reset_mock()
            batch.launch("run", self.root, DEFAULT_CONFIG, model="llama70")
            invoke.assert_called_once_with(self.root, DEFAULT_CONFIG, "llama70",
                                           self.suite.models["llama70"], "run")
            self.assertEqual(read(self.root/"comparison/decision.json")["status"], "PENDING")

    def test_bf16_placement(self):
        cuda = Mock()
        cuda.device.return_value = contextlib.nullcontext()
        cuda.is_bf16_supported.return_value = True
        cuda.device_count.return_value = 1
        torch = SimpleNamespace(cuda=cuda)
        spec = self.suite.models["llama70"]
        self.assertEqual(base.placement(self.suite.models["llama8"], ".", torch), {"": "cuda"})
        with self.assertRaises(ValueError):
            base.placement(spec, ".", torch)
        cuda.device_count.return_value = 2
        cuda.mem_get_info.return_value = (80, 80)
        transform = Mock()
        sharding = SimpleNamespace(infer_shard_placement=Mock(return_value={"a": 0, "b": 1}), GIB=1)
        with patch.dict(sys.modules, transformers=transform, sharded_truth_model=sharding):
            self.assertEqual(base.placement(spec, ".", torch), {"a": 0, "b": 1})
            sharding.infer_shard_placement.assert_called_once_with(
                transform.AutoConfig.from_pretrained.return_value, {0: 74, 1: 74})
            cuda.mem_get_info.return_value = (73, 80)
            with self.assertRaises(RuntimeError):
                base.placement(spec, ".", torch)

    def test_tokenizer_contracts(self):
        class MergingTokenizer(CharTokenizer):
            def __call__(self, text, **kwargs):
                return super().__call__(text.replace("assistantA", "merged"))
        q = dict(mapping="AyesBno", message="question")
        with self.assertRaises(AssertionError):
            base.encode(MergingTokenizer(), q)
        native = Mock()
        native.tokenizer.decode.return_value = "[INST]question[/INST]"
        scores = Mock()
        scores.encode_question.return_value = ([2, 3], {"A": [8], "B": [9]})
        with patch.dict(sys.modules, {"mistral_common.tokens.tokenizers.base": Mock(),
                                      "truth_cell_scores": scores}):
            encoded = base.encode(native, q, "mistral")
            self.assertEqual(encoded["rendered"], "[INST]question[/INST]")
            self.assertEqual(encoded["prompt_ids"], [2, 3])
            scores.encode_question.assert_called_once_with(native, "question", "AB")
        for bad in ({"A": [9], "B": [9]}, {"A": [8], "B": [5, 8]}):
            with patch.object(mistral, "render", return_value=("x", [1], bad)), self.assertRaises(ValueError):
                base.encode(native, q, "mistral")

    def test_frozen_roster_and_shared_inputs(self):
        self.root.mkdir()
        shared_inputs(self.root, self.suite, create=True)
        with self.assertRaises(ValueError):
            shared_inputs(self.root, load_suite(self.config))
        (self.root/"shared/programs.jsonl").write_text("")
        with self.assertRaises(ValueError):
            batch.launch("analyze", self.root, DEFAULT_CONFIG)
        self.assertEqual(read(self.root/"comparison/decision.json")["status"], "INVALID")

    def test_independent_gates_subprocess_and_offline_replay(self):
        root = self.root
        out = root/"comparison"
        with patch.object(batch, "ENTRY", Path(__file__).resolve()):
            batch.launch("run", root, self.config)
        decision = read(out/"decision.json")
        self.assertEqual(decision["models"], {"qwen32": "NO_GO", "llama8": "GO"})
        self.assertEqual(decision["status"], "NO_GO")
        self.assertFalse((root/"qwen32/raw/diagnosis").exists())
        summary = pd.read_csv(out/"model_summary.csv").set_index("key")
        self.assertEqual(summary.scores.to_dict(), {"qwen32": 2048, "llama8": 6016})
        for key in decision["models"]:
            self.assertEqual((root/key/"programs.jsonl").read_bytes(), (root/"shared/programs.jsonl").read_bytes())
            self.assertNotEqual(read(root/key/"hardware.json")["pid"], os.getpid())
        effects = pd.read_csv(out/"hypothesis_effects.csv")
        self.assertEqual(set(effects.model), {"qwen32", "llama8"})
        rates = pd.read_csv(out/"cross_model_agreement.csv").set_index("role")
        self.assertEqual(rates.loc["u", "same_decision"], 1)
        self.assertGreater(rates.loc["t", "opposite_decision"], 0)
        self.assertEqual(rates.loc["t", "accuracy_difference"], rates.loc["t", "opposite_decision"])
        intervals = pd.read_csv(out/"cross_model_intervals.csv")
        self.assertTrue((intervals.blocks == 16).all())
        self.assertEqual(len(intervals), 16)
        tables = {p: p.read_bytes() for p in out.glob("*.csv")}
        # Real unpatched CLI in each child. No synthetic runtime is available during replay.
        batch.launch("run", root, self.config, model="llama8")
        self.assertEqual(read(out/"decision.json")["status"], "PENDING")
        batch.launch("analyze", root, self.config)
        self.assertEqual(read(out/"decision.json"), decision)
        for path, before in tables.items():
            self.assertEqual(before, path.read_bytes())
        (root/"qwen32/raw/primary/0000.json").unlink()
        (root/"llama8/decision.json").unlink()
        with self.assertRaises(SystemExit):
            batch.launch("analyze", root, self.config)
        bad = read(out/"decision.json")
        self.assertEqual(bad["status"], "INVALID")
        self.assertEqual(bad["models"], {"qwen32": "INVALID", "llama8": "GO"})


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        synthetic_worker()
    else:
        unittest.main()
