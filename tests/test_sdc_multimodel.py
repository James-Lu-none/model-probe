"""CPU-only checks of exploratory SDC model selection. No weights or GPU."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import sdc_pilot  # noqa: E402
import sdc_reason as run  # noqa: E402
from sdc_reason_backend import pad_id  # noqa: E402


class Selection(unittest.TestCase):
    def test_default_is_preregistered_qwen32(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SDC_MODEL", None)
            spec = sdc_pilot.model()
        self.assertEqual((spec.model_id, spec.gpus), ("Qwen/Qwen2.5-Coder-32B-Instruct", 1))

    def test_exploratory_models_use_pinned_registry(self):
        expected = {"qwen7": 1, "qwen14": 1, "llama8": 1, "qwen72": 2, "llama70": 2, "qwen235": 8}
        for key, gpus in expected.items():
            with patch.dict(os.environ, {"SDC_MODEL": key}):
                spec = sdc_pilot.model()
                self.assertEqual(spec.gpus, gpus, key)
                self.assertEqual(spec.adapter, "huggingface")
                self.assertEqual(len(spec.revision), 40)
        for key in ("devstral24", "unknown"):
            with patch.dict(os.environ, {"SDC_MODEL": key}), self.assertRaises(ValueError):
                sdc_pilot.model()

    def test_identity_records_model(self):
        with patch.dict(os.environ, {"SDC_MODEL": "llama8"}):
            self.assertEqual(sdc_pilot.identity()["model"]["model_id"], "meta-llama/Llama-3.1-8B-Instruct")


class Seals(unittest.TestCase):
    def test_qwen32_keeps_pinned_seals(self):
        with patch.dict(os.environ, {"SDC_MODEL": "qwen32"}):
            self.assertIs(run.baseline_seals(Path("/nonexistent")), run.R0_SEALS)
            self.assertIs(run.seals_from({}), run.R0_SEALS)
            with self.assertRaises(ValueError):
                run.seals_from(dict(baseline_seals={}))

    def test_exploratory_seals_come_from_own_pilot(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"SDC_MODEL": "qwen7"}):
            root = Path(td)
            (root/"A0.sha256").write_text("aa\n")
            (root/"A.sha256").write_text("bb\n")
            self.assertEqual(run.baseline_seals(root), dict(A0="aa", A="bb"))
            self.assertEqual(run.seals_from(dict(baseline_seals=dict(A0="x", A="y"))), dict(A0="x", A="y"))
            with self.assertRaises(KeyError):
                run.seals_from({})

    def test_wrong_seal_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "R0 coverage|wrong"):
            run.old_answers([], [], dict(A0="x", A="y"))


class Padding(unittest.TestCase):
    def test_pad_falls_back_to_eos_only_when_missing(self):
        class Tok:
            pad_token_id, eos_token_id = None, 9
        self.assertEqual(pad_id(Tok()), 9)
        Tok.pad_token_id = 3
        self.assertEqual(pad_id(Tok()), 3)


if __name__ == "__main__":
    unittest.main()
