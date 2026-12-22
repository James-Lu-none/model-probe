import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from behavior_metrics import paired
from features import structural_features, structural_names
from model_run import full_forward_logprobs
from report import encoding_checks


def test_mapping_alignment_and_ties():
    metadata = dict(block_id="pair", family="T7", split="test", variant="A", task="QN", queried_input="x", slot="u", gold=1)
    data = pd.DataFrame([dict(metadata, program_id=pid, answer_mapping=mapping, margin_AminusB=margin)
                         for pid, mapping, margin in [("a", "AyesBno", 2.0), ("b", "AyesBno", 0.0),
                                                       ("b", "ByesAno", 0.0), ("a", "ByesAno", -4.0)]])
    result = paired(data)
    assert result.score.tolist() == [3.0, 0.0]
    assert result.pred_yes.tolist() == [1, -1]
    assert result.enc_agree.tolist() == [1, 0]
    assert result.correct.tolist() == [1, 0]
    with pytest.raises(ValueError, match="exactly one"):
        paired(pd.concat([data, data.iloc[[0]]]))


def test_failed_mapping_cannot_pass_encoding_checks():
    metrics = {f"{task}_{name}": .75 for task in ("QS_struct", "QF_main", "QN_main")
               for name in ("BA_enc1", "BA_enc2", "enc_agree")}
    settings = {"min_balanced_accuracy": .5, "min_semantic_agreement": .6}
    data = pd.DataFrame([dict(metrics, family="T7"), dict(metrics, family="T8", QN_main_BA_enc2=.49)])
    checks = encoding_checks(data, settings)
    assert len(checks) == 6
    assert [key for key, passed in checks.items() if not passed] == ["T8/QN_main"]


def test_multi_token_probability_is_conditioned_on_previous_token():
    class ToyModel:
        device = torch.device("cpu")

        def __call__(self, input_ids, use_cache):
            logits = torch.nn.functional.one_hot(input_ids, num_classes=4).float() * 4
            return SimpleNamespace(logits=logits)

    prompt = {"ids": [0, 1], "cand_ids": {"A": [1, 1], "B": [2, 1]}}
    scores = full_forward_logprobs(None, ToyModel(), prompt)
    favored = torch.log_softmax(torch.tensor([0., 4., 0., 0.]), 0)[1].item()
    assert scores["A"] == pytest.approx(2 * favored)
    assert scores["B"] == pytest.approx(2 * (favored - 4))


def test_each_operator_is_counted_once():
    code = "def f(x, y, z):\n    r = x if x == y else y\n    return r ^ z\n"
    values = dict(zip(structural_names(), structural_features(code)))
    assert values["op_Eq"] == values["op_BitXor"] == 1
