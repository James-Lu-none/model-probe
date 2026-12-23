import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from truth_cell_scores import ORDER, reduce_cells, score_candidates


class ToyModel(torch.nn.Module):
    device = torch.device('cpu')
    config = SimpleNamespace(max_position_embeddings=32)

    def forward(self, input_ids, use_cache, logits_to_keep):
        assert not use_cache
        logits = torch.nn.functional.one_hot(input_ids, num_classes=4).float() * 4
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


def test_cell_scores_follow_conditional_probabilities_and_keep_all_candidates():
    model = ToyModel()
    prompts = [([0, 1], {'0': [0], '1': [1]}), ([0, 1], {'0': [1, 0], '1': [1, 1]}),
               ([1, 0], {'0': [0], '1': [1]})]
    batch = score_candidates(model, prompts, 8)
    assert batch == score_candidates(model, prompts, 1)
    favored = float(torch.log_softmax(torch.tensor([0., 4., 0., 0.]), dim=0)[1])
    assert batch[0] == pytest.approx({'0': favored - 4, '1': favored})
    assert batch[1] == pytest.approx({'0': 2 * favored - 4, '1': 2 * favored})
    assert batch[2] == pytest.approx({'0': favored, '1': favored - 4})


def test_tie_preserves_other_cell_credit_but_leaves_table_unresolved():
    row = dict(program_id='a', block_id='block', split='test', family='T7', variant='A',
               slot_map={'u': 'x', 'v': 'y', 'w': 'z'}, truth_table='01100110', F='011', N='100')
    direct = {('a', task, name): (int(row[field][i]), 1)
              for task, field in (('QF', 'F'), ('QN', 'N')) for i, name in enumerate(('x', 'y'))}
    cells = [{'input': inp, 'prediction': bit} for inp, bit in zip(ORDER, row['truth_table'])]
    assert reduce_cells(row, cells, direct)['predicted_f'] == '011'
    cells[1]['prediction'] = None
    scored = reduce_cells(row, cells, direct)
    assert scored['correct_bits'] == 7
    assert scored['format'] == 'tied' and scored['predicted_f'] is None
    assert all(q['predicted_f'] is None for q in scored['queries'])
