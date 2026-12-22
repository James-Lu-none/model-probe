import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from truth_table_diagnostic import ORDER, evaluate, parse_output, setup_model, summarize


def test_parse_accepts_only_eight_output_bits():
    assert ORDER == ('000', '001', '010', '011', '100', '101', '110', '111')
    assert parse_output('01100110\n') == ('01100110', 'strict')
    assert parse_output('0, 1, 1, 0, 0, 1, 1, 0') == ('01100110', 'separated')
    assert parse_output('result: 01100110') == (None, 'invalid')
    assert parse_output('0110011') == (None, 'invalid')


def test_inexact_table_can_still_yield_correct_dependence():
    common = dict(block_id='block', split='test', family='T7', slot_map={'u': 'x', 'v': 'y', 'w': 'z'})
    a = dict(common, program_id='a', variant='A', truth_table='01100110', F='011', N='100')
    b = dict(common, program_id='b', variant='B', truth_table='01011010', F='101', N='010')
    direct = {(r['program_id'], task, name): (int(r[field][i]), 1)
              for r in (a, b) for task, field in (('QF', 'F'), ('QN', 'N'))
              for i, name in enumerate(('x', 'y'))}
    one = evaluate(a, '10011001', [], direct)  # Complement changes all outputs but preserves dependence.
    two = evaluate(b, '01011010', [], direct)
    assert one['exact'] is False and one['correct_bits'] == 0
    summary = summarize([one, two])
    assert summary['exact_tables'] == 1 and summary['inexact_tables_with_correct_f_vector'] == 1
    assert summary['table_f_ba'] == summary['table_n_ba'] == 1
    assert summary['direct_f_ba'] == summary['direct_n_ba'] == .5
    assert summary['table_policy_blocks_all4'] == 1 and summary['direct_policy_blocks_all4'] == 0
    invalid = summarize([one, evaluate(b, 'not a table', [], direct)])
    assert invalid['table_f_ba'] == .5 and invalid['table_f_ba_valid_only'] == 1


def test_alternate_model_keeps_precision_and_parent_config(tmp_path, monkeypatch):
    parent, output = tmp_path / 'parent', tmp_path / 'new'
    parent.mkdir()
    output.mkdir()
    original = {'model': {'id': 'original', 'revision': 'a' * 40, 'device': 'cuda', 'dtype': 'bfloat16'}}
    path = parent / 'config.yaml'
    path.write_text(yaml.safe_dump(original))
    calls = []
    monkeypatch.setattr('truth_table_diagnostic.subprocess.run', lambda args, check: calls.append((args, check)))
    model_dir = setup_model(parent, output, 'alternate', 'b' * 40)
    new = yaml.safe_load((model_dir / 'config.yaml').read_text())
    assert yaml.safe_load(path.read_text()) == original
    assert new['model'] == dict(original['model'], id='alternate', revision='b' * 40)
    assert calls[0][0][-1] == str(model_dir) and calls[0][1] is True
