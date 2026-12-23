import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sharded_truth_model import check_placement


def test_placement_uses_both_gpu_indexes():
    check_placement({'embed': 0, 'head': 'cuda:1'}, 2)
    with pytest.raises(ValueError, match='Expected GPUs'):
        check_placement({'embed': 0, 'head': 0}, 2)


@pytest.mark.parametrize('offload', ['cpu', 'disk', 'meta'])
def test_placement_rejects_non_gpu_offloading(offload):
    with pytest.raises(ValueError, match='GPU-only'):
        check_placement({'layer1': 0, 'layer2': 1, 'head': offload}, 2)
