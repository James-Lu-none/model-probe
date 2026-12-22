import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import (LOCK_INPUTS, code_hashes, initialize, lock_inputs, require_smoke,
                        require_test_lock)


def test_run_settings_are_immutable(tmp_path):
    run = tmp_path / "fresh"
    assert initialize(run, device="cuda", dtype="bfloat16", threads=4)["model"]["device"] == "cuda"
    assert initialize(run)["model"]["dtype"] == "bfloat16"
    with pytest.raises(ValueError, match="immutable"):
        initialize(run, device="cpu")


def test_test_lock_rejects_modified_input(tmp_path):
    with pytest.raises(ValueError, match="until dev selection"):
        require_test_lock(tmp_path)
    for name in LOCK_INPUTS:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(name)
    lock = {"hashes": lock_inputs(tmp_path), "code_sha256": code_hashes()}
    (tmp_path / "locked_config.yaml").write_text(yaml.safe_dump(lock))
    assert require_test_lock(tmp_path) == lock
    (tmp_path / "features/hidden_train_ids.json").write_text("different mapping")
    with pytest.raises(ValueError, match="does not match"):
        require_test_lock(tmp_path)


def test_smoke_must_pass_for_the_same_run(tmp_path):
    report = tmp_path / "smoke_report.json"
    report.write_text(json.dumps({"identity": "actual", "passed": False}))
    with pytest.raises(ValueError, match="no passing smoke report"):
        require_smoke(tmp_path, "actual")
    report.write_text(json.dumps({"identity": "actual", "passed": True}))
    with pytest.raises(ValueError, match="no passing smoke report"):
        require_smoke(tmp_path, "other")
    assert require_smoke(tmp_path, "actual")["passed"]
