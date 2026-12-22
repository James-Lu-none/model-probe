import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from programs import (FAMILIES, functional_deps, generate, run_program, structural_deps,  # noqa: E402
                      substitute_names, truth_table)
from build_data import check_gates  # noqa: E402

EX_A = "def f(x, y, z):\n    r = x if x == y else y\n    return r ^ z\n"
EX_B = "def f(x, y, z):\n    r = x if x != y else y\n    return r ^ z\n"


def test_section3_example():
    assert truth_table(EX_A) == "01100110"
    assert truth_table(EX_B) == "01011010"
    assert structural_deps(EX_A) == "111" and structural_deps(EX_B) == "111"
    assert functional_deps("01100110")[0] == "011"
    assert functional_deps("01011010")[0] == "101"


def test_witness_and_exhaustive():
    F, w = functional_deps("01100110")
    assert w["x"] is None and w["y"] is not None
    a, b = w["y"]
    tt = "01100110"
    assert tt[int(a, 2)] != tt[int(b, 2)]


def test_signature_is_not_a_path():
    src = "def f(x, y, z):\n    r = y\n    return r ^ z\n"
    assert structural_deps(src) == "011"


def test_ifexp_keeps_condition_and_both_branches():
    src = "def f(x, y, z):\n    r = y if x else y\n    return r\n"
    assert structural_deps(src) == "110"
    assert functional_deps(truth_table(src))[0] == "010"


def test_no_constant_folding():
    src = "def f(x, y, z):\n    r = (x ^ y) ^ x\n    return r & z\n"
    assert structural_deps(src) == "111"
    assert functional_deps(truth_table(src))[0] == "011"


def test_python_int_semantics():
    src = "def f(x, y, z):\n    r = (x + y) - x\n    return r | z\n"
    assert run_program(src, (1, 1, 0)) == 1


def test_whitelist_rejects():
    with pytest.raises(Exception):
        run_program("def f(x, y, z):\n    import os\n    return 0\n", (0, 0, 0))
    with pytest.raises(Exception):
        run_program("def f(x, y, z):\n    r = x * y\n    return r\n", (0, 0, 0))


def test_substitution_keeps_parentheses():
    assert substitute_names("(u ^ v) ^ u", {"u": "z", "v": "x"}) == "(z ^ x) ^ z"
    assert substitute_names("v if (u ^ v) else v", {"u": "y", "v": "x"}) == "x if (y ^ x) else x"


def test_templates_reduce_as_specified():
    for fam, (_, a, b) in FAMILIES.items():
        for uu in (0, 1):
            for vv in (0, 1):
                env = {"u": uu, "v": vv}
                assert eval(a, {}, env) == vv, fam
                assert eval(b, {}, env) == uu, fam


def test_full_dataset_gates():
    rows = generate()
    fails, audit = check_gates(rows)
    assert not fails, fails
    assert audit["truth_tables"]["distinct_total"] == 18
    assert len(rows) == 1152
