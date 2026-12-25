import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "ch02/01_soft_dict.py",
    "ch02/02_attn_math.py",
    "ch02/03_attn_scaling.py",
    "ch02/06_attn_mask.py",
    "ch02/07_attn_value.py",
    "ch02/08_multi_head.py",
    "ch02/09_norm_gelu.py",
    "ch02/10_gpt2.py",
    "ch02/graph.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
