import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "ch05/01_rope.py",
    "ch05/02_swiglu.py",
    "ch05/03_rmsnorm.py",
    "ch05/04_improved_gpt.py",
    "ch05/05_kvcache.py",
    "ch05/graph.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
