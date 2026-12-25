import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "ch06/02_adamw.py",
    "ch06/03_lr_scheduler.py",
    "ch06/04_mixed_precision.py",
    "ch06/05_pretrain.py",
    "ch06/06_generate.py",
    "ch06/07_llm_judge.py",
    "ch06/08_dpo.py",
    "ch06/09_llm_judge.py",
    "ch06/lr_graph.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
