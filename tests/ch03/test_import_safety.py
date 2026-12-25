import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "ch03/01_pretrain.py",
    "ch03/02_generate.py",
    "ch03/03_alpaca.py",
    "ch03/03_sft.py",
    "ch03/04_chat.py",
    "ch03/09_grpo.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
