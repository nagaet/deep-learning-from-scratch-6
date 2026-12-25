import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "storybot/model.py",
    "storybot/tokenizer.py",
    "storybot/utils.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
