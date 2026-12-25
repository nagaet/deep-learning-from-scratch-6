import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "ch01/01_char_tokenizer.py",
    "ch01/02_byte_tokenizer.py",
    "ch01/03_bpe_train.py",
    "ch01/04_bpe_tokenizer.py",
    "ch01/05_special_token.py",
    "ch01/06_pretokenize.py",
    "ch01/07_tiny_codes.py",
    "ch01/08_eval.py",
    "ch01/09_bpe_encode.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
