import pytest

from tests._module_loader import load_module


@pytest.mark.parametrize("path", [
    "ch04/06_encode_optimize.py",
    "ch04/07_encode_parallel.py",
])
def test_optimized_tokenizer(path):
    module = load_module(path.replace("/", "_"), path)
    tokenizer = module.BPETokenizer({(97, 98): 256})
    assert tokenizer.end_token_id == 257
    assert tokenizer.encode("ab") == [256]
    assert tokenizer.decode([256]) == "ab"
    assert tokenizer.encode("ab<|endoftext|>") == [256, 257]
    assert tokenizer.decode([256, 257]) == "ab<|endoftext|>"
