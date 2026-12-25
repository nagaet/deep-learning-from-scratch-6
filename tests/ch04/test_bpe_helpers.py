import pytest

from tests._module_loader import load_module


@pytest.mark.parametrize("path", [
    "ch04/01_bpe_optimize.py",
    "ch04/02_bpe_cache.py",
])
def test_bpe_helpers_and_tiny_training(path):
    module = load_module(path.replace("/", "_"), path)
    assert list(module.pretokenize("Hello world")) == ["Hello", " world"]
    assert dict(module.count_pairs([1, 2, 1], weight=2)) == {
        (1, 2): 2, (2, 1): 2,
    }
    assert module.merge([1, 2, 1, 2], (1, 2), 256) == [256, 256]
    assert module.train_bpe("aa", vocab_size=258) == {(97, 97): 256}


@pytest.mark.parametrize("path", [
    "ch04/03_bpe_chunk.py",
    "ch04/04_bpe_parallel.py",
])
def test_chunk_boundaries(path, tmp_path):
    module = load_module(path.replace("/", "_"), path)
    sample = tmp_path / "sample.txt"
    sample.write_bytes(b"a" * 20 + b"<|endoftext|>" + b"b" * 2)
    assert module.find_chunk_boundaries(str(sample), num_chunks=2) == [0, 20, 35]
    assert list(module.pretokenize("Hello world")) == ["Hello", " world"]
