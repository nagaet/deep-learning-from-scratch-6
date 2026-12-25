import pytest

from tests._import_probe import run_import_probe


@pytest.mark.parametrize("relative_path", [
    "ch04/01_bpe_optimize.py",
    "ch04/02_bpe_cache.py",
    "ch04/03_bpe_chunk.py",
    "ch04/04_bpe_parallel.py",
    "ch04/06_encode_optimize.py",
    "ch04/07_encode_parallel.py",
])
def test_import_does_not_run_demo(relative_path):
    run_import_probe(relative_path)
