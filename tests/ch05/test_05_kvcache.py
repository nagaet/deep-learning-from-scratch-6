import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch


MODULE_PATH = Path(__file__).resolve().parents[2] / "ch05" / "05_kvcache.py"


@pytest.fixture(scope="module")
def kvcache_module():
    spec = importlib.util.spec_from_file_location("kvcache_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tiny_model(kvcache_module):
    torch.manual_seed(0)
    return kvcache_module.GPT(
        vocab_size=32,
        max_context_len=16,
        embed_dim=16,
        n_head=2,
        n_layer=1,
        ff_dim=32,
    )


def test_import_does_not_run_generation_demo():
    # 生成デモが実行されると time.time() を呼ぶため、import 中に例外を起こして検出します。
    script = f"""
import importlib.util
import time
import torch

def fail_if_demo_runs():
    raise RuntimeError("generation demo ran during import")

time.time = fail_if_demo_runs
spec = importlib.util.spec_from_file_location("kvcache_under_test", {str(MODULE_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_generate_with_cache_matches_without_cache(kvcache_module, tiny_model):
    start_ids = torch.tensor([[1, 2, 3]])

    tiny_model.clear_cache()
    expected = kvcache_module.generate_without_cache(
        tiny_model, start_ids, max_new_tokens=3
    )

    tiny_model.clear_cache()
    actual = kvcache_module.generate_with_cache(
        tiny_model, start_ids, max_new_tokens=3
    )

    assert torch.equal(actual, expected)


def test_cache_appends_tokens_and_clear_resets(tiny_model):
    attn = tiny_model.blocks[0].attn

    attn(torch.randn(1, 2, 16), use_cache=True)
    assert attn.k_cache.shape == (1, 2, 2, 8)
    assert attn.v_cache.shape == (1, 2, 2, 8)
    assert attn.cache_offset == 2

    attn(torch.randn(1, 1, 16), use_cache=True)
    assert attn.k_cache.shape == (1, 2, 3, 8)
    assert attn.v_cache.shape == (1, 2, 3, 8)
    assert attn.cache_offset == 3

    tiny_model.clear_cache()
    assert attn.k_cache is None
    assert attn.v_cache is None
    assert attn.cache_offset == 0
