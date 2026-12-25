import torch

from tests._module_loader import load_module


def test_storybot_model():
    model_module = load_module("storybot_model", "storybot/model.py")
    torch.manual_seed(0)
    model = model_module.GPT(16, 8, 4, 2, 1, 8).eval()
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3]], dtype=torch.long), use_cache=False)
    assert logits.shape == (1, 3, 16)


def test_storybot_kv_cache_lifecycle():
    module = load_module("storybot_model_cache", "storybot/model.py")
    model = module.GPT(16, 8, 4, 2, 1, 8).eval()
    attention = model.blocks[0].attn
    with torch.no_grad():
        model(torch.tensor([[1, 2]]), use_cache=True)
        assert attention.k_cache.shape == (1, 2, 2, 2)
        assert attention.cache_offset == 2
        model(torch.tensor([[3]]), use_cache=True)
        assert attention.k_cache.shape == (1, 2, 3, 2)
        assert attention.cache_offset == 3
    model.clear_cache()
    assert attention.k_cache is None
    assert attention.v_cache is None
    assert attention.cache_offset == 0
