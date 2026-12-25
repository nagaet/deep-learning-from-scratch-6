import torch

from tests._fakes import FakeGenerationModel, FakeTokenizer
from tests._module_loader import load_module


def test_storybot_generate_clears_cache_and_decodes_text():
    module = load_module("storybot_utils", "storybot/utils.py")
    model = FakeGenerationModel()
    tokenizer = FakeTokenizer()
    result = module.generate(
        model, tokenizer, "x", max_new_tokens=2, temperature=0
    )
    assert result == "1,2"
    assert model.clear_cache_calls == 1
    assert model.calls == 2
    assert model.cache_calls == 2
    assert isinstance(module.get_device(), torch.device)
