import torch

from tests._fakes import FakeGenerationModel, FakeTokenizer
from tests._module_loader import load_module


def test_codebot_generation():
    utils = load_module("codebot_utils", "codebot/utils.py")
    fake_model = FakeGenerationModel()
    fake_tokenizer = FakeTokenizer()
    result = utils.generate(
        fake_model, fake_tokenizer, "x", max_new_tokens=2, temperature=0
    )
    assert result == "1,2"
    assert fake_model.calls == 2
    assert isinstance(utils.get_device(), torch.device)
