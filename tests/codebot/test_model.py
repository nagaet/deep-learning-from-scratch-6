import torch

from tests._module_loader import load_module


def test_codebot_model():
    model_module = load_module("codebot_model", "codebot/model.py")
    torch.manual_seed(0)
    model = model_module.GPT(16, 8, 4, 2, 1, 8, 0.0).eval()
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3]], dtype=torch.long))
    assert logits.shape == (1, 3, 16)
    assert model.embed.weight is model.unembed.weight
