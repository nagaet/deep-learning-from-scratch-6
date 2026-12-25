import torch

from tests._module_loader import load_module


def test_norm_gelu_ffn_block_and_gpt():
    module = load_module("ch02_norm", "ch02/09_norm_gelu.py")
    torch.testing.assert_close(
        module.LayerNorm(2)(torch.tensor([[2.0, 2.0]])),
        torch.zeros(1, 2),
    )
    assert module.GELU()(torch.tensor([0.0])).item() == 0.0
    x = torch.zeros(1, 3, 4)
    assert module.FFN(4, hidden_dim=8, dropout_rate=0.0)(x).shape == (1, 3, 4)
    assert module.Block(4, 2, ff_dim=8, dropout_rate=0.0)(x).shape == (1, 3, 4)

    module = load_module("ch02_gpt", "ch02/10_gpt2.py")
    model = module.GPT(8, 4, 4, 2, 1, 8, 0.0).eval()
    with torch.no_grad():
        logits = model(torch.tensor([[0, 1, 2, 3]]))
    assert logits.shape == (1, 4, 8)
    assert torch.isfinite(logits).all()
