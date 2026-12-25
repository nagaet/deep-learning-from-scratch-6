import pytest
import torch

from tests._module_loader import load_module


def test_rope_and_attention_shapes():
    module = load_module("ch05_rope", "ch05/01_rope.py")
    rope = module.RoPE(theta=10000, key_dim=2, max_context_len=4)
    x = torch.tensor([[[[1.0, 2.0]]]])
    assert torch.equal(rope(x), x)  # 位置ゼロではcos=1、sin=0です。
    attention = module.MultiHeadAttention(embed_dim=4, n_head=2, head_dim=2)
    assert attention(torch.zeros(1, 3, 4)).shape == (1, 3, 4)


@pytest.mark.parametrize("path", [
    "ch05/02_swiglu.py",
    "ch05/04_improved_gpt.py",
])
def test_silu_and_swiglu(path):
    module = load_module(path.replace("/", "_"), path)
    values = module.silu(torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(values, torch.tensor([0.0, 0.7310586]))
    assert module.SwiGLU(3, hidden_dim=5)(torch.zeros(2, 3)).shape == (2, 3)
    assert module.SwiGLU(3).W.out_features == 8


def test_rmsnorm():
    module = load_module("ch05_rmsnorm", "ch05/03_rmsnorm.py")
    norm = module.RMSNorm(2)
    torch.testing.assert_close(
        norm(torch.tensor([[1.0, -1.0]])),
        torch.tensor([[0.999995, -0.999995]]),
        rtol=0,
        atol=1e-6,
    )
    assert norm(torch.zeros(1, 2)).tolist() == [[0.0, 0.0]]


def test_improved_gpt_logits():
    module = load_module("ch05_improved", "ch05/04_improved_gpt.py")
    model = module.GPT(11, 8, 4, 2, 1, 8).eval()
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3, 4]]))
    assert logits.shape == (1, 4, 11)
    assert torch.isfinite(logits).all()
