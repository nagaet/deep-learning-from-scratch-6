import torch

from tests._module_loader import load_module


def test_soft_dictionary_and_attention():
    soft = load_module("ch02_soft", "ch02/01_soft_dict.py")
    result, weights = soft.soft_dictionary((0, 0), {(0, 0): 10, (1, 1): 20})
    assert result == 15.0
    assert weights.tolist() == [0.5, 0.5]

    module = load_module("ch02_attention", "ch02/02_attn_math.py")
    Q = torch.tensor([[0.0, 0.0]])
    K = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    V = torch.tensor([[10.0], [20.0]])
    output, weights = module.attention(Q, K, V)
    assert output.tolist() == [[15.0]]
    assert weights.tolist() == [[0.5, 0.5]]


def test_causal_attention_modules():
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    expected = [[[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]]
    for path in ["ch02/06_attn_mask.py", "ch02/07_attn_value.py"]:
        module = load_module(path.replace("/", "_"), path)
        model = module.Attention(embed_dim=2, key_dim=2).eval()
        with torch.no_grad():
            model.W_q.weight.zero_()
            model.W_k.weight.zero_()
            model.W_v.weight.copy_(torch.eye(2))
            if hasattr(model, "W_o"):
                model.W_o.weight.copy_(torch.eye(2))
            assert model(x).tolist() == expected

    module = load_module("ch02_multi_head", "ch02/08_multi_head.py")
    model = module.MultiHeadAttention(2, 1, 2, dropout_rate=0.0).eval()
    with torch.no_grad():
        model.W_q.weight.zero_()
        model.W_k.weight.zero_()
        model.W_v.weight.copy_(torch.eye(2))
        model.W_o.weight.copy_(torch.eye(2))
        assert model(x).tolist() == expected
