import torch

from tests._module_loader import load_module


def test_optimizers_and_learning_rate():
    module = load_module("ch06_optimizers", "ch06/02_adamw.py")
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    parameter.grad = torch.tensor([1.0])
    optimizer = module.SGD([parameter], lr=0.1)
    optimizer.step()
    torch.testing.assert_close(parameter, torch.tensor([0.9]), rtol=0, atol=1e-6)

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    parameter.grad = torch.tensor([1.0])
    optimizer = module.AdamW(
        [parameter], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
    )
    optimizer.step()
    torch.testing.assert_close(parameter, torch.tensor([0.9]), rtol=0, atol=1e-6)

    for path in ["ch06/03_lr_scheduler.py", "ch06/05_pretrain.py"]:
        module = load_module(path.replace("/", "_"), path)
        assert [module.get_lr(i, 1.0, 2, 10) for i in [0, 1, 5, 10]] == [
            0.0, 0.5, 0.625, 0.0,
        ]
