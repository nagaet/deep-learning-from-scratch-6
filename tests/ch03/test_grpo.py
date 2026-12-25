import torch

from tests._fakes import ZeroLogitsModel
from tests._module_loader import load_module


def test_grpo_dataset_reward_and_loss():
    module = load_module("ch03_grpo", "ch03/09_grpo.py")
    dataset = module.GRPODataset(None)
    assert len(dataset) == 81
    assert dataset[0][1] == 2
    assert module.calculate_reward(3, "answer: 3") == 1.0
    assert module.calculate_reward(3, "answer: 4") == 0.0
    assert module.calculate_reward(3, "no number") == 0.0

    model = ZeroLogitsModel()
    ids = torch.tensor([[0, 1, 0]])
    mask = torch.tensor([[0, 1, 1]])
    assert module.compute_probs(model, ids).tolist() == [[0.5, 0.5]]
    loss = module.grpo_loss(model, model, ids, mask, torch.tensor([1.0]))
    torch.testing.assert_close(loss, torch.tensor(-2.0), rtol=0, atol=1e-6)
