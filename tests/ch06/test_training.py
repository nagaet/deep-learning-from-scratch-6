import json

import numpy as np
import torch

from tests._fakes import ZeroLogitsModel
from tests._module_loader import load_module


def test_get_batch():
    module = load_module("ch06_pretrain", "ch06/05_pretrain.py")
    data = np.arange(20, dtype=np.uint16)
    x, y = module.get_batch(
        data, 3, 2, torch.device("cpu"), random=False, offset=0
    )
    assert x.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert y.tolist() == [[1, 2, 3], [4, 5, 6]]


def test_dpo_numerical_functions():
    module = load_module("ch06_dpo", "ch06/08_dpo.py")
    model = ZeroLogitsModel()
    ids = torch.tensor([[0, 1, 0]])
    mask = torch.tensor([[0, 1, 1]])
    logprobs = module.get_sequence_logprobs(model, ids, mask)
    torch.testing.assert_close(
        logprobs,
        torch.tensor([-2.0 * np.log(2.0)], dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    loss = module.compute_dpo_loss(model, model, ids, mask, ids, mask, beta=0.1)
    torch.testing.assert_close(
        loss,
        torch.tensor(np.log(2.0), dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_dpo_dataset_with_fake_tokenizer(tmp_path):
    class FakeT:
        def encode(self, text):
            return {"p": [1], "c": [2], "r": [3]}[text]

    module = load_module("ch06_dpo_dataset", "ch06/08_dpo.py")
    data_path = tmp_path / "dpo.json"
    data_path.write_text(json.dumps([{"prompt": "p", "chosen": "c", "rejected": "r"}]))
    dataset = module.DPODataset(str(data_path), FakeT(), context_len=4)

    assert len(dataset) == 1
    chosen_ids, chosen_mask, rejected_ids, rejected_mask = dataset[0]
    assert chosen_ids.tolist() == [1, 2, 0, 0]
    assert chosen_mask.tolist() == [0, 1, 0, 0]
    assert rejected_ids.tolist() == [1, 3, 0, 0]
    assert rejected_mask.tolist() == [0, 1, 0, 0]


def test_lr_schedule_functions():
    module = load_module("ch06_lr_graph", "ch06/lr_graph.py")
    t = np.array([0.0, 0.25, 0.5, 1.0])
    np.testing.assert_allclose(
        module.cosine_annealing(t, warmup_ratio=0.5, eta_min_ratio=0.1),
        [0.0, 0.5, 1.0, 0.1],
    )
    np.testing.assert_allclose(
        module.d2z(t, warmup_ratio=0.5), [0.0, 0.5, 1.0, 0.0]
    )
