from tests._module_loader import load_module


def test_token_dataset():
    module = load_module("ch03_pretrain", "ch03/01_pretrain.py")
    dataset = module.TokenDataset([0, 1, 2, 3, 4], context_len=3)
    assert len(dataset) == 2
    x, y = dataset[0]
    assert x.tolist() == [0, 1, 2]
    assert y.tolist() == [1, 2, 3]


def test_sft_sample_preserves_existing_attribute_names():
    class FakeSFTTokenizer:
        def encode(self, text):
            return [3, 4, 5] if "<|endoftext|>" in text else [1, 2]

    module = load_module("ch03_sft", "ch03/03_sft.py")
    dataset = module.SFTDataset.__new__(module.SFTDataset)
    dataset.tokenizer = FakeSFTTokenizer()
    dataset.context_len = 4
    ids, labels = dataset._create_sample("Hi", "Yo")
    assert ids == [1, 2, 3, 4]
    assert labels == [-100, 3, 4, 5]
