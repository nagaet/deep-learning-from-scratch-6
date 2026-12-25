from tests._module_loader import load_module


def test_storybot_tokenizer():
    tokenizer_module = load_module("storybot_tokenizer", "storybot/tokenizer.py")
    tokenizer = tokenizer_module.BPETokenizer({(97, 98): 256})
    assert tokenizer.encode("ab<|endoftext|>") == [256, 257]
    assert tokenizer.decode([256, 257]) == "ab<|endoftext|>"
    assert list(tokenizer_module.pretokenize("Hello world")) == ["Hello", " world"]
