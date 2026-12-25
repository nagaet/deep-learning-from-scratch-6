from tests._module_loader import load_module


def test_codebot_tokenizer():
    module = load_module("codebot_tokenizer", "codebot/tokenizer.py")
    tokenizer = module.BPETokenizer({(97, 98): 256})
    assert tokenizer.end_token_id == 257
    assert tokenizer.vocab_size == 258
    assert tokenizer.encode("ab") == [256]
    assert tokenizer.decode([256]) == "ab"
    assert tokenizer.encode("ab<|endoftext|>") == [256, 257]
    assert tokenizer.decode([256, 257]) == "ab<|endoftext|>"
    assert module.pretokenize("Hi 123!") == ["Hi", " 123", "!"]
    assert dict(module.count_pairs([97, 98, 97])) == {(97, 98): 1, (98, 97): 1}
    assert module.merge([97, 98, 97, 98], (97, 98), 256) == [256, 256]
    assert module.train_bpe("ab", vocab_size=258) == {(97, 98): 256}
