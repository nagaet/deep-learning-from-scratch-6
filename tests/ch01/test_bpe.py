from tests._module_loader import load_module


def test_bpe_helpers_and_tokenizers():
    train = load_module("ch01_bpe_train", "ch01/03_bpe_train.py")
    assert dict(train.count_pairs([1, 2, 3, 1, 2])) == {
        (1, 2): 2, (2, 3): 1, (3, 1): 1,
    }
    assert train.merge([1, 2, 3, 1, 2], (1, 2), 4) == [4, 3, 4]
    assert train.train_bpe("aa", vocab_size=257) == {(97, 97): 256}

    basic = load_module("ch01_bpe_basic", "ch01/04_bpe_tokenizer.py")
    tokenizer = basic.BPETokenizer({(72, 101): 259})
    assert tokenizer.encode("Hello") == [259, 108, 108, 111]
    assert tokenizer.decode(tokenizer.encode("Hello")) == "Hello"

    special = load_module("ch01_special", "ch01/05_special_token.py")
    tokenizer = special.BPETokenizer({})
    assert tokenizer.encode("A" + tokenizer.end_token) == [65, 256]
    assert tokenizer.decode([65, 256]) == "A" + tokenizer.end_token
    assert special.train_bpe("aa", vocab_size=258) == {(97, 97): 256}

    pretokenized = load_module("ch01_pretokenized", "ch01/06_pretokenize.py")
    assert pretokenized.pretokenize("hello world") == ["hello", " world"]
    tokenizer = pretokenized.BPETokenizer({})
    assert tokenizer.encode("A" + tokenizer.end_token) == [65, 256]
    assert tokenizer.decode([65, 256]) == "A" + tokenizer.end_token
    assert pretokenized.train_bpe("aa", vocab_size=258) == {(97, 97): 256}
