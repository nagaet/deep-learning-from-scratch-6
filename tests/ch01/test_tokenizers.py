from tests._module_loader import load_module


def test_char_and_byte_tokenizers():
    char = load_module("ch01_char", "ch01/01_char_tokenizer.py")
    assert char.CharTokenizer().encode("A😁") == [65, 128513]
    assert char.CharTokenizer().decode([65, 128513]) == "A😁"

    byte = load_module("ch01_byte", "ch01/02_byte_tokenizer.py")
    tokenizer = byte.ByteTokenizer()
    assert tokenizer.encode("Aあ") == [65, 227, 129, 130]
    assert tokenizer.decode([65, 227, 129, 130]) == "Aあ"
