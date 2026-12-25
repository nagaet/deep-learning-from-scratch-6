from tests._module_loader import load_module


def test_chat_prompt():
    module = load_module("ch03_chat", "ch03/04_chat.py")
    assert module.format_prompt("Hi") == "### Instruction:\nHi\n\n### Response:\n"
