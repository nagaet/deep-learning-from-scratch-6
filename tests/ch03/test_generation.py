from tests._fakes import FakeGenerationModel, FakeTokenizer
from tests._module_loader import load_module


def test_generate_returns_text_and_stops_at_end_token():
    module = load_module("ch03_generate", "ch03/02_generate.py")
    model = FakeGenerationModel()
    tokenizer = FakeTokenizer()
    result = module.generate(model, tokenizer, "x", max_new_tokens=2, temperature=0)
    assert result == "1,2"
    assert model.calls == 2
