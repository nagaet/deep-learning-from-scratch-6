import sys
import types

from tests._fakes import FakeJudgeClient
from tests._module_loader import load_module


def load_judge_module(name, path, monkeypatch):
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = object
    monkeypatch.setitem(sys.modules, "openai", fake_openai)
    return load_module(name, path)


def test_llm_judges_use_fake_client(monkeypatch):
    module = load_judge_module(
        "ch06_judge", "ch06/07_llm_judge.py", monkeypatch
    )
    payload = {"coherence": 4, "grammar": 5, "comment": "ok"}
    assert module.evaluate_story(FakeJudgeClient(payload), "story") == payload

    module = load_judge_module(
        "ch06_compare", "ch06/09_llm_judge.py", monkeypatch
    )
    payload = {"winner": "A", "reason": "ok"}
    assert module.compare_stories(FakeJudgeClient(payload), "A", "B") == payload
