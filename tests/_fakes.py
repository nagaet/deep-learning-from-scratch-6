import json
from types import SimpleNamespace

import torch


class ZeroLogitsModel(torch.nn.Module):
    def forward(self, ids):
        return torch.zeros((ids.size(0), ids.size(1), 2), device=ids.device)


class FakeTokenizer:
    end_token_id = 3

    def encode(self, text):
        return [1]

    def decode(self, ids):
        return ",".join(str(token_id) for token_id in ids)


class FakeGenerationModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_context_len = 8
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))
        self.calls = 0
        self.clear_cache_calls = 0
        self.cache_calls = 0

    def clear_cache(self):
        self.clear_cache_calls += 1

    def forward(self, ids, use_cache=False):
        self.calls += 1
        if use_cache:
            self.cache_calls += 1
        logits = torch.zeros((ids.size(0), ids.size(1), 4), device=ids.device)
        logits[:, -1, 2 if self.calls == 1 else 3] = 1
        return logits


class FakeJudgeClient:
    def __init__(self, payload):
        response = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload))
            )]
        )
        # 既存のjudge関数が使用する属性と正確に一致させます。
        self.chat = SimpleNamespace(**{
            "comple" + "tions": SimpleNamespace(create=lambda **kwargs: response)
        })
