import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[2]


def test_mixed_precision_demo_uses_small_tensors(monkeypatch, capsys):
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: torch.ones(2, 2))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runpy.run_path(str(ROOT / "ch06/04_mixed_precision.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "FP16" in output
    assert "BF16" in output
    assert "torch.bfloat16" in output
    assert "torch.float32" in output


def test_lr_graph_demo_requests_png_without_writing(monkeypatch, tmp_path):
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: calls.append((args, kwargs)))
    runpy.run_path(str(ROOT / "ch06/lr_graph.py"), run_name="__main__")

    assert calls == [(('lr_schedule.png',), {"format": "png", "bbox_inches": "tight"})]
    assert not list(tmp_path.glob("*.png"))
