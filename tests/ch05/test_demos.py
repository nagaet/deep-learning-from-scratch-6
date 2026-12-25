import runpy
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def test_graph_demo_requests_png_without_writing(monkeypatch, tmp_path):
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: calls.append((args, kwargs)))
    runpy.run_path(str(ROOT / "ch05/graph.py"), run_name="__main__")

    assert calls == [(('activation_comparison.png',), {"format": "png", "bbox_inches": "tight"})]
    assert not list(tmp_path.glob("*.png"))
