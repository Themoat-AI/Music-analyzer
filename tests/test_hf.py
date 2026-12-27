"""Instrument detection must survive a visitor having no GPU quota."""
import numpy as np

from analyzer import hf


def test_falls_back_to_cpu_without_gpu_quota(monkeypatch):
    def refuse(clips):
        raise RuntimeError("quota exceeded")
    monkeypatch.setattr(hf, "ON_ZEROGPU", True)
    monkeypatch.setattr(hf, "_listen_on_gpu", refuse)
    monkeypatch.setattr(hf, "_listen", lambda clips: [[{"label": "Flute", "score": 0.6}] for _ in clips])
    inst, score = hf.detect_instrument(np.zeros(22050 * 12, np.float32))
    assert inst.name == "Flute" and 0.59 < score < 0.61


def test_no_model_at_all_returns_none(monkeypatch):
    def broken(clips):
        raise OSError("offline")
    monkeypatch.setattr(hf, "ON_ZEROGPU", False)
    monkeypatch.setattr(hf, "_listen", broken)
    assert hf.detect_instrument(np.zeros(22050 * 5, np.float32)) is None
