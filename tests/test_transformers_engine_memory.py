from types import SimpleNamespace

import torch

from model_providers.transformers_engine import TransformersEngine


def create_engine():
    engine = TransformersEngine.__new__(TransformersEngine)
    engine.model = object()
    engine.tokenizer = object()
    return engine


def test_unload_releases_mps_cache_independently(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.backends,
        "mps",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(empty_cache=lambda: calls.append("mps")),
        raising=False,
    )

    create_engine().unload()

    assert calls == ["mps"]


def test_unload_preserves_cuda_cache_cleanup(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: calls.append("cuda"),
    )
    monkeypatch.setattr(
        torch.backends,
        "mps",
        SimpleNamespace(is_available=lambda: False),
        raising=False,
    )

    create_engine().unload()

    assert calls == ["cuda"]
