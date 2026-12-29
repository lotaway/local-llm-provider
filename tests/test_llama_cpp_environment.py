import sys

from model_providers.llama_cpp_engine import LlamaCppEngine


def test_local_environment_excludes_rocm_override_on_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.0")

    env = LlamaCppEngine._local_process_environment()

    assert "HSA_OVERRIDE_GFX_VERSION" not in env


def test_local_environment_preserves_rocm_override_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "11.0.1")

    env = LlamaCppEngine._local_process_environment()

    assert env["HSA_OVERRIDE_GFX_VERSION"] == "11.0.1"


def test_local_environment_keeps_existing_linux_default(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)

    env = LlamaCppEngine._local_process_environment()

    assert env["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"
