import subprocess

from services.tts_regression_version import build_version, git_sha


def test_git_sha_prefers_the_configured_override(monkeypatch):
    monkeypatch.setenv("TTS_REGRESSION_GIT_SHA", "  deadbeefcafe  ")

    assert git_sha() == "deadbeefcafe"


def test_git_sha_falls_back_when_git_is_unavailable(monkeypatch):
    monkeypatch.delenv("TTS_REGRESSION_GIT_SHA", raising=False)

    def fail(*args, **kwargs):
        raise OSError("git is unavailable")

    monkeypatch.setattr(subprocess, "run", fail)

    assert git_sha() == "unknown"


def test_build_version_is_stable_and_tracks_the_snapshot(monkeypatch):
    monkeypatch.setenv("TTS_REGRESSION_GIT_SHA", "abc123")

    first = build_version({"sentences": ["a"]})
    second = build_version({"sentences": ["a"]})
    changed = build_version({"sentences": ["b"]})

    assert first == second
    assert first["version"].startswith("abc123-")
    assert first["config"]["sentences"] == ["a"]
    assert changed["version"] != first["version"]
