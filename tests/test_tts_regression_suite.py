from services.tts_regression_suite import TTSRegressionSuite


def test_regression_suite_runs_fixed_sentences():
    suite = TTSRegressionSuite(sentences=["Hello world."])

    run = suite.run(lambda sentence: b"\x00\x00" * 240)

    assert len(run["results"]) == 1
    assert run["results"][0]["sentence"] == "Hello world."
    assert run["summary"]["passed"] == 1


def test_regression_suite_compares_current_against_previous():
    suite = TTSRegressionSuite(sentences=["Hello world."])
    first = suite.run(lambda sentence: b"\x00\x00" * 240)
    second = suite.run(lambda sentence: b"\x00\x00" * 240)

    comparison = suite.compare(second, first)

    assert comparison["compared"] is True
    assert comparison["changed"] == 0
    assert comparison["sentences"] == ["Hello world."]


def test_regression_suite_detects_failed_sentences(monkeypatch):
    monkeypatch.setenv("TTS_REGRESSION_GIT_SHA", "abc123")
    suite = TTSRegressionSuite(sentences=["Hello world."])
    first = suite.run(lambda sentence: b"\x00\x00" * 240)
    changed = suite.record(
        [{"sentence": "Hello world.", "status": "failed", "duration_seconds": 1.0}]
    )

    comparison = suite.compare(changed, first)

    assert changed["summary"]["failed"] == 1
    assert comparison["changed"] == 1
    assert comparison["deltas"][0]["status_changed"] is True


def test_regression_versions_are_stable_and_not_random(monkeypatch):
    monkeypatch.setenv("TTS_REGRESSION_GIT_SHA", "deadbeef")
    suite = TTSRegressionSuite(sentences=["Hello world."])

    first = suite.run(lambda sentence: b"\x00\x00" * 240)
    second = suite.run(lambda sentence: b"\x00\x00" * 240)

    assert first["version"] == second["version"]
    assert first["version"].startswith("deadbeef-")
    assert first["git_sha"] == "deadbeef"


def test_regression_records_persist_and_history_is_newest_first(monkeypatch):
    class _Repository:
        def __init__(self):
            self.saved = []

        def save(self, record):
            self.saved.append(record)

        def history(self, limit=30):
            return list(reversed(self.saved[-limit:]))

        def latest(self):
            return self.saved[-1] if self.saved else None

    monkeypatch.setenv("TTS_REGRESSION_GIT_SHA", "abc123")
    repository = _Repository()
    suite = TTSRegressionSuite(sentences=["Hello world."], repository=repository)

    first = suite.run(lambda sentence: b"\x00\x00" * 240)
    second = suite.run(lambda sentence: b"\x00\x00" * 240)

    assert repository.saved == [first, second]
    assert suite.history() == [second, first]
    assert suite.previous(second) == first
