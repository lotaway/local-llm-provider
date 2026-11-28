import io
import time
import wave
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from constants import TTS_AUDIO_SAMPLE_RATE
from services.tts_regression_version import build_version

DEFAULT_TEST_SENTENCES = [
    "Hello world.",
    "The quick brown fox jumps over the lazy dog.",
    "Please call back tomorrow at nine in the morning.",
]

MAX_RUNS = 100
HISTORY_LIMIT = 30
DURATION_TOLERANCE_SECONDS = 0.05


def _duration_seconds(audio: bytes) -> float:
    try:
        with wave.open(io.BytesIO(audio), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate()
            if rate > 0:
                return round(frames / rate, 3)
    except (wave.Error, EOFError, OSError):
        return round(len(audio) / (TTS_AUDIO_SAMPLE_RATE * 2), 3)
    return round(len(audio) / (TTS_AUDIO_SAMPLE_RATE * 2), 3)


class TTSRegressionSuite:
    def __init__(
        self,
        sentences: Optional[List[str]] = None,
        version_builder: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        repository: Optional[Any] = None,
    ):
        self.sentences = list(sentences) if sentences is not None else list(DEFAULT_TEST_SENTENCES)
        self._version_builder = version_builder or build_version
        self._repository = repository
        self._runs: List[Dict[str, Any]] = []

    def run(self, generate: Callable[[str], bytes]) -> Dict[str, Any]:
        results = []
        for sentence in self.sentences:
            started = time.monotonic()
            audio = generate(sentence)
            results.append(
                {
                    "sentence": sentence,
                    "status": "passed",
                    "duration_seconds": _duration_seconds(audio),
                    "latency_ms": round((time.monotonic() - started) * 1000, 3),
                }
            )
        return self.record(results)

    def record(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        version = self._version_builder({"sentences": list(self.sentences)})
        record = {
            "version": version["version"],
            "git_sha": version["git_sha"],
            "config": version["config"],
            "generated_at": datetime.now(timezone.utc),
            "results": results,
            "summary": self._summary(results),
        }
        self._runs.append(record)
        if self._repository is not None:
            self._repository.save(record)
        if len(self._runs) > MAX_RUNS:
            self._runs.pop(0)
        return record

    @staticmethod
    def _summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
        passed = [item for item in results if item.get("status") == "passed"]
        durations = [
            item["duration_seconds"] for item in passed if item.get("duration_seconds") is not None
        ]
        return {
            "sentences": len(results),
            "passed": len(passed),
            "failed": len(results) - len(passed),
            "avg_duration_seconds": round(sum(durations) / len(durations), 3) if durations else None,
        }

    def compare(
        self, current: Dict[str, Any], previous: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if previous is None:
            return {"compared": False, "changed": 0, "sentences": []}
        current_scores = {item["sentence"]: item for item in current.get("results", []) if "sentence" in item}
        previous_scores = {item["sentence"]: item for item in previous.get("results", []) if "sentence" in item}
        deltas = self._deltas(current_scores, previous_scores)
        return {
            "compared": True,
            "changed": sum(1 for item in deltas if item["changed"]),
            "sentences": list(self.sentences),
            "deltas": deltas,
        }

    def _deltas(
        self, current_scores: Dict[str, Dict[str, Any]], previous_scores: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        sentences = list(dict.fromkeys(list(self.sentences) + list(current_scores) + list(previous_scores)))
        return [
            self._delta(
                current_scores.get(sentence, {"sentence": sentence}),
                previous_scores.get(sentence, {"sentence": sentence}),
            )
            for sentence in sentences
        ]

    @staticmethod
    def _delta(now: Dict[str, Any], before: Dict[str, Any]) -> Dict[str, Any]:
        current_duration = float(now.get("duration_seconds") or 0.0)
        previous_duration = float(before.get("duration_seconds") or 0.0)
        delta = current_duration - previous_duration
        status_changed = bool(before) and now.get("status") != before.get("status")
        return {
            "sentence": now.get("sentence", ""),
            "duration_delta_seconds": round(delta, 3),
            "status_changed": status_changed,
            "changed": status_changed or abs(delta) > DURATION_TOLERANCE_SECONDS,
        }

    def history(self, limit: int = HISTORY_LIMIT) -> List[Dict[str, Any]]:
        if limit < 1:
            return []
        if self._repository is not None:
            return list(self._repository.history(limit=limit))
        return list(reversed(self._runs[-limit:]))

    def latest(self) -> Optional[Dict[str, Any]]:
        if self._repository is not None:
            return self._repository.latest()
        return self._runs[-1] if self._runs else None

    def previous(self, current: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        runs = self.history(limit=MAX_RUNS)
        if current is None:
            return runs[1] if len(runs) > 1 else None
        for index, run in enumerate(runs):
            if run.get("version") == current.get("version"):
                return runs[index + 1] if index + 1 < len(runs) else None
        return None
