import asyncio
import base64

from services.tts_regression_suite import TTSRegressionSuite
from services.tts_service import TTSService


class _Adapter:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.calls = []

    async def generate_speech_stream(
        self, text, emotion_params, speaker_id, callback=None, user_id=""
    ):
        self.calls.append(text)
        if text == self.fail_on:
            raise RuntimeError("synthesis unavailable")
        if callback is not None:
            callback({"type": "first_chunk", "elapsed_ms": 12.5})
        yield base64.b64encode(b"\x00\x00" * 240).decode("ascii")


def _service(adapter=None):
    suite = TTSRegressionSuite(sentences=["Hello world.", "Second sentence."])
    return TTSService(adapter=adapter or _Adapter(), regression=suite)


def test_run_regression_records_duration_first_chunk_and_status():
    service = _service()

    record = asyncio.run(service.run_regression())

    assert record["summary"]["passed"] == 2
    assert record["results"][0]["bytes"] == 480
    assert record["results"][0]["first_chunk_ms"] == 12.5
    assert record["results"][0]["status"] == "passed"
    assert record["version"]


def test_run_regression_captures_sentence_failures():
    service = _service(adapter=_Adapter(fail_on="Second sentence."))

    record = asyncio.run(service.run_regression())

    assert record["summary"]["failed"] == 1
    assert record["results"][1]["status"] == "failed"
    assert record["results"][1]["error"] == "RuntimeError"


def test_metrics_expose_regression_history_and_comparison():
    service = _service()

    asyncio.run(service.run_regression())
    latest = asyncio.run(service.run_regression())
    metrics = service.metrics()
    history = service.regression_history()

    assert metrics["regression"]["latest"] == latest
    assert metrics["regression"]["comparison"]["compared"] is True
    assert history["history"][0] == latest
    assert history["comparison"]["compared"] is True
