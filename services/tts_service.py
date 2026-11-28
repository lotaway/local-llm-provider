import asyncio
import base64
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional

from interfaces.tts_types import ITTSAdapter, ITTSQualityObserver
from services.tts_alerts import TTSAlertService
from services.tts_audio_quality import TTSAudioQualityService
from services.tts_feedback_monitor import TTSFeedbackMonitor
from services.tts_post_processing import TTSPostProcessor
from services.tts_request_sampler import TTSRequestSampler
from services.tts_regression_suite import TTSRegressionSuite
from services.tts_quality_statistics import TTSQualityStatistics

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 24000


class TTSService:
    def __init__(
        self,
        adapter: ITTSAdapter,
        preference_store=None,
        post_processor: Optional[TTSPostProcessor] = None,
        quality_observer: Optional[ITTSQualityObserver] = None,
        sampling_monitor: Optional[TTSRequestSampler] = None,
        audio_quality: Optional[TTSAudioQualityService] = None,
        alerts: Optional[TTSAlertService] = None,
        trends: Optional[TTSQualityStatistics] = None,
        feedback: Optional[TTSFeedbackMonitor] = None,
        regression: Optional[TTSRegressionSuite] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ):
        self.adapter = adapter
        self.preference_store = preference_store
        self.post_processor = post_processor or TTSPostProcessor()
        self.quality_observer = quality_observer
        self.sampling_monitor = sampling_monitor or TTSRequestSampler()
        self.audio_quality = audio_quality or TTSAudioQualityService(sample_rate=sample_rate)
        self.alerts = alerts or TTSAlertService()
        self.trends = trends or TTSQualityStatistics()
        self.feedback = feedback or TTSFeedbackMonitor()
        self.regression = regression or TTSRegressionSuite()
        self.sample_rate = sample_rate

    def ensure_ready(self) -> None:
        ensure_ready = getattr(self.adapter, "ensure_ready", None)
        if callable(ensure_ready):
            ensure_ready()

    async def stream(
        self,
        text: str,
        emotion_params: Optional[Dict[str, float]] = None,
        speaker_id: str = "",
        user_id: str = "",
        reference_audio: Optional[bytes] = None,
        events_out: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[bytes, None]:
        audio_chunks: List[bytes] = []
        events: List[Dict[str, Any]] = []
        async for chunk in self.adapter.generate_speech_stream(
            text, emotion_params, speaker_id, callback=events.append, user_id=user_id
        ):
            payload = self._decode_chunk(chunk)
            audio_chunks.append(payload)
            yield payload
        if events_out is not None:
            events_out.extend(events)
        await asyncio.to_thread(
            self._record_request, text or "", b"".join(audio_chunks),
            reference_audio, events, speaker_id or user_id or "anonymous",
        )

    @staticmethod
    def _decode_chunk(chunk: str) -> bytes:
        try:
            return base64.b64decode(chunk, validate=True)
        except (ValueError, TypeError):
            return chunk.encode("utf-8")

    @staticmethod
    def _first_chunk_ms(events: List[Dict[str, Any]]) -> Optional[float]:
        values = [item.get("elapsed_ms") for item in events if item.get("type") == "first_chunk"]
        return float(values[0]) if values and values[0] is not None else None

    def record_feedback(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.feedback.record(payload)

    def metrics(self) -> Dict[str, Any]:
        return {
            "sampled_requests": self.sampling_monitor.sampled_count,
            "wer": self.trends.wer_statistics(),
            "dnsmos": self.trends.dnsmos_statistics(),
            "speaker_similarity": self.trends.similarity_statistics(),
            "first_chunk": self.trends.first_chunk_statistics(),
            "failure_rate": self.trends.failure_rate(),
            "daily": self.trends.daily_breakdown(),
            "alerts": self.alerts.alerts(limit=20),
            "feedback": self.feedback.distribution(),
            "regression": self.regression_metrics(),
        }

    def regression_metrics(self) -> Dict[str, Any]:
        latest = self.regression.latest()
        return {
            "latest": latest,
            "history": self.regression.history(),
            "comparison": self.regression.compare(latest, self.regression.previous(latest)),
        }

    def regression_history(self, limit: int = 30) -> Dict[str, Any]:
        history = self.regression.history(limit=limit)
        current = history[0] if history else None
        return {
            "history": history,
            "comparison": self.regression.compare(current, self.regression.previous(current)),
        }

    async def run_regression(self, speaker_id: str = "") -> Dict[str, Any]:
        results = []
        for sentence in self.regression.sentences:
            events: List[Dict[str, Any]] = []
            started = time.monotonic()
            try:
                audio = b""
                async for chunk in self.stream(sentence, speaker_id=speaker_id, events_out=events):
                    audio += chunk
                results.append(self._regression_result(sentence, audio, events, started))
            except Exception as error:
                logger.warning(
                    "tts_regression_sentence_failed",
                    extra={"sentence": sentence, "error": type(error).__name__},
                )
                results.append(self._regression_failure(sentence, error, started))
        return self.regression.record(results)

    def _regression_result(
        self, sentence: str, audio: bytes, events: List[Dict[str, Any]], started: float
    ) -> Dict[str, Any]:
        return {
            "sentence": sentence,
            "status": "passed",
            "duration_seconds": self.audio_quality.duration_seconds(audio),
            "bytes": len(audio),
            "first_chunk_ms": self._first_chunk_ms(events),
            "latency_ms": round((time.monotonic() - started) * 1000, 3),
        }

    @staticmethod
    def _regression_failure(sentence: str, error: Exception, started: float) -> Dict[str, Any]:
        return {
            "sentence": sentence,
            "status": "failed",
            "error": type(error).__name__,
            "latency_ms": round((time.monotonic() - started) * 1000, 3),
        }

    def _record_request(
        self, text: str, audio: bytes, reference_audio: Optional[bytes],
        events: List[Dict[str, Any]], stratum: str = "anonymous",
    ) -> None:
        anomaly = self.audio_quality.is_duration_anomaly(audio) if audio else True
        duplicate = self.audio_quality.has_duplicate(audio) if audio else False
        result = {
            "status": "reject" if anomaly or duplicate else "pass",
            "duration_seconds": self.audio_quality.duration_seconds(audio),
            "duration_anomaly": anomaly,
            "duplicate": duplicate,
            "text": text,
            "first_chunk_ms": self._first_chunk_ms(events),
            "stratum": stratum,
        }
        if self.quality_observer is None:
            self.alerts.check([result])
            self.trends.add(result)
            return
        self.quality_observer.observe(result, audio, reference_audio)
