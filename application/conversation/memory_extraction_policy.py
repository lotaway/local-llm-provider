import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from domain.conversation.memory_candidate import ConversationMemoryCandidate
from services.evolution_dispatcher import EvolutionConfig, EvolutionDispatcher
from services.feedback_judge import FeedbackJudge


class ConversationMemoryExtractionPolicy:
    PREFERENCE_MARKERS = ("以后", "默认", "总是", "记住", "我喜欢", "我偏好", "我不喜欢", "prefer", "always", "from now on")
    CORRECTION_MARKERS = ("不对", "错误", "应该是", "正确的是", "改成", "记错了", "that's incorrect", "it should be")
    POSITIVE_OUTCOMES = ("解决了", "有帮助", "满意", "成功", "完成了", "谢谢", "that worked", "thank you", "works now", "fixed it")
    SENSITIVE_PATTERN = re.compile(
        r"(password|passwd|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|aws[_ -]?access[_ -]?key[_ -]?id|aws[_ -]?secret[_ -]?access[_ -]?key|bearer\s+token|token\s*[:=]|authorization\s*[:=]|secret|private key|"
        r"sk-[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|gh[pousr]_[a-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[0-9A-Za-z-]{20,}|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|"
        r"\b\+?\d[\d ()-]{7,}\d\b)",
        re.IGNORECASE,
    )

    def __init__(self, feedback_judge: FeedbackJudge | None = None):
        self._feedback_judge = feedback_judge or FeedbackJudge()

    def extract(
        self, run_messages: list[Any], recent_messages: list[Any],
        owner_id: str, session_id: str, run_id: str, run_status: str,
    ) -> tuple[ConversationMemoryCandidate, ...]:
        users = [item for item in run_messages if self._field(item, "role") == "user"]
        assistants = [item for item in run_messages if self._field(item, "role") == "assistant"]
        assistant_text = self._field(assistants[-1], "content") if assistants else ""
        recent_users = [item for item in recent_messages if self._field(item, "role") == "user"]
        candidates = []
        for message in users:
            candidates.extend(self._extract_message(
                message, recent_users, assistant_text, owner_id, session_id, run_id
            ))
        candidates.extend(self._extract_confirmed_outcomes(recent_messages, owner_id, session_id))
        existing_topics = {item.topic for item in candidates if item.category == "preference"}
        candidates.extend(
            item for item in self._extract_evolution_preferences(
                recent_messages, owner_id, session_id, run_id
            )
            if item.topic not in existing_topics
        )
        return self._deduplicate(candidates)

    def _extract_message(self, message, recent_users, assistant_text, owner_id, session_id, run_id):
        content = str(self._field(message, "content") or "").strip()
        message_id = str(self._field(message, "message_id") or "")
        if not content or not message_id or self.SENSITIVE_PATTERN.search(content):
            return []
        feedback = self._feedback_judge.evaluate(content, assistant_text, [])
        candidates = []
        if self._contains(content, self.PREFERENCE_MARKERS):
            candidates.append(self._candidate(
                owner_id, session_id, run_id, message_id, "preference",
                self._preference_topic(content), content, 0.9, 0.85, None, feedback,
            ))
        correction = self._correction_content(content)
        if correction:
            candidates.append(self._candidate(
                owner_id, session_id, run_id, message_id, "correction",
                self._topic("correction", correction), correction, 0.88, 0.9,
                timedelta(days=180), feedback,
            ))
        repeated = self._repeated_sources(content, recent_users)
        if (
            len(repeated) >= 2
            and len(content) >= 20
            and not self._contains(content, self.PREFERENCE_MARKERS + self.CORRECTION_MARKERS)
        ):
            candidates.append(self._candidate(
                owner_id, session_id, run_id, repeated, "repeated_fact",
                self._topic("fact", content), content, 0.72, 0.65,
                timedelta(days=90), feedback,
            ))
        return [item for item in candidates if item.confidence >= 0.65]

    def _extract_evolution_preferences(self, messages, owner_id, session_id, run_id):
        ordered = sorted(
            enumerate(messages),
            key=lambda item: self._field(item[1], "sequence") or item[0],
        )
        dispatcher = EvolutionDispatcher(config=EvolutionConfig(confidence_threshold=0.3, min_signals_m2=2, min_signals_m3=3))
        signals_by_target = {}
        for index, (_, message) in enumerate(ordered):
            if self._field(message, "role") != "user":
                continue
            assistant_pair = self._previous_assistant_pair(ordered, index)
            if assistant_pair is None:
                continue
            assistant_position, assistant = assistant_pair
            previous_run_id = self._field(assistant, "run_id")
            previous_user = next(
                (item for _, item in reversed(ordered[:assistant_position])
                 if self._field(item, "role") == "user"
                 and self._field(item, "run_id") == previous_run_id),
                None,
            )
            if previous_user is None or not previous_run_id:
                continue
            feedback_text = str(self._field(message, "content") or "").strip()
            previous_content = str(self._field(previous_user, "content") or "").strip()
            if not feedback_text or not previous_content:
                continue
            feedback = self._feedback_judge.evaluate(
                feedback_text, self._field(assistant, "content") or "", [previous_content]
            )
            if not feedback.get("feedback_detected"):
                continue
            dispatcher.enqueue(feedback)
            for target in feedback.get("targets") or []:
                signals_by_target.setdefault(target, []).append({
                    "message_id": self._field(message, "message_id"),
                    "source_message_id": self._field(previous_user, "message_id"),
                    "content": feedback_text,
                    "confidence": float(feedback.get("confidence") or 0.0),
                    "type": feedback.get("type"),
                })
        aggregated = dispatcher.aggregate_and_apply()["aggregated"]["summary"]
        candidates = []
        for target, summary in aggregated.items():
            if target not in {"style", "tool_choice", "reasoning"}:
                continue
            counts = summary["counts"]
            dominant = summary["dominant"]
            if dominant not in {"positive", "negative"} or sum(counts.values()) < 2:
                continue
            signals = signals_by_target.get(target, [])
            if len(signals) < 2:
                continue
            topic = self._evolution_preference_topic(target)
            latest = signals[-1]
            source_ids = tuple(
                source_id
                for signal in signals
                for source_id in (signal["source_message_id"], signal["message_id"])
                if source_id
            )
            confidence = max(0.65, sum(item["confidence"] for item in signals) / len(signals))
            feedback = {
                "type": dominant,
                "confidence": confidence,
                "targets": [target],
                "action_hint": ["prefer" if dominant == "positive" else "penalty"],
                "evolution_counts": counts,
                "evolution_dominant": dominant,
            }
            content = f"Repeated {dominant} feedback on {target}: {latest['content']}"
            candidates.append(self._candidate(
                owner_id, session_id, run_id, source_ids, "preference", topic,
                content, confidence, 0.78, timedelta(days=180), feedback,
            ))
        return candidates

    @staticmethod
    def _previous_assistant_pair(ordered, index):
        return next(
            ((position, item) for position, (_, item) in reversed(list(enumerate(ordered[:index])))
             if ConversationMemoryExtractionPolicy._field(item, "role") == "assistant"),
            None,
        )

    @staticmethod
    def _evolution_preference_topic(target):
        return {
            "style": "preference:response_style",
            "tool_choice": "preference:tool_usage",
            "language": "preference:language",
            "format": "preference:format",
            "reasoning": "preference:reasoning",
        }.get(target, "preference:general")

    def _extract_confirmed_outcomes(self, messages, owner_id, session_id):
        ordered = sorted(
            enumerate(messages),
            key=lambda item: self._field(item[1], "sequence") or item[0],
        )
        candidates = []
        for index, (_, message) in enumerate(ordered):
            content = str(self._field(message, "content") or "").strip()
            if self._field(message, "role") != "user" or not self._contains(content, self.POSITIVE_OUTCOMES):
                continue
            previous_assistant = next(
                ((position, item) for position, (_, item) in reversed(list(enumerate(ordered[:index])))
                 if self._field(item, "role") == "assistant"),
                None,
            )
            if previous_assistant is None:
                continue
            assistant_position, assistant = previous_assistant
            previous_run_id = self._field(assistant, "run_id")
            previous_user = next(
                (item for _, item in reversed(ordered[:assistant_position])
                 if self._field(item, "role") == "user"
                 and self._field(item, "run_id") == previous_run_id),
                None,
            )
            if previous_user is None or not previous_run_id:
                continue
            previous_content = str(self._field(previous_user, "content") or "").strip()
            if not previous_content or not self._field(message, "message_id") or not self._field(previous_user, "message_id"):
                continue
            feedback = self._feedback_judge.evaluate(content, self._field(assistant, "content") or "", [previous_content])
            if feedback.get("type") != "positive":
                continue
            source_ids = (
                str(self._field(previous_user, "message_id")),
                str(self._field(message, "message_id")),
            )
            candidates.append(self._candidate(
                owner_id, session_id, str(previous_run_id), source_ids, "task_outcome",
                f"task_outcome:{previous_run_id}", f"User confirmed task outcome: {previous_content}",
                0.78, 0.7, timedelta(days=30), feedback,
            ))
        return candidates

    def _candidate(self, owner_id, session_id, run_id, source_ids, category, topic, content, confidence, importance, ttl, feedback):
        now = datetime.now(timezone.utc)
        sources = (source_ids,) if isinstance(source_ids, str) else tuple(source_ids)
        digest = hashlib.sha256(f"{owner_id}|{session_id}|{run_id}|{category}|{content}".encode()).hexdigest()
        signal = {
            "type": feedback.get("type"),
            "confidence": feedback.get("confidence"),
            "targets": ",".join(feedback.get("targets") or []),
            "action_hint": ",".join(feedback.get("action_hint") or []),
            "evolution_counts": feedback.get("evolution_counts"),
            "evolution_dominant": feedback.get("evolution_dominant"),
        }
        memory_session_id = "" if category in {"preference", "correction", "repeated_fact"} else session_id
        return ConversationMemoryCandidate(
            owner_id=owner_id,
            session_id=memory_session_id,
            run_id=run_id,
            topic=topic,
            category=category,
            content=content[:1000],
            source_message_ids=sources,
            confidence=confidence,
            importance=importance,
            idempotency_key=digest,
            expires_at=now + ttl if ttl else None,
            feedback_signal=signal,
            permanent=ttl is None,
            created_at=now,
        )

    @staticmethod
    def _field(message, name):
        if isinstance(message, dict):
            return message.get(name)
        return getattr(message, name, None)

    @staticmethod
    def _contains(content, markers):
        normalized = content.lower()
        return any(marker.lower() in normalized for marker in markers)

    def _repeated_sources(self, content, messages):
        normalized = self._normalize(content)
        matches = [
            str(self._field(item, "message_id"))
            for item in messages
            if self._normalize(str(self._field(item, "content") or "")) == normalized
            and self._field(item, "message_id")
        ]
        return tuple(dict.fromkeys(matches))

    @staticmethod
    def _normalize(content):
        return re.sub(r"[^\w\u4e00-\u9fff]+", "", content.lower())

    def _correction_content(self, content):
        matches = [
            (content.lower().find(marker.lower()), marker)
            for marker in self.CORRECTION_MARKERS
            if content.lower().find(marker.lower()) >= 0
        ]
        if not matches:
            return None
        index, marker = max(matches, key=lambda item: item[0])
        corrected = content[index + len(marker):].strip(" ，,。:：")
        return corrected or content

    def _preference_topic(self, content):
        if self._contains(content, ("简洁", "详细", "风格", "语气", "口吻", "concise", "verbose")):
            return "preference:response_style"
        if self._contains(content, ("工具", "搜索", "检索", "浏览器", "tool", "search")):
            return "preference:tool_usage"
        if self._contains(content, ("中文", "英文", "英语", "语言", "chinese", "english")):
            return "preference:language"
        return "preference:general"

    @staticmethod
    def _topic(category, content):
        terms = re.findall(r"[a-z0-9]{3,}|[\u4e00-\u9fff]{2,}", content.lower())
        key = "-".join(terms[:3]) or "general"
        return f"{category}:{key}"

    @staticmethod
    def _deduplicate(candidates):
        unique = {}
        for candidate in candidates:
            unique[(candidate.topic, candidate.content)] = candidate
        return tuple(unique.values())
