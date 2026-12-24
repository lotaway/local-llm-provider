from types import SimpleNamespace

from clients.agents.runtime_state import RuntimeStatus
from domain.conversation.message import ConversationMessageContentType, ConversationMessageRole
from interfaces.http.routes import session_routes
from interfaces.http.routes.agent_run_conversation import AgentRunConversationMixin


class MemoryMessageService:
    def __init__(self):
        self.messages = {}

    def append(self, draft):
        existing = self.messages.get(draft.idempotency_key)
        if existing is not None:
            return existing
        message = SimpleNamespace(message_id=f"message-{len(self.messages) + 1}", draft=draft)
        self.messages[draft.idempotency_key] = message
        return message

    def get_by_idempotency_key(self, session_id, owner_id, idempotency_key):
        message = self.messages.get(idempotency_key)
        if message is None:
            return None
        if message.draft.session_id != session_id or message.draft.owner_id != owner_id:
            return None
        return message


class StubRuntimeState:
    def __init__(self, status, final_result=None):
        self.status = status
        self.final_result = final_result

    def to_dict(self):
        return {"status": self.status.value, "final_result": self.final_result}


class StubRuntime:
    def __init__(self, status, final_result=None):
        self.state = StubRuntimeState(status, final_result)

    def get_state(self):
        return self.state


class RunConversationManager(AgentRunConversationMixin):
    pass


def build_record(runtime=None, runtime_state=None):
    return {
        "run_id": "run-1",
        "session_id": "session-1",
        "client_id": "owner-1",
        "runtime": runtime,
        "runtime_state": runtime_state,
    }


def test_completed_run_persists_user_visible_assistant_message(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    record = build_record(StubRuntime(RuntimeStatus.COMPLETED, "final answer"))

    RunConversationManager()._persist_final_message(record)

    message = service.messages["run:run-1:assistant:final:v1"]
    assert message.draft.role is ConversationMessageRole.ASSISTANT
    assert message.draft.content == "final answer"
    assert message.draft.content_type is ConversationMessageContentType.TEXT
    assert message.draft.run_id == "run-1"
    assert message.draft.visibility.value == "user"
    assert record["final_message_id"] == message.message_id


def test_waiting_and_failed_runs_do_not_create_assistant_messages(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    manager = RunConversationManager()

    manager._persist_final_message(build_record(StubRuntime(RuntimeStatus.WAITING_HUMAN, "pending")))
    manager._persist_final_message(build_record(StubRuntime(RuntimeStatus.FAILED, "private error")))

    assert service.messages == {}


def test_final_message_retry_uses_stable_idempotency_key(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    manager = RunConversationManager()
    record = build_record(runtime_state={"status": "completed", "final_result": {"answer": "ok"}})

    manager._persist_final_message(record)
    first_id = record["final_message_id"]
    record.pop("final_message_id")
    manager._persist_final_message(record)

    message = service.messages["run:run-1:assistant:final:v1"]
    assert len(service.messages) == 1
    assert record["final_message_id"] == first_id
    assert message.draft.content == '{"answer":"ok"}'
    assert message.draft.content_type is ConversationMessageContentType.JSON


def test_final_message_append_failure_can_be_retried(monkeypatch):
    service = MemoryMessageService()
    attempts = 0

    def append(draft):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary storage failure")
        return service.append(draft)

    monkeypatch.setattr(session_routes, "_message_service", lambda: SimpleNamespace(append=append))
    manager = RunConversationManager()
    record = build_record(StubRuntime(RuntimeStatus.COMPLETED, "answer"))

    manager._persist_final_message(record)
    assert "final_message_id" not in record

    manager._persist_final_message(record)

    assert attempts == 2
    assert record["final_message_id"] == "message-1"



def test_final_message_outbox_is_persisted_before_conversation_append(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    record = build_record(StubRuntime(RuntimeStatus.COMPLETED, "final answer"))
    saved_pending = []

    class Manager(RunConversationManager):
        store_enabled = True

        def _save_store(self):
            saved_pending.append(record["final_message_pending"])
            return True

    original_append = service.append

    def append(draft):
        assert saved_pending == [True]
        assert record["final_message_pending"] is True
        return original_append(draft)

    service.append = append

    assert Manager()._persist_final_message(record) is True
    assert saved_pending == [True]
    assert record["final_message_pending"] is False
    assert record["final_message_id"] == "message-1"


def test_final_message_outbox_reconciles_committed_message_after_restart(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    manager = RunConversationManager()
    original = build_record(StubRuntime(RuntimeStatus.COMPLETED, "final answer"))
    draft = manager._final_message_draft(
        original,
        original["client_id"],
        "final answer",
        ConversationMessageContentType.TEXT,
    )
    committed = service.append(draft)
    recovered = build_record(
        runtime_state={"status": "completed", "final_result": "final answer"}
    )
    recovered["final_message_pending"] = True

    assert manager._persist_final_message(recovered) is True
    assert recovered["final_message_id"] == committed.message_id
    assert recovered["final_message_pending"] is False
    assert len(service.messages) == 1


def test_final_message_outbox_remains_pending_when_append_and_reconciliation_fail(monkeypatch):
    monkeypatch.setattr(
        session_routes,
        "_message_service",
        lambda: SimpleNamespace(
            append=lambda draft: (_ for _ in ()).throw(RuntimeError("storage unavailable")),
            get_by_idempotency_key=lambda *args: None,
        ),
    )
    record = build_record(StubRuntime(RuntimeStatus.COMPLETED, "final answer"))
    saved_pending = []

    class Manager(RunConversationManager):
        store_enabled = True

        def _save_store(self):
            saved_pending.append(record["final_message_pending"])
            return True

    assert Manager()._persist_final_message(record) is False
    assert saved_pending == [True]
    assert record["final_message_pending"] is True
    assert "final_message_id" not in record



def test_memory_extraction_enqueue_failure_does_not_fail_final_message_commit(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)

    class Manager(RunConversationManager):
        def _enqueue_memory_extraction(self, record):
            raise RuntimeError("worker unavailable")

    record = build_record(StubRuntime(RuntimeStatus.COMPLETED, "answer"))

    assert Manager()._persist_final_message(record) is True
    assert record["final_message_id"] == "message-1"
    assert len(service.messages) == 1



def test_existing_final_message_is_reconciled_after_run_snapshot_recovery(monkeypatch):
    service = MemoryMessageService()
    monkeypatch.setattr(session_routes, "_message_service", lambda: service)
    manager = RunConversationManager()
    original = build_record(StubRuntime(RuntimeStatus.COMPLETED, "final answer"))

    assert manager._persist_final_message(original) is True
    message_id = original["final_message_id"]

    recovered = build_record(runtime_state={
        "status": "failed",
        "error_message": "Interrupted by server restart",
    })

    assert manager._persist_final_message(recovered) is True
    assert recovered["final_message_id"] == message_id
    assert len(service.messages) == 1
