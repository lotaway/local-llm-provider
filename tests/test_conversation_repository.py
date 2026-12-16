from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from unittest.mock import MagicMock, Mock

import pytest
from pymongo.errors import DuplicateKeyError

from domain.conversation.errors import IdempotencyConflict
from domain.conversation.message import (
    ConversationMessage,
    ConversationMessageContentType,
    ConversationMessageRole,
    ConversationMessageStatus,
    ConversationMessageVisibility,
    ConversationMessageDraft,
)
from infrastructure.conversation.mongo_message_repository import (
    MongoConversationMessageRepository,
)
from repositories.conversation_message_record import build_conversation_message_record


def build_draft(**overrides):
    values = {
        "session_id": "session-1",
        "owner_id": "owner-1",
        "role": ConversationMessageRole.USER,
        "content": "hello",
        "content_type": ConversationMessageContentType.TEXT,
        "visibility": ConversationMessageVisibility.USER,
        "idempotency_key": "request-1",
    }
    values.update(overrides)
    return ConversationMessageDraft(**values)


def build_message(sequence=1, **overrides):
    values = {
        "message_id": f"message-{sequence}",
        "session_id": "session-1",
        "owner_id": "owner-1",
        "sequence": sequence,
        "role": ConversationMessageRole.USER,
        "content": f"message {sequence}",
        "content_type": ConversationMessageContentType.TEXT,
        "visibility": ConversationMessageVisibility.USER,
        "status": ConversationMessageStatus.COMMITTED,
        "idempotency_key": f"request-{sequence}",
        "created_at": datetime(2026, 1, sequence, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return ConversationMessage(**values)


def build_repository():
    collections = {
        "conversation_messages": Mock(),
        "conversation_message_sequences": Mock(),
    }
    database = MagicMock()
    database.__getitem__.side_effect = collections.__getitem__
    return MongoConversationMessageRepository(database), collections


def test_append_assigns_sequence_atomically_and_persists_record():
    repository, collections = build_repository()
    collections["conversation_message_sequences"].find_one_and_update.return_value = {
        "sequence": 7
    }
    collections["conversation_messages"].find_one.return_value = None

    message = repository.append(build_draft())

    assert message.sequence == 7
    assert message.status is ConversationMessageStatus.COMMITTED
    collections["conversation_message_sequences"].find_one_and_update.assert_called_once()
    collections["conversation_messages"].insert_one.assert_called_once()


def test_append_returns_existing_message_for_matching_idempotency_key():
    repository, collections = build_repository()
    existing = build_message(content="hello", idempotency_key="request-1")
    collections["conversation_messages"].find_one.return_value = build_conversation_message_record(existing)

    result = repository.append(build_draft())

    assert result == existing
    collections["conversation_message_sequences"].find_one_and_update.assert_not_called()
    collections["conversation_messages"].insert_one.assert_not_called()


def test_idempotency_key_reuse_with_different_payload_is_rejected():
    repository, _ = build_repository()
    existing = build_message(content="original", idempotency_key="request-1")

    with pytest.raises(IdempotencyConflict):
        repository._return_existing(existing, build_draft())



def test_idempotency_replay_ignores_generated_run_id():
    repository, _ = build_repository()
    existing = build_message(
        content="hello", idempotency_key="request-1", run_id="run-original"
    )
    draft = build_draft(run_id="run-retry")

    assert repository._return_existing(existing, draft) == existing


def test_duplicate_insert_recovers_the_committed_message():
    repository, collections = build_repository()
    existing = build_message(content="hello", idempotency_key="request-1")
    collections["conversation_message_sequences"].find_one_and_update.return_value = {
        "sequence": 2
    }
    collections["conversation_messages"].insert_one.side_effect = DuplicateKeyError("duplicate")
    collections["conversation_messages"].find_one.side_effect = [
        None, build_conversation_message_record(existing)
    ]

    result = repository.append(build_draft())

    assert result == existing


def test_query_always_scopes_by_session_owner_and_committed_status():
    query = MongoConversationMessageRepository._build_query(
        "session-1", "owner-1", 3, 9, "user"
    )

    assert query == {
        "session_id": "session-1",
        "owner_id": "owner-1",
        "status": "committed",
        "sequence": {"$gt": 3, "$lt": 9},
        "visibility": "user",
    }


def test_latest_sequence_is_owner_scoped_to_committed_user_visible_messages():
    repository, collections = build_repository()
    collections["conversation_messages"].find_one.return_value = {"sequence": 8}

    assert repository.latest_sequence("session-1", "owner-1") == 8

    query = collections["conversation_messages"].find_one.call_args.args[0]
    assert query == {
        "session_id": "session-1",
        "owner_id": "owner-1",
        "status": "committed",
    }
    assert collections["conversation_messages"].find_one.call_args.kwargs["sort"] == [("sequence", -1)]


def test_recent_messages_returns_latest_messages_in_ascending_order():
    repository, collections = build_repository()
    records = [
        build_conversation_message_record(build_message(4)),
        build_conversation_message_record(build_message(3)),
    ]
    collections["conversation_messages"].find.return_value.sort.return_value.limit.return_value = records

    messages = repository.recent_messages("session-1", "owner-1", 2, "user")

    assert [message.sequence for message in messages] == [3, 4]
    collections["conversation_messages"].find.return_value.sort.assert_called_once_with(
        "sequence", -1
    )




def test_list_messages_descending_uses_exclusive_cursor_and_run_scope():
    repository, collections = build_repository()
    records = [
        build_conversation_message_record(build_message(5, run_id="run-1")),
        build_conversation_message_record(build_message(4, run_id="run-1")),
        build_conversation_message_record(build_message(3, run_id="run-1")),
    ]
    cursor = collections["conversation_messages"].find.return_value
    cursor.sort.return_value.limit.return_value = records

    page = repository.list_messages(
        "session-1", "owner-1", None, 6, 2, "user", "desc", "run-1"
    )

    assert [message.sequence for message in page.messages] == [5, 4]
    assert page.has_more is True
    assert page.next_sequence == 4
    cursor.sort.assert_called_once_with("sequence", -1)
    assert collections["conversation_messages"].find.call_args.args[0]["run_id"] == "run-1"


def test_sequence_initialization_retries_after_concurrent_counter_creation():
    repository, collections = build_repository()
    counter = collections["conversation_message_sequences"]
    counter.find_one_and_update.side_effect = [
        DuplicateKeyError("counter already created"),
        {"sequence": 1},
    ]

    assert repository._next_sequence("session-1") == 1
    assert counter.find_one_and_update.call_count == 2
    assert counter.find_one_and_update.call_args_list[0].kwargs["upsert"] is True
    assert counter.find_one_and_update.call_args_list[1].kwargs["upsert"] is False



def test_list_messages_returns_page_cursor_and_has_more():
    repository, collections = build_repository()
    records = [
        build_conversation_message_record(build_message(1)),
        build_conversation_message_record(build_message(2)),
        build_conversation_message_record(build_message(3)),
    ]
    collections["conversation_messages"].find.return_value.sort.return_value.limit.return_value = records

    page = repository.list_messages("session-1", "owner-1", None, None, 2, "user")

    assert [message.sequence for message in page.messages] == [1, 2]
    assert page.has_more is True
    assert page.next_sequence == 2


def test_concurrent_appends_allocate_unique_monotonic_sequences():
    repository, collections = build_repository()
    sequence_lock = Lock()
    message_lock = Lock()
    counter = {"sequence": 0}
    inserted = {}

    def increment(*args, **kwargs):
        with sequence_lock:
            counter["sequence"] += 1
            return {"sequence": counter["sequence"]}

    def insert(record):
        with message_lock:
            if record["sequence"] in inserted:
                raise AssertionError("duplicate sequence")
            inserted[record["sequence"]] = record

    collections["conversation_message_sequences"].find_one_and_update.side_effect = increment
    collections["conversation_messages"].find_one.return_value = None
    collections["conversation_messages"].insert_one.side_effect = insert

    drafts = [build_draft(idempotency_key=f"parallel-{index}", content=f"message-{index}") for index in range(50)]
    with ThreadPoolExecutor(max_workers=10) as executor:
        messages = list(executor.map(repository.append, drafts))

    sequences = [message.sequence for message in messages]

    assert len(set(sequences)) == 50
    assert sorted(sequences) == list(range(1, 51))
    assert sorted(inserted) == list(range(1, 51))
