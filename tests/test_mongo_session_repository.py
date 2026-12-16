from datetime import datetime, timezone
from unittest.mock import MagicMock, Mock

from pymongo.errors import DuplicateKeyError

from domain.conversation.session import ConversationSession, SessionStatus
from infrastructure.conversation.mongo_session_repository import (
    MongoConversationSessionRepository,
)


def build_repository():
    collection = Mock()
    database = MagicMock()
    database.__getitem__.return_value = collection
    return MongoConversationSessionRepository(database), collection


def build_session():
    now = datetime(2026, 12, 15, tzinfo=timezone.utc)
    return ConversationSession(
        session_id="session-1", owner_id="owner-1", owner_type="client",
        status=SessionStatus.ACTIVE, created_at=now, updated_at=now,
    )


def test_create_persists_owner_and_lifecycle_fields():
    repository, collection = build_repository()
    session = build_session()

    assert repository.create(session) == session
    record = collection.insert_one.call_args.args[0]
    assert record["_id"] == "session-1"
    assert record["owner_id"] == "owner-1"
    assert record["status"] == "active"



def test_create_recovers_duplicate_deterministic_session_id():
    repository, collection = build_repository()
    session = build_session()
    collection.insert_one.side_effect = DuplicateKeyError("already created")
    collection.find_one.return_value = repository._to_record(session)

    assert repository.create(session) == session

def test_get_filters_by_session_and_owner():
    repository, collection = build_repository()
    session = build_session()
    collection.find_one.return_value = repository._to_record(session)

    assert repository.get("session-1", "owner-1") == session
    assert collection.find_one.call_args.args[0] == {
        "_id": "session-1", "owner_id": "owner-1"
    }


def test_list_filters_owner_and_status_before_pagination():
    repository, collection = build_repository()
    collection.find.return_value.sort.return_value.skip.return_value.limit.return_value = []

    assert repository.list_for_owner("owner-1", 10, 5, SessionStatus.ACTIVE) == ()
    query = collection.find.call_args.args[0]
    assert query == {"owner_id": "owner-1", "status": "active"}


def test_update_status_is_compare_and_set():
    repository, collection = build_repository()
    collection.update_one.return_value = Mock(modified_count=0)
    now = datetime.now(timezone.utc)

    result = repository.update_status(
        "session-1", "owner-1", SessionStatus.ACTIVE,
        SessionStatus.ARCHIVED, now,
    )

    assert result is None
    assert collection.update_one.call_args.args[0] == {
        "_id": "session-1", "owner_id": "owner-1", "status": "active"
    }


def test_default_session_listing_excludes_deleted_tombstones():
    repository, collection = build_repository()
    collection.find.return_value.sort.return_value.skip.return_value.limit.return_value = []

    repository.list_for_owner("owner-1", 10, 0)

    assert collection.find.call_args.args[0] == {
        "owner_id": "owner-1",
        "status": {"$ne": "deleted"},
    }


def test_legal_hold_is_persisted_and_returned():
    repository, collection = build_repository()
    session = build_session()
    held = repository._to_record(
        ConversationSession(
            session_id=session.session_id,
            owner_id=session.owner_id,
            owner_type=session.owner_type,
            status=session.status,
            created_at=session.created_at,
            updated_at=session.updated_at,
            legal_hold=True,
        )
    )
    collection.find_one.return_value = held

    result = repository.set_legal_hold("session-1", True)

    assert result.legal_hold is True
    assert collection.update_one.call_args.args[0] == {"_id": "session-1"}
    assert collection.update_one.call_args.args[1]["$set"]["legal_hold"] is True
