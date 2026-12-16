from unittest.mock import Mock

from infrastructure.conversation.mongo_message_repository import MongoConversationMessageRepository
from infrastructure.conversation.mongo_summary_repository import MongoConversationSummaryRepository
from infrastructure.conversation.mongo_memory_repository import (
    MongoConversationMemoryRepository,
    MongoMemoryExtractionJobRepository,
)


def test_message_deletion_filters_session_and_owner():
    repository = object.__new__(MongoConversationMessageRepository)
    repository._messages = Mock()
    repository._messages.delete_many.return_value.deleted_count = 4
    repository._sequences = Mock()

    assert repository.delete_for_session("session-1", "owner-a") == 4
    assert repository._messages.delete_many.call_args.args[0] == {
        "session_id": "session-1",
        "owner_id": "owner-a",
    }
    repository._sequences.delete_one.assert_called_once_with({"_id": "session-1"})


def test_summary_deletion_filters_session_and_owner_for_all_summary_state():
    repository = object.__new__(MongoConversationSummaryRepository)
    repository._summaries = Mock()
    repository._summaries.delete_many.return_value.deleted_count = 2
    repository._states = Mock()
    repository._counters = Mock()

    assert repository.delete_for_session("session-1", "owner-a") == 2
    query = {"session_id": "session-1", "owner_id": "owner-a"}
    repository._summaries.delete_many.assert_called_once_with(query)
    repository._states.delete_one.assert_called_once_with(query)
    repository._counters.delete_one.assert_called_once_with(query)


def test_memory_deletion_filters_private_session_data_by_owner():
    repository = object.__new__(MongoConversationMemoryRepository)
    repository._memories = Mock()
    repository._memories.delete_many.return_value.deleted_count = 3

    assert repository.delete_for_session("session-1", "owner-a") == 3
    assert repository._memories.delete_many.call_args.args[0] == {
        "session_id": "session-1",
        "owner_id": "owner-a",
        "visibility": "private",
    }


def test_memory_extraction_job_deletion_filters_session_and_owner():
    repository = object.__new__(MongoMemoryExtractionJobRepository)
    repository._jobs = Mock()
    repository._jobs.delete_many.return_value.deleted_count = 1

    assert repository.delete_for_session("session-1", "owner-a") == 1
    assert repository._jobs.delete_many.call_args.args[0] == {
        "session_id": "session-1",
        "owner_id": "owner-a",
    }
