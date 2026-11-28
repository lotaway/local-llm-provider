from datetime import datetime, timezone

import pytest

from constants import MONGO_DB_NAME
from infrastructure.tts.regression_record_repository import MongoTTSRegressionRecordRepository


class _FakeCursor:
    def __init__(self, docs):
        self.docs = list(docs)

    def sort(self, field, direction):
        self.docs.sort(key=lambda item: item[field], reverse=direction < 0)
        return self

    def limit(self, count):
        self.docs = self.docs[:count]
        return self

    def __iter__(self):
        return iter(self.docs)


class _FakeCollection:
    def __init__(self):
        self.docs = []

    def insert_one(self, payload):
        self.docs.append(dict(payload))

    def find_one(self, query, projection=None, sort=None):
        docs = list(self.docs)
        if sort:
            field, direction = sort[0]
            docs.sort(key=lambda item: item[field], reverse=direction < 0)
        return dict(docs[0]) if docs else None

    def find(self, query, projection=None):
        return _FakeCursor(self.docs)


class _FakeDatabase:
    def __init__(self, collection, create_error=None):
        self.collection = collection
        self.create_error = create_error
        self.created = []
        self.commands = []

    def create_collection(self, name, **options):
        if self.create_error is not None:
            raise self.create_error
        self.created.append((name, options))

    def command(self, name, collection, **options):
        self.commands.append((name, collection, options))

    def __getitem__(self, name):
        return self.collection


def _repository(collection, database):
    return MongoTTSRegressionRecordRepository(
        collection=collection, client_factory=lambda uri: {MONGO_DB_NAME: database}
    )


def test_save_filters_unknown_fields_and_stamps_the_record():
    collection = _FakeCollection()
    repository = _repository(collection, _FakeDatabase(collection))

    repository.save(
        {
            "version": "sha-1",
            "git_sha": "sha",
            "config": {"sample_rate": 1},
            "results": [],
            "summary": {"passed": 0},
            "unexpected": "drop",
        }
    )

    stored = collection.docs[0]
    assert "unexpected" not in stored
    assert stored["version"] == "sha-1"
    assert isinstance(stored["generated_at"], datetime)


def test_history_returns_newest_records_first_with_a_limit():
    collection = _FakeCollection()
    collection.docs = [
        {"generated_at": datetime(2026, 11, 27, tzinfo=timezone.utc), "version": "old"},
        {"generated_at": datetime(2026, 11, 28, tzinfo=timezone.utc), "version": "new"},
    ]
    repository = _repository(collection, _FakeDatabase(collection))

    assert [item["version"] for item in repository.history(limit=1)] == ["new"]
    assert repository.latest()["version"] == "new"


def test_retention_falls_back_to_collmod_when_create_fails():
    collection = _FakeCollection()
    database = _FakeDatabase(collection, create_error=RuntimeError("exists"))
    repository = _repository(None, database)

    repository.save({"version": "sha-1"})
    name, _, options = database.commands[0]

    assert name == "collMod"
    assert options["expireAfterSeconds"] == 30 * 86400


def test_retention_rejects_non_positive_windows():
    with pytest.raises(ValueError):
        MongoTTSRegressionRecordRepository(retention_days=0)
