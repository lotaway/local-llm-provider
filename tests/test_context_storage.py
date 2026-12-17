import asyncio
import json
import sys
import types

import pytest

from clients.agents.agent_base import AgentResult, AgentStatus
from clients.agents.agent_runtime import AgentRuntime
from clients.agents.context_storage import (
    MemoryContextStorage,
    PostgreSQLContextStorage,
    RedisContextStorage,
)


class CompleteAgent:
    name = "qa"

    async def execute(self, *args, **kwargs):
        return AgentResult(AgentStatus.COMPLETE, "done")


def test_runtime_context_storage_uses_generated_run_id_not_session_id():
    storage = MemoryContextStorage()
    runtime = AgentRuntime(None, max_iterations=2, context_storage=storage, session_id="session-1")
    runtime.register_agent("qa", CompleteAgent())

    state = asyncio.run(runtime.execute("hello"))

    run_id = state.context["run_id"]

    assert run_id
    assert run_id != "session-1"
    assert storage.exists(run_id)
    assert not storage.exists("session-1")


def test_memory_context_storage_returns_independent_run_snapshots():
    storage = MemoryContextStorage()
    source = {"context": {"items": [1]}}

    assert storage.save("run-1", source)
    source["context"]["items"].append(2)
    loaded = storage.load("run-1")
    loaded["context"]["items"].append(3)

    assert storage.load("run-1") == {"context": {"items": [1]}}
    assert storage.exists("run-1")
    assert storage.delete("run-1")
    assert not storage.exists("run-1")


def test_redis_context_storage_roundtrip_uses_run_key_and_ttl(monkeypatch):
    class Redis:
        def __init__(self):
            self.values = {}
            self.ttls = {}
            self.closed = False

        def ping(self):
            return True

        def setex(self, key, ttl, value):
            self.values[key] = value
            self.ttls[key] = ttl

        def set(self, key, value):
            self.values[key] = value

        def get(self, key):
            return self.values.get(key)

        def delete(self, key):
            self.values.pop(key, None)

        def exists(self, key):
            return int(key in self.values)

        def close(self):
            self.closed = True

    client = Redis()
    calls = {}

    def from_url(url, **kwargs):
        calls.update(url=url, **kwargs)
        return client

    monkeypatch.setenv("REDIS_CONTEXT_TTL", "30")
    monkeypatch.setitem(sys.modules, "redis", types.SimpleNamespace(from_url=from_url))
    storage = RedisContextStorage("redis://test", "runs:")

    assert storage.save("run-1", {"status": "waiting_client"})
    assert calls["socket_connect_timeout"] == 5
    assert client.ttls["runs:run-1"] == 30
    assert storage.load("run-1") == {"status": "waiting_client"}
    assert storage.exists("run-1")
    assert storage.delete("run-1")
    assert not storage.exists("run-1")
    storage.close()
    assert client.closed


def test_redis_context_storage_rejects_invalid_ttl(monkeypatch):
    monkeypatch.setenv("REDIS_CONTEXT_TTL", "-1")
    monkeypatch.setitem(
        sys.modules,
        "redis",
        types.SimpleNamespace(from_url=lambda *args, **kwargs: None),
    )

    with pytest.raises(ValueError, match="REDIS_CONTEXT_TTL"):
        RedisContextStorage("redis://test")


def test_postgres_context_storage_uses_pooled_run_scoped_table(monkeypatch):
    class Cursor:
        def __init__(self, connection):
            self.connection = connection
            self.rowcount = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query, params=None):
            self.connection.queries.append((query, params))

        def fetchone(self):
            return ({"status": "waiting_client"},)

    class Connection:
        def __init__(self):
            self.queries = []
            self.autocommit = False
            self.closed = False

        def cursor(self):
            return Cursor(self)

    class Pool:
        def __init__(self, minimum, maximum, url, **kwargs):
            self.config = (minimum, maximum, url, kwargs)
            self.connection = Connection()
            self.closed = False

        def getconn(self):
            return self.connection

        def putconn(self, connection, close=False):
            self.returned = connection

        def closeall(self):
            self.closed = True

    pool_module = types.ModuleType("psycopg2.pool")
    pool_module.ThreadedConnectionPool = Pool
    extras_module = types.ModuleType("psycopg2.extras")
    extras_module.Json = lambda value: value
    psycopg_module = types.ModuleType("psycopg2")
    psycopg_module.pool = pool_module
    psycopg_module.extras = extras_module
    monkeypatch.setitem(sys.modules, "psycopg2", psycopg_module)
    monkeypatch.setitem(sys.modules, "psycopg2.pool", pool_module)
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras_module)

    storage = PostgreSQLContextStorage("postgresql://test")
    assert storage.save("run-1", {"status": "waiting_client"})
    assert storage.load("run-1") == {"status": "waiting_client"}
    assert storage.exists("run-1")
    assert storage.delete("run-1")
    assert storage.cleanup_old_runs(7) == 1

    pool = storage.pool
    statements = "\n".join(query for query, _ in pool.connection.queries)

    assert pool.config[:3] == (1, 5, "postgresql://test")
    assert "CREATE TABLE IF NOT EXISTS agent_run_contexts" in statements
    assert "run_id VARCHAR(255) PRIMARY KEY" in statements
    assert "INSERT INTO agent_run_contexts (run_id" in statements
    assert "SELECT state_data FROM agent_run_contexts WHERE run_id" in statements
    assert "DELETE FROM agent_run_contexts WHERE run_id" in statements
    assert pool.connection.autocommit is True
    storage.close()
    assert pool.closed


def test_postgres_context_storage_rejects_invalid_pool_bounds(monkeypatch):
    monkeypatch.setenv("POSTGRES_CONTEXT_POOL_MIN", "5")
    monkeypatch.setenv("POSTGRES_CONTEXT_POOL_MAX", "2")
    pool_module = types.ModuleType("psycopg2.pool")
    pool_module.ThreadedConnectionPool = lambda *args, **kwargs: None
    extras_module = types.ModuleType("psycopg2.extras")
    extras_module.Json = lambda value: value
    psycopg_module = types.ModuleType("psycopg2")
    psycopg_module.pool = pool_module
    psycopg_module.extras = extras_module
    monkeypatch.setitem(sys.modules, "psycopg2", psycopg_module)
    monkeypatch.setitem(sys.modules, "psycopg2.pool", pool_module)
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras_module)

    with pytest.raises(ValueError, match="cannot exceed"):
        PostgreSQLContextStorage("postgresql://test")


def test_redis_context_storage_retries_idempotent_snapshot_write(monkeypatch):
    class Redis:
        def __init__(self):
            self.attempts = 0
            self.values = {}

        def ping(self):
            return True

        def set(self, key, value):
            self.attempts += 1
            if self.attempts == 1:
                raise ConnectionError("temporary Redis failure")
            self.values[key] = value

    client = Redis()
    monkeypatch.setenv("REDIS_CONTEXT_RETRY_ATTEMPTS", "2")
    monkeypatch.setenv("CONTEXT_STORAGE_RETRY_ATTEMPTS", "2")
    monkeypatch.setenv("CONTEXT_STORAGE_RETRY_BACKOFF_SECONDS", "0")
    monkeypatch.setitem(
        sys.modules,
        "redis",
        types.SimpleNamespace(from_url=lambda *args, **kwargs: client),
    )
    storage = RedisContextStorage("redis://test", "runs:")

    assert storage.save("run-1", {"status": "running"})
    assert client.attempts == 2
    assert json.loads(client.values["runs:run-1"]) == {"status": "running"}


def test_postgres_context_storage_retries_idempotent_upsert():
    from contextlib import contextmanager

    class Cursor:
        def __init__(self):
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query, params=None):
            self.calls += 1

    class Connection:
        def __init__(self):
            self.cursor_instance = Cursor()

        def cursor(self):
            return self.cursor_instance

    storage = object.__new__(PostgreSQLContextStorage)
    storage.retry_attempts = 2
    storage.retry_backoff = 0
    storage._json_adapter = lambda value: value
    connection = Connection()
    attempts = 0

    @contextmanager
    def get_connection():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary database failure")
        yield connection

    storage._connection = get_connection

    assert storage.save("run-1", {"status": "waiting_client"})
    assert attempts == 2
    assert connection.cursor_instance.calls == 1


def test_memory_context_storage_deletes_all_run_scoped_result_artifacts():
    storage = MemoryContextStorage()
    storage.save("run-1", {"status": "completed"})
    storage.save("agent_task_result:run-1:task-a:attempt:0", {"value": "private"})
    storage.save("agent_task_result:run-1:task-b:attempt:1", {"value": "private"})
    storage.save("agent_run_final_result:run-1", {"final_answer": "private"})
    storage.save("agent_task_result:run-2:task-a:attempt:0", {"value": "keep"})

    assert storage.delete_run_artifacts("run-1") is True
    assert storage.load("run-1") is None
    assert storage.load("agent_task_result:run-1:task-a:attempt:0") is None
    assert storage.load("agent_task_result:run-1:task-b:attempt:1") is None
    assert storage.load("agent_run_final_result:run-1") is None
    assert storage.load("agent_task_result:run-2:task-a:attempt:0") == {"value": "keep"}
