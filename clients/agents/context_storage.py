"""Context Storage Backends for Agent Runtime

This module provides different storage backends for persisting agent context:
- MemoryContextStorage: In-memory storage (default)
- RedisContextStorage: Redis-based storage with configurable prefix
- PostgreSQLContextStorage: PostgreSQL-based storage with JSONB support
"""

import copy
import os
import json
import logging
import math
import time
from contextlib import contextmanager
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class ContextStorage(ABC):
    """Abstract storage for Run-scoped RuntimeState snapshots.

    The positional key is retained for compatibility with existing callers. New RuntimeState
    snapshots are always keyed by run_id. Conversation history, summaries and memories remain
    in their dedicated Session services.
    """
    
    @abstractmethod
    def save(self, session_id: str, state_data: Dict[str, Any]) -> bool:
        """Save context state for a session
        
        Args:
            session_id: Unique Run identifier
            state_data: Serialized state data
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def load(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Load context state for a session
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            State data if found, None otherwise
        """
        pass
    
    @abstractmethod
    def delete(self, session_id: str) -> bool:
        """Delete context state for a session
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            True if successful, False otherwise
        """
        pass

    def delete_run_artifacts(self, run_id: str) -> bool:
        self.delete(run_id)
        return False
    
    @abstractmethod
    def exists(self, session_id: str) -> bool:
        """Check if context exists for a session
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            True if exists, False otherwise
        """
        pass


class MemoryContextStorage(ContextStorage):
    """In-memory context storage (default, no persistence)"""
    
    def __init__(self):
        self.storage: Dict[str, Dict[str, Any]] = {}
        logger.info("Initialized MemoryContextStorage")
    
    def save(self, session_id: str, state_data: Dict[str, Any]) -> bool:
        try:
            self.storage[session_id] = copy.deepcopy(state_data)
            logger.debug(f"Saved context for session {session_id} to memory")
            return True
        except Exception as e:
            logger.error(f"Failed to save Run context to memory: {e}")
            return False
    
    def load(self, session_id: str) -> Optional[Dict[str, Any]]:
        if session_id not in self.storage:
            logger.debug(f"No context found for key {session_id} in memory")
            return None
        logger.debug(f"Loaded context for key {session_id} from memory")
        return copy.deepcopy(self.storage[session_id])
    
    def delete(self, session_id: str) -> bool:
        try:
            if session_id in self.storage:
                del self.storage[session_id]
                logger.debug(f"Deleted context for session {session_id} from memory")
            return True
        except Exception as e:
            logger.error(f"Failed to delete context from memory: {e}")
            return False
    
    def delete_run_artifacts(self, run_id: str) -> bool:
        try:
            prefixes = (f"agent_task_result:{run_id}:",)
            exact = {run_id, f"agent_run_final_result:{run_id}"}
            for key in tuple(self.storage):
                if key in exact or any(key.startswith(prefix) for prefix in prefixes):
                    self.storage.pop(key, None)
            return True
        except Exception as error:
            logger.error("Failed to delete Run artifacts from memory", extra={"error_type": type(error).__name__})
            return False

    def exists(self, session_id: str) -> bool:
        return session_id in self.storage


def _positive_timeout(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive finite number")
    if not math.isfinite(value) or value <= 0 or value > 300:
        raise ValueError(f"{name} must be greater than 0 and at most 300 seconds")
    return value


def _positive_integer(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer")
    if value < 1 or value > maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return value


def _nonnegative_integer(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a non-negative integer")
    if value < 0 or value > maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")
    return value


def _retry_backoff() -> float:
    try:
        value = float(os.getenv("CONTEXT_STORAGE_RETRY_BACKOFF_SECONDS", "0.1"))
    except (TypeError, ValueError):
        raise ValueError("CONTEXT_STORAGE_RETRY_BACKOFF_SECONDS must be a finite number")
    if not math.isfinite(value) or value < 0 or value > 5:
        raise ValueError("CONTEXT_STORAGE_RETRY_BACKOFF_SECONDS must be between 0 and 5")
    return value


def _retry_storage_call(operation, attempts: int, backoff: float):
    for attempt in range(attempts + 1):
        try:
            return operation()
        except Exception:
            if attempt >= attempts:
                raise
            if backoff:
                time.sleep(backoff * (attempt + 1))


class RedisContextStorage(ContextStorage):
    def __init__(self, redis_url: str = None, prefix: str = None):
        try:
            import redis
        except ImportError:
            raise ImportError("redis package is required for RedisContextStorage")

        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        self.prefix = prefix or os.getenv("REDIS_CONTEXT_PREFIX", "agent_context:")
        self.timeout = _positive_timeout("CONTEXT_STORAGE_TIMEOUT_SECONDS", 5)
        self.retry_attempts = _nonnegative_integer("CONTEXT_STORAGE_RETRY_ATTEMPTS", 2, 5)
        self.retry_backoff = _retry_backoff()
        try:
            self.ttl = int(os.getenv("REDIS_CONTEXT_TTL", "0"))
        except (TypeError, ValueError):
            raise ValueError("REDIS_CONTEXT_TTL must be a non-negative integer")
        if self.ttl < 0 or self.ttl > 31536000:
            raise ValueError("REDIS_CONTEXT_TTL must be between 0 and 31536000 seconds")
        self.client = redis.from_url(
            self.redis_url,
            decode_responses=True,
            socket_connect_timeout=self.timeout,
            socket_timeout=self.timeout,
            health_check_interval=30,
        )
        self.client.ping()

    def _make_key(self, session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("run_id is required")
        return f"{self.prefix}{session_id}"

    def save(self, session_id: str, state_data: Dict[str, Any]) -> bool:
        try:
            key = self._make_key(session_id)
            json_data = json.dumps(state_data, ensure_ascii=False, allow_nan=False)
            def write():
                if self.ttl:
                    return self.client.setex(key, self.ttl, json_data)
                return self.client.set(key, json_data)

            _retry_storage_call(write, self.retry_attempts, self.retry_backoff)
            return True
        except Exception as error:
            logger.error("Failed to save Run snapshot to Redis", extra={"error_type": type(error).__name__})
            return False

    def load(self, session_id: str) -> Optional[Dict[str, Any]]:
        try:
            value = self.client.get(self._make_key(session_id))
            if value is None:
                return None
            result = json.loads(value)
            return result if isinstance(result, dict) else None
        except Exception as error:
            logger.error("Failed to load Run snapshot from Redis", extra={"error_type": type(error).__name__})
            return None

    def delete(self, session_id: str) -> bool:
        try:
            self.client.delete(self._make_key(session_id))
            return True
        except Exception as error:
            logger.error("Failed to delete Run snapshot from Redis", extra={"error_type": type(error).__name__})
            return False

    def delete_run_artifacts(self, run_id: str) -> bool:
        try:
            keys = [
                self._make_key(run_id),
                self._make_key(f"agent_run_final_result:{run_id}"),
            ]
            keys.extend(self.client.scan_iter(match=self._make_key(f"agent_task_result:{run_id}:*"), count=200))
            for offset in range(0, len(keys), 200):
                self.client.delete(*keys[offset:offset + 200])
            return True
        except Exception as error:
            logger.error("Failed to delete Run artifacts from Redis", extra={"error_type": type(error).__name__})
            return False

    def exists(self, session_id: str) -> bool:
        try:
            return self.client.exists(self._make_key(session_id)) > 0
        except Exception as error:
            logger.error("Failed to check Run snapshot in Redis", extra={"error_type": type(error).__name__})
            return False

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()


class PostgreSQLContextStorage(ContextStorage):
    def __init__(self, postgres_url: str = None):
        try:
            import psycopg2
            from psycopg2.pool import ThreadedConnectionPool
            import psycopg2.extras
        except ImportError:
            raise ImportError("psycopg2-binary is required for PostgreSQLContextStorage")

        self.postgres_url = postgres_url or os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
        if not self.postgres_url:
            raise ValueError("POSTGRES_URL or DATABASE_URL is required for PostgreSQLContextStorage")
        self.timeout = _positive_timeout("CONTEXT_STORAGE_TIMEOUT_SECONDS", 5)
        self.retry_attempts = _nonnegative_integer("CONTEXT_STORAGE_RETRY_ATTEMPTS", 2, 5)
        self.retry_backoff = _retry_backoff()
        minimum = _positive_integer("POSTGRES_CONTEXT_POOL_MIN", 1, 16)
        maximum = _positive_integer("POSTGRES_CONTEXT_POOL_MAX", 5, 64)
        if minimum > maximum:
            raise ValueError("POSTGRES_CONTEXT_POOL_MIN cannot exceed POSTGRES_CONTEXT_POOL_MAX")
        self._json_adapter = psycopg2.extras.Json
        self.pool = ThreadedConnectionPool(
            minimum,
            maximum,
            self.postgres_url,
            connect_timeout=max(1, math.ceil(self.timeout)),
        )
        try:
            self._create_table_if_not_exists()
        except Exception:
            self.pool.closeall()
            raise

    @contextmanager
    def _connection(self):
        connection = self.pool.getconn()
        failed = False
        try:
            connection.autocommit = True
            yield connection
        except Exception:
            failed = True
            raise
        finally:
            self.pool.putconn(
                connection,
                close=failed or bool(getattr(connection, "closed", False)),
            )

    def _create_table_if_not_exists(self):
        with self._connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS agent_run_contexts (
                        run_id VARCHAR(255) PRIMARY KEY,
                        state_data JSONB NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_agent_run_contexts_updated_at
                    ON agent_run_contexts(updated_at)
                """)
        logger.info("Ensured Run-scoped PostgreSQL context storage exists")

    def save(self, session_id: str, state_data: Dict[str, Any]) -> bool:
        try:
            run_id = self._validate_run_id(session_id)
            def write():
                with self._connection() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute("""
                            INSERT INTO agent_run_contexts (run_id, state_data, updated_at)
                            VALUES (%s, %s, CURRENT_TIMESTAMP)
                            ON CONFLICT (run_id)
                            DO UPDATE SET
                                state_data = EXCLUDED.state_data,
                                updated_at = CURRENT_TIMESTAMP
                        """, (run_id, self._json_adapter(state_data)))

            _retry_storage_call(write, self.retry_attempts, self.retry_backoff)
            return True
        except Exception as error:
            logger.error("Failed to save Run snapshot to PostgreSQL", extra={"error_type": type(error).__name__})
            return False

    def load(self, session_id: str) -> Optional[Dict[str, Any]]:
        try:
            run_id = self._validate_run_id(session_id)
            with self._connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "SELECT state_data FROM agent_run_contexts WHERE run_id = %s",
                        (run_id,),
                    )
                    row = cursor.fetchone()
            return row[0] if row and isinstance(row[0], dict) else None
        except Exception as error:
            logger.error("Failed to load Run snapshot from PostgreSQL", extra={"error_type": type(error).__name__})
            return None

    def delete(self, session_id: str) -> bool:
        try:
            run_id = self._validate_run_id(session_id)
            with self._connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("DELETE FROM agent_run_contexts WHERE run_id = %s", (run_id,))
            return True
        except Exception as error:
            logger.error("Failed to delete Run snapshot from PostgreSQL", extra={"error_type": type(error).__name__})
            return False

    def delete_run_artifacts(self, run_id: str) -> bool:
        try:
            value = self._validate_run_id(run_id)
            with self._connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM agent_run_contexts WHERE run_id = %s OR run_id = %s OR run_id LIKE %s",
                        (
                            value,
                            f"agent_run_final_result:{value}",
                            f"agent_task_result:{value}:%",
                        ),
                    )
            return True
        except Exception as error:
            logger.error("Failed to delete Run artifacts from PostgreSQL", extra={"error_type": type(error).__name__})
            return False

    def exists(self, session_id: str) -> bool:
        try:
            run_id = self._validate_run_id(session_id)
            with self._connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT 1 FROM agent_run_contexts WHERE run_id = %s", (run_id,))
                    return cursor.fetchone() is not None
        except Exception as error:
            logger.error("Failed to check Run snapshot in PostgreSQL", extra={"error_type": type(error).__name__})
            return False

    @staticmethod
    def _validate_run_id(run_id: str) -> str:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id is required")
        return run_id

    def cleanup_old_runs(self, days: int = 7) -> int:
        if isinstance(days, bool) or not isinstance(days, int) or days < 1 or days > 36500:
            raise ValueError("days must be between 1 and 36500")
        try:
            with self._connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute("""
                        DELETE FROM agent_run_contexts
                        WHERE updated_at < CURRENT_TIMESTAMP - (%s * INTERVAL '1 day')
                    """, (days,))
                    return int(cursor.rowcount)
        except Exception as error:
            logger.error("Failed to clean old Run snapshots", extra={"error_type": type(error).__name__})
            return 0

    def cleanup_old_sessions(self, days: int = 7) -> int:
        return self.cleanup_old_runs(days)

    def close(self) -> None:
        self.pool.closeall()

def create_context_storage(backend: str = None) -> ContextStorage:
    """Factory function to create context storage backend
    
    Args:
        backend: Storage backend type ('memory', 'redis', 'postgres', 'postgresql')
                 If None, reads from CONTEXT_STORAGE_BACKEND env var
    
    Returns:
        ContextStorage instance
    """
    backend = (backend or os.getenv("CONTEXT_STORAGE_BACKEND", "memory")).strip().lower()
    
    logger.info(f"Creating context storage backend: {backend}")
    
    if backend == "memory":
        return MemoryContextStorage()
    elif backend == "redis":
        return RedisContextStorage()
    elif backend in {"postgres", "postgresql"}:
        return PostgreSQLContextStorage()
    else:
        logger.warning(f"Unknown storage backend '{backend}', falling back to memory")
        return MemoryContextStorage()
