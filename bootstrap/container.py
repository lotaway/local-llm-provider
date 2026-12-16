"""
Dependency injection container (lazy loading + optional dependency graceful degradation).
Supports single-file testing: no forced heavy dependency loading.
"""
import logging
import os
from collections.abc import Callable
from typing import Any

from infrastructure.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class Container:
    """Dependency injection container - lazy loading mode."""

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._overrides: dict[type, Any] = {}
        self._singletons: dict[type, Any] = {}
        self._initialized = False

    def register_override(self, interface: type, instance: Any) -> None:
        """Register test double (Mock/Stub)."""
        self._overrides[interface] = instance
        logger.debug(f"Override registered: {interface.__name__} -> {type(instance).__name__}")

    def clear_overrides(self) -> None:
        """Clear all overrides."""
        self._overrides.clear()
        self._singletons.clear()

    def _get_or_create(self, key: type, factory: Callable[["Container"], Any]) -> Any:
        """Get singleton, create on first call."""
        if key in self._overrides:
            return self._overrides[key]

        if key not in self._singletons:
            self._singletons[key] = factory(self)
        return self._singletons[key]

    @property
    def settings(self) -> Settings:
        return self._settings

    def model_repo(self):
        from domain.model.repositories import ModelRepository
        from infrastructure.model.loader.factory import FilesystemModelRepository
        return self._get_or_create(ModelRepository, lambda c: FilesystemModelRepository(c.settings))

    def loader_factory(self):
        from infrastructure.model.loader.factory import ModelLoaderFactory
        return self._get_or_create(ModelLoaderFactory, lambda c: ModelLoaderFactory(c.settings))

    def task_scheduler(self):
        from domain.scheduling.ports import TaskScheduler
        from infrastructure.scheduling.async_scheduler import AsyncTaskScheduler
        return self._get_or_create(TaskScheduler, lambda c: AsyncTaskScheduler(max_concurrent=10))

    def batch_scheduler(self):
        from domain.scheduling.ports import BatchScheduler
        from infrastructure.scheduling.async_scheduler import AsyncBatchScheduler
        return self._get_or_create(BatchScheduler, lambda c: AsyncBatchScheduler(max_batch_size=32))

    def embedding_provider(self):
        """Embedding provider - optional dependency, graceful degradation."""
        from domain.embedding.ports import EmbeddingProvider

        def factory(c):
            try:
                from infrastructure.embedding.sentence_transformer_provider import (
                    SentenceTransformerEmbeddingProvider,
                )
                return SentenceTransformerEmbeddingProvider(c.settings)
            except ImportError as e:
                logger.warning(f"sentence-transformers not available: {e}, using NullEmbeddingProvider")
                from infrastructure.embedding.null_provider import NullEmbeddingProvider
                return NullEmbeddingProvider()

        return self._get_or_create(EmbeddingProvider, factory)

    def vector_store(self):
        """Vector store - optional dependency, graceful degradation."""
        from domain.rag.ports import VectorStore

        def factory(c):
            try:
                from infrastructure.rag.milvus_store import MilvusVectorStore
                return MilvusVectorStore(c.settings, embedding_provider=c.embedding_provider())
            except ImportError as e:
                logger.warning(f"pymilvus not available: {e}, using NullVectorStore")
                from infrastructure.rag.null_store import NullVectorStore
                return NullVectorStore()

        return self._get_or_create(VectorStore, factory)

    def selection_service(self):
        from domain.model.services import ModelSelectionService
        return self._get_or_create(ModelSelectionService, lambda c: ModelSelectionService(c.model_repo()))

    def inference_service(self):
        from domain.inference.services import InferenceDomainService
        return self._get_or_create(InferenceDomainService,
            lambda c: InferenceDomainService(
                model_repo=c.model_repo(),
                batch_scheduler=c.batch_scheduler(),
            ))

    def load_model_use_case(self):
        from application.model.handlers import LoadModelUseCase
        return self._get_or_create(LoadModelUseCase,
            lambda c: LoadModelUseCase(
                model_repo=c.model_repo(),
                loader_factory=c.loader_factory(),
                selection_service=c.selection_service(),
            ))

    def unload_model_use_case(self):
        from application.model.handlers import UnloadModelUseCase
        return self._get_or_create(UnloadModelUseCase,
            lambda c: UnloadModelUseCase(c.loader_factory()))

    def list_models_use_case(self):
        from application.model.handlers import ListModelsUseCase
        return self._get_or_create(ListModelsUseCase,
            lambda c: ListModelsUseCase(c.model_repo()))

    def get_model_info_use_case(self):
        from application.model.handlers import GetModelInfoUseCase
        return self._get_or_create(GetModelInfoUseCase,
            lambda c: GetModelInfoUseCase(c.model_repo()))

    def chat_use_case(self):
        from application.inference.handlers import ChatUseCase
        return self._get_or_create(ChatUseCase,
            lambda c: ChatUseCase(c.inference_service()))

    def completion_use_case(self):
        from application.inference.handlers import CompletionUseCase
        return self._get_or_create(CompletionUseCase,
            lambda c: CompletionUseCase(c.inference_service()))

    def token_count_use_case(self):
        from application.inference.handlers import TokenCountUseCase
        return self._get_or_create(TokenCountUseCase,
            lambda c: TokenCountUseCase(c.inference_service()))

    def truncate_messages_use_case(self):
        from application.inference.handlers import TruncateMessagesUseCase
        return self._get_or_create(TruncateMessagesUseCase,
            lambda c: TruncateMessagesUseCase(c.inference_service()))

    def rag_service(self):
        """RAG service - depends on inference service, created on demand."""
        from domain.rag.ports import RAGService

        def factory(c):
            try:
                from infrastructure.rag.local_rag_service import LocalRAGService
                return LocalRAGService(
                    settings=c.settings,
                    vector_store=c.vector_store(),
                    inference_service=c.inference_service(),
                    embedding_provider=c.embedding_provider(),
                )
            except ImportError as e:
                logger.warning(f"RAG dependencies not available: {e}, using NullRAGService")
                from infrastructure.rag.null_service import NullRAGService
                return NullRAGService()

        return self._get_or_create(RAGService, factory)

    def mongo_client(self):
        from pymongo import MongoClient
        return self._get_or_create(
            MongoClient,
            lambda c: MongoClient(c.settings.rag.mongo_uri, **_mongo_timeout_options()),
        )

    def conversation_message_repository(self):
        from domain.conversation.ports import ConversationMessageRepository
        from infrastructure.conversation.mongo_message_repository import (
            MongoConversationMessageRepository,
        )
        return self._get_or_create(
            ConversationMessageRepository,
            lambda c: MongoConversationMessageRepository(
                c.mongo_client()[c.settings.rag.mongo_db_name]
            ),
        )

    def conversation_message_service(self):
        from application.conversation.service import ConversationMessageService
        return self._get_or_create(
            ConversationMessageService,
            lambda c: ConversationMessageService(c.conversation_message_repository()),
        )

    def conversation_session_repository(self):
        from domain.conversation.session_ports import ConversationSessionRepository
        from infrastructure.conversation.mongo_session_repository import (
            MongoConversationSessionRepository,
        )
        return self._get_or_create(
            ConversationSessionRepository,
            lambda c: MongoConversationSessionRepository(
                c.mongo_client()[c.settings.rag.mongo_db_name]
            ),
        )

    def conversation_session_service(self):
        from application.conversation.session_service import ConversationSessionService
        return self._get_or_create(
            ConversationSessionService,
            lambda c: ConversationSessionService(c.conversation_session_repository()),
        )

    def conversation_summary_repository(self):
        from domain.conversation.summary_ports import SessionSummaryRepository
        from infrastructure.conversation.mongo_summary_repository import (
            MongoSessionSummaryRepository,
        )
        return self._get_or_create(
            SessionSummaryRepository,
            lambda c: MongoSessionSummaryRepository(
                c.mongo_client()[c.settings.rag.mongo_db_name]
            ),
        )

    def conversation_summary_service(self):
        from application.conversation.summary_service import SessionSummaryService
        return self._get_or_create(
            SessionSummaryService,
            lambda c: SessionSummaryService(c.conversation_summary_repository()),
        )


    def conversation_memory_repository(self):
        from domain.conversation.memory_extraction import ConversationMemoryRepository
        from infrastructure.conversation.mongo_memory_repository import MongoConversationMemoryRepository
        return self._get_or_create(
            ConversationMemoryRepository,
            lambda c: MongoConversationMemoryRepository(
                c.mongo_client()[c.settings.rag.mongo_db_name]
            ),
        )

    def memory_extraction_job_repository(self):
        from domain.conversation.memory_extraction import MemoryExtractionJobRepository
        from infrastructure.conversation.mongo_memory_repository import MongoMemoryExtractionJobRepository
        return self._get_or_create(
            MemoryExtractionJobRepository,
            lambda c: MongoMemoryExtractionJobRepository(
                c.mongo_client()[c.settings.rag.mongo_db_name]
            ),
        )

    def session_deletion_job_repository(self):
        from infrastructure.conversation.mongo_session_deletion_repository import (
            MongoSessionDeletionJobRepository,
        )
        return self._get_or_create(
            MongoSessionDeletionJobRepository,
            lambda c: MongoSessionDeletionJobRepository(
                c.mongo_client()[c.settings.rag.mongo_db_name]
            ),
        )

    def runtime_clock(self):
        from domain.runtime.ports import RuntimeClock
        from infrastructure.runtime.monotonic_clock import MonotonicRuntimeClock
        return self._get_or_create(RuntimeClock, lambda c: MonotonicRuntimeClock())

    async def start_schedulers(self):
        """Start schedulers (explicit call, not automatic)."""
        scheduler = self.task_scheduler()
        batch_scheduler = self.batch_scheduler()
        await scheduler.start()
        await batch_scheduler.start()
        self._initialized = True
        logger.info("Schedulers started")

    async def shutdown(self):
        """Shutdown all resources."""
        logger.info("Shutting down container...")
        await self._stop_schedulers()
        self._clear_inference_engine()
        self._close_mongo_client()
        self._singletons.clear()
        self._initialized = False
        logger.info("Container shutdown complete")

    async def _stop_schedulers(self) -> None:
        from domain.scheduling.ports import BatchScheduler, TaskScheduler
        if TaskScheduler in self._singletons:
            await self._singletons[TaskScheduler].shutdown(graceful=True)
        if BatchScheduler in self._singletons:
            await self._singletons[BatchScheduler].shutdown()

    def _close_mongo_client(self) -> None:
        from pymongo import MongoClient
        client = self._singletons.get(MongoClient)
        if client is not None:
            client.close()

    def _clear_inference_engine(self) -> None:
        from domain.inference.services import InferenceDomainService
        inference = self._singletons.get(InferenceDomainService)
        if inference is not None and hasattr(inference, "clear_engine"):
            inference.clear_engine()

    def wire_routes(self):
        from interfaces.http.routes.chat_routes import set_dependencies

        set_dependencies(
            chat_use_case=self.chat_use_case(),
            completion_use_case=self.completion_use_case(),
            token_count_use_case=self.token_count_use_case(),
            load_model_use_case=self.load_model_use_case(),
            unload_model_use_case=self.unload_model_use_case(),
            list_models_use_case=self.list_models_use_case(),
        )

        unload_uc = self.unload_model_use_case()
        inference_svc = self.inference_service()
        if inference_svc is not None:
            unload_uc.set_current(inference_svc.current_engine, inference_svc.current_model)

        self._wire_rag_routes()
        self._wire_runtime_clock()
        logger.info("Routes wired successfully")

    def _wire_rag_routes(self) -> None:
        from interfaces.http.routes.rag_routes import set_rag_service
        set_rag_service(self.rag_service())

    def _wire_runtime_clock(self) -> None:
        from interfaces.http.routes.chat_routes import set_runtime_clock
        set_runtime_clock(self.runtime_clock())


# Global container instance (singleton)
_container: Container | None = None


def get_container() -> Container:
    """Get global container instance (lazy creation)."""
    global _container
    if _container is None:
        _container = Container()
    return _container


def set_container(container: Container) -> None:
    """Set global container (test only)."""
    global _container
    _container = container


async def initialize_container(settings: Settings | None = None) -> Container:
    """Initialize global container (production entry point)."""
    global _container
    _container = Container(settings)
    await _container.start_schedulers()
    _container.wire_routes()
    return _container


async def shutdown_container():
    """Shutdown global container."""
    global _container
    if _container:
        await _container.shutdown()
        _container = None

def _mongo_timeout_options() -> dict:
    try:
        timeout = float(os.getenv("CONVERSATION_STORE_TIMEOUT_SECONDS", "5"))
    except (TypeError, ValueError):
        timeout = 5.0
    if not 0 < timeout <= 300:
        timeout = 5.0
    milliseconds = max(100, int(timeout * 1000))
    return {
        "serverSelectionTimeoutMS": milliseconds,
        "connectTimeoutMS": milliseconds,
        "socketTimeoutMS": milliseconds,
        "waitQueueTimeoutMS": milliseconds,
    }
