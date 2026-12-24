"""
Infrastructure: Local RAG service implementation.
Adapts existing LocalRAG to RAGService interface.
"""
import asyncio
import inspect
import logging
from typing import List, Optional, Dict, Any, AsyncGenerator, Union

from domain.rag.ports import RAGService, VectorStore, Document, RetrievalResult, GenerationResult
from domain.model.entities import Model
from infrastructure.config.settings import Settings

__all__ = ["LocalRAGService"]

logger = logging.getLogger(__name__)


class LocalRAGService(RAGService):
    """Local RAG service implementation - adapts existing LocalRAG."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        inference_service,
        embedding_provider,
    ):
        self._settings = settings
        self._vector_store = vector_store
        self._inference = inference_service
        self._embedding = embedding_provider
        self._rag_instance = None

    def _get_rag_instance(self, model: Model):
        """Get or create RAG instance (lazy initialization)."""
        if self._rag_instance is None or self._rag_instance.llm != model:
            from rag import LocalRAG
            self._rag_instance = LocalRAG(model)
        return self._rag_instance

    async def ingest(
        self, 
        content: str, 
        metadata: Dict[str, Any] = None,
        doc_id: Optional[str] = None
    ) -> str:
        import uuid
        doc_id = doc_id or str(uuid.uuid4())
        metadata = metadata or {}

        doc = Document(
            id=doc_id,
            content=content,
            metadata=metadata,
        )

        await self._vector_store.add_documents([doc])
        return doc_id

    async def ingest_batch(self, documents: List[Document]) -> List[str]:
        return await self._vector_store.add_documents(documents)

    async def retrieve(self, query: str, k: int = 10) -> RetrievalResult:
        import time
        start = time.time()

        embed_query = self._embedding.embed_query
        if inspect.iscoroutinefunction(embed_query):
            query_vector = await embed_query(query)
        else:
            query_vector = await asyncio.to_thread(embed_query, query)
        if inspect.isawaitable(query_vector):
            query_vector = await query_vector
        documents = await self._vector_store.similarity_search(query_vector, k=k)

        return RetrievalResult(
            query=query,
            documents=documents,
            total_count=len(documents),
            retrieval_time_ms=(time.time() - start) * 1000,
        )

    async def generate(
        self, 
        query: str, 
        k: int = 5,
        stream: bool = False
    ) -> Union[GenerationResult, AsyncGenerator[str, None]]:
        if self._inference.current_model is None:
            raise RuntimeError("No model loaded for RAG")

        rag = self._get_rag_instance(self._inference.current_model)

        if stream:
            async def stream_generator():
                queue = asyncio.Queue()
                sentinel = object()

                async def on_chunk(chunk):
                    await queue.put(chunk)

                async def run_generation():
                    try:
                        await rag.generate_answer(query, stream_callback=on_chunk)
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        await queue.put(error)
                    finally:
                        await queue.put(sentinel)

                task = asyncio.create_task(run_generation())
                try:
                    while True:
                        item = await queue.get()
                        if item is sentinel:
                            break
                        if isinstance(item, BaseException):
                            raise item
                        if item:
                            yield item
                    await task
                finally:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

            return stream_generator()

        import time
        start = time.time()
        result = await rag.generate_answer(query)
        answer = result.get("answer", "") if isinstance(result, dict) else str(result)
        return GenerationResult(
            answer=answer,
            sources=[],
            tokens_used=len(answer) // 3,
            generation_time_ms=(time.time() - start) * 1000,
        )

    async def delete(self, doc_id: str) -> bool:
        count = await self._vector_store.delete_documents([doc_id])
        return count > 0

    async def health_check(self) -> bool:
        return await self._vector_store.health_check()