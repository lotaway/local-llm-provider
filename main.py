import os

import torch

# expandable_segments is broken on the ROCm/HIP allocator (torch 2.15 +
# rocm10.0): the model warmup allocation fails with hipErrorInvalidValue.
# Keep it for CUDA only and make sure a stale external config cannot leak in
# through the HIP allocator.
if getattr(torch.version, "hip", None):
    os.environ.pop("PYTORCH_HIP_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    JSONResponse,
    StreamingResponse,
    FileResponse,
    PlainTextResponse,
)
from fastapi.middleware.cors import CORSMiddleware

import uvicorn
import json
import httpx
import logging
from typing import cast
import asyncio
from contextlib import asynccontextmanager
from rag import LocalRAG

# import triton
# import triton.language as tl
from dotenv import load_dotenv
from slowapi.errors import RateLimitExceeded

load_dotenv()

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
from infrastructure.logging.sensitive_data_filter import install_sensitive_data_log_filter
install_sensitive_data_log_filter()
logger = logging.getLogger(__name__)

import globals as backend_globals
from model_providers import LocalLLModel
from model_providers.multimodal_provider import MultimodalFactory
from bootstrap.molt_factory import build_molt_controller, current_memory_repo
from services.molt_scheduler import MoltScheduler
from routers import version_router
from controllers.base_controller import router as base_router
from interfaces.http.routes.chat_routes import router as chat_router
from interfaces.http.routes.rag_routes import router as rag_router
from interfaces.http.routes.agent_routes import router as agent_router
from interfaces.http.routes.health_routes import router as health_router
from interfaces.http.routes.auth_routes import is_public_path, router as auth_router
from interfaces.http.request_limits import request_size_limit
import auth
from auth import get_multimodal_headers

limiter = backend_globals.limiter


async def check_multimodal_health():
    if not backend_globals.MULTIMODAL_PROVIDER_URL:
        return

    async with httpx.AsyncClient(trust_env=False) as client:
        while True:
            try:
                resp = await client.post(
                    f"{backend_globals.MULTIMODAL_PROVIDER_URL}/api/show",
                    headers=get_multimodal_headers(),
                    timeout=5,
                )
                if resp.status_code == 200 and resp.json().get("ok"):
                    backend_globals.remote_multimodal_status = True
                else:
                    backend_globals.remote_multimodal_status = False
            except Exception:
                backend_globals.remote_multimodal_status = False

            await asyncio.sleep(10)


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})


from schemas.agent_protocol import AgentProtocolException


def agent_protocol_exception_handler(request: Request, exc: AgentProtocolException):
    return exc.to_http_response()


async def init_molt_scheduler() -> None:
    """Init MOLT evolution scheduler (no-op cycles unless LEARNING is enabled)."""
    try:
        task_scheduler = backend_globals.task_scheduler
        if task_scheduler is None or not hasattr(task_scheduler, "submit"):
            from infrastructure.scheduling.async_scheduler import AsyncTaskScheduler

            task_scheduler = AsyncTaskScheduler()
        backend_globals.molt_task_scheduler = task_scheduler
        controller = build_molt_controller(current_memory_repo())
        backend_globals.molt_controller = controller
        controller.start()
        backend_globals.molt_scheduler = MoltScheduler(controller, task_scheduler=task_scheduler)
        await backend_globals.molt_scheduler.start()
    except Exception:
        logger.exception("Failed to start MOLT scheduler")


def init_tts_service() -> None:
    try:
        from bootstrap.tts_composition import build_tts_service
        from constants import TTS_REGRESSION_ENABLED
        from controllers.tts_controller import set_tts_service

        backend_globals.tts_service = build_tts_service()
        set_tts_service(backend_globals.tts_service)
        if TTS_REGRESSION_ENABLED:
            from services.tts_regression_scheduler import TTSRegressionScheduler

            scheduler = TTSRegressionScheduler(backend_globals.tts_service.run_regression)
            asyncio.create_task(scheduler.start())
            backend_globals.tts_regression_scheduler = scheduler
    except Exception as e:
        logger.error(f"Failed to init TTS service: {e}")


async def init_container_runtime() -> None:
    from bootstrap.container import initialize_container
    from infrastructure.config.settings import get_settings

    if not get_settings().container_enabled:
        return
    try:
        container = await initialize_container()
        scheduler = getattr(backend_globals, "tts_regression_scheduler", None)
        if scheduler is not None:
            scheduler.attach_task_scheduler(container.task_scheduler())
    except Exception:
        logger.exception("Failed to initialize dependency container")


async def shutdown_runtime() -> None:
    from bootstrap.container import shutdown_container
    await _stop_schedulers()
    try:
        from interfaces.http.routes.agent_routes import manager as agent_manager
        await agent_manager.shutdown()
    except Exception:
        logger.exception("Failed to shutdown agent run manager")
    _stop_mcp_connections()
    _unload_model()
    await shutdown_container()


async def _stop_schedulers() -> None:
    if backend_globals.task_scheduler:
        await backend_globals.task_scheduler.stop()
    if getattr(backend_globals, "tts_regression_scheduler", None):
        await backend_globals.tts_regression_scheduler.stop()
    if backend_globals.molt_scheduler:
        await backend_globals.molt_scheduler.stop()
    if backend_globals.molt_controller:
        backend_globals.molt_controller.stop()
    if getattr(backend_globals, "molt_task_scheduler", None):
        await backend_globals.molt_task_scheduler.shutdown(graceful=True)


def _stop_mcp_connections() -> None:
    from utils.mcp_loader import stop_all

    runtimes = []
    runtime = backend_globals.agent_runtime
    if runtime is not None:
        runtimes.append(runtime)
    try:
        from interfaces.http.routes.agent_routes import manager as agent_manager
        for record in getattr(agent_manager, "runs", {}).values():
            rt = record.get("runtime")
            if rt is not None:
                runtimes.append(rt)
    except Exception:
        pass
    seen = set()
    for rt in runtimes:
        rid = id(rt)
        if rid in seen:
            continue
        seen.add(rid)
        context = getattr(getattr(rt, "state", None), "context", {})
        registry = context.get("mcp_registry")
        if registry is not None:
            stop_all(registry)


def _unload_model() -> None:
    import model_providers

    if getattr(model_providers, "local_model", None):
        logger.info("Shutting down... unloading local model.")
        model_providers.local_model.unload_model()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.limiter = limiter
    # Startup
    if backend_globals.MULTIMODAL_PROVIDER_URL:
        asyncio.create_task(check_multimodal_health())
    PRELOAD_MODEL = os.getenv("PRELOAD_MODEL")
    if PRELOAD_MODEL:
        available_models = LocalLLModel.get_local_models()
        if PRELOAD_MODEL in available_models:
            logger.info(f"Preloading model: {PRELOAD_MODEL}")
            LocalLLModel.init_local_model(PRELOAD_MODEL).load_model()
        else:
            logger.error(
                f"PRELOAD_MODEL '{PRELOAD_MODEL}' not found in available models: {available_models}. Skipping preload."
            )
    PRE_INIT_RAG = os.getenv("PRE_INIT_RAG", "false").lower() == "true"
    if PRE_INIT_RAG:
        logger.info("PRE_INIT_RAG is enabled. Checking RAG databases...")
        # We need a model for LocalRAG. Use PRELOAD_MODEL or the first available one.
        rag_model_name = PRELOAD_MODEL
        if not rag_model_name:
            available_models = LocalLLModel.get_local_models()
            if available_models:
                rag_model_name = available_models[0]

        if rag_model_name:
            logger.info(f"Using model '{rag_model_name}' for RAG pre-initialization.")
            model = LocalLLModel.init_local_model(rag_model_name)
            backend_globals.local_rag = LocalRAG(model)
            # Use a task to not block startup if it takes long
            asyncio.create_task(backend_globals.local_rag.get_or_create_vectorstore())
        else:
            logger.warning(
                "PRE_INIT_RAG enabled but no models found to initialize RAG."
            )

    # Init Scheduler
    try:
        from services.task_scheduler import TaskScheduler

        backend_globals.task_scheduler = TaskScheduler()
        await backend_globals.task_scheduler.initialize()
        backend_globals.task_scheduler.start()
    except Exception as e:
        logger.error(f"Failed to start task scheduler: {e}")

    await init_molt_scheduler()
    init_tts_service()
    await init_container_runtime()
    from interfaces.http.routes.agent_routes import manager as agent_manager
    await agent_manager.startup()

    yield
    await shutdown_runtime()


app = FastAPI(lifespan=lifespan)
app.middleware("http")(request_size_limit)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
app.add_exception_handler(AgentProtocolException, agent_protocol_exception_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(rag_router)
app.include_router(agent_router)
app.include_router(health_router)
app.include_router(version_router)
app.include_router(base_router)
app.include_router(auth_router)


DEFAULT_MODEL_INFO = {
    "name": "unknown",
    "version": "1.0.0",
    "object": "model",
    "owned_by": "lotaway",
    "api_version": "v1",
}
VERSION = DEFAULT_MODEL_INFO["api_version"]


def _is_protected(path: str) -> bool:
    if path.startswith(f"/{VERSION}"):
        return True
    if path == "/mcp" or path.startswith("/mcp/"):
        return True
    return path.startswith("/auth/") and not is_public_path(path)


@app.middleware("http")
async def verify_admin_token(request: Request, call_next):
    if not _is_protected(request.url.path) or request.method == "OPTIONS":
        return await call_next(request)

    auth_header = request.headers.get("Authorization")
    if not auth_header:
        return JSONResponse(
            status_code=401, content={"detail": "Missing Authorization header"}
        )

    token = auth_header
    if token.startswith("Bearer "):
        token = token[7:]

    identity = auth.resolve_token(token)
    if not identity:
        return JSONResponse(
            status_code=401, content={"detail": "Invalid admin token"}
        )
    request.state.client_identity = identity

    return await call_next(request)


@app.get("/")
async def index():
    return "Hello, Local LLM Provider!"


@app.get("/manifest.json")
async def manifest():
    return FileResponse("manifest.json")


@app.get("/mcp")
@app.state.limiter.limit("30/minute")
async def query_rag(request: Request):
    query = request.query_params.get("query")
    if query is None:
        raise HTTPException(
            status_code=400, detail="Either query or request parameter is required"
        )

    try:
        if backend_globals.local_rag is None:
            local_model = LocalLLModel.init_local_model()
            backend_globals.local_rag = LocalRAG(local_model)
        result = await backend_globals.local_rag.generate_answer(query)

        if isinstance(result, str):
            return PlainTextResponse(result)

        async def event_stream():
            yield f"data: [DONE]{result}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    except json.JSONDecodeError as e:
        error_msg = (
            f"模型配置文件解析失败: {str(e)}\n\n"
            "可能的原因:\n"
            "1. Embedding 模型缓存文件损坏\n"
            "2. 模型下载不完整\n\n"
            "建议解决方案:\n"
            "1. 清理缓存: rm -rf ~/.cache/huggingface/hub\n"
            "2. 重新启动服务以重新下载模型\n"
            "3. 检查网络连接"
        )
        logger.error(f"错误: {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

    except ValueError as e:
        error_msg = f"配置错误: {str(e)}"
        logger.error(f"错误: {error_msg}")
        raise HTTPException(status_code=400, detail=error_msg)

    except RuntimeError as e:
        error_msg = f"运行时错误: {str(e)}"
        logger.error(f"错误: {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

    except Exception as e:
        error_msg = f"未知错误: {type(e).__name__} - {str(e)}"
        logger.error(f"错误: {error_msg}")
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=error_msg)

    return await backend_globals.comfyui_provider.proxy_request(request)


def test_kernel_lab_hip():
    import sys

    sys.path.append("./kernel_lab")
    from kernel_lab import add
    import torch

    a = torch.tensor([1, 2, 3, 4], dtype=torch.float32, device="cuda")
    b = torch.tensor([5, 6, 7, 8], dtype=torch.float32, device="cuda")
    result: torch.Tensor = add(a, b)
    expected = torch.tensor([6, 8, 10, 12], dtype=torch.float32, device="cuda")
    logger.error(f"test kernel lab result:{result} and expected:{expected}")
    assert torch.allclose(result, expected)


def main():
    import sys

    if "--stdio" in sys.argv:
        from adapters.stdio_adapter import run_stdio_server

        asyncio.run(run_stdio_server())
    else:
        default_port = 8434
        host = os.getenv("HOST", "0.0.0.0")
        port = os.getenv("PORT", default_port)
        try:
            port = int(port)
        except ValueError:
            port = default_port
        uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    # test_kernel_lab_hip()
    main()
