import os
from model_providers import ComfyUIProvider
from model_providers.multimodal_provider import MultimodalFactory
from rag import LocalRAG

comfyui_provider = ComfyUIProvider()
local_rag: LocalRAG | None = None
agent_runtime = None
permission_manager = None
context_storage = None
task_scheduler = None
molt_controller = None
molt_scheduler = None
molt_task_scheduler = None
tts_service = None
tts_regression_scheduler = None

MULTIMODAL_PROVIDER_URL = os.getenv("MULTIMODAL_PROVIDER_URL")
remote_multimodal_status = False
multimodal_model = None
default_vlm = os.getenv("PRELOAD_MULTIMODAL_MODEL")

from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)  # Rate limiter for API endpoints

if default_vlm is not None:
    multimodal_model = MultimodalFactory.get_model(default_vlm)
    multimodal_model.load_model()
