import asyncio
import json
import os
import sys
import uuid
from contextlib import suppress

import pytest
torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_providers import LocalLLModel
from clients.agents.runtime_factory import RuntimeFactory
from rag import LocalRAG
from utils.device import get_device_name, get_optimal_device


def _accelerator_snapshot(device):
    try:
        if device.type == "cuda":
            torch.cuda.synchronize()
            return torch.cuda.memory_allocated(0)
        if device.type == "mps":
            torch.mps.synchronize()
            return torch.mps.current_allocated_memory()
    except (AttributeError, RuntimeError):
        return None
    return None


def _engine_accelerator_evidence(engine, device):
    if device.type == "cpu":
        return "cpu"
    if engine.model_type == "transformers":
        model = getattr(engine, "model", None)
        if model is not None and any(
            parameter.device.type == device.type
            for parameter in model.parameters()
        ):
            return "model_parameters_on_accelerator"
        return "model_parameters_not_on_accelerator"
    if engine.model_type == "gguf":
        return "gpu_layer_offload_configured" if getattr(engine, "n_gpu_layers", 0) != 0 else "gpu_layer_offload_disabled"
    if engine.model_type == "vllm":
        if device.type == "cuda" and getattr(engine, "_initialized", False):
            return "gpu_engine_initialized"
        return "gpu_engine_not_initialized"
    return "unverified"


@pytest.mark.agent
@pytest.mark.llm
@pytest.mark.e2e
@pytest.mark.agent
@pytest.mark.llm
@pytest.mark.e2e
def test_agent_system():
    asyncio.run(_run_agent_system())


async def _run_agent_system():
    available_models = LocalLLModel.get_local_models()
    if not available_models:
        pytest.skip("No local model is available in the application model registry")

    llm = LocalLLModel.init_local_model()
    if llm.cur_model_name not in available_models:
        llm = LocalLLModel.init_local_model(available_models[0])

    device = get_optimal_device()
    gpu_available = device.type != "cpu"
    memory_before = _accelerator_snapshot(device)
    device_name = get_device_name(device) if gpu_available else None

    runtime = None
    try:
        rag = LocalRAG(llm, use_hybrid_search=True, use_reranking=True)
        runtime = RuntimeFactory.create_with_all_agents(
            llm,
            rag_instance=rag,
            max_iterations=20,
        )

        query = (
            "主 Agent 必须拆分并执行以下三个相互独立的子任务："
            "子任务一计算 17 乘以 19；"
            "子任务二计算 23 乘以 29；"
            "子任务三计算 31 乘以 37。"
            "三个子任务全部完成后，汇总各自结果并计算总和。"
            "最终答案必须列出三个乘积以及总和 2137。"
        )
        state = await runtime.execute(
            query,
            initial_context={
                "run_id": str(uuid.uuid4()),
                "session_id": f"agent-system-test-{uuid.uuid4()}",
            },
        )

        assert state.status.value == "completed", state.error_message or state.status.value
        assert isinstance(state.final_result, str) and state.final_result.strip()
        normalized_result = state.final_result.replace(",", "").replace("，", "")
        assert "2137" in normalized_result, state.final_result
        assert state.final_meta.get("orchestrated") is True

        dag = runtime.orchestrator.dag
        tasks = list(dag.tasks)
        assert len(tasks) >= 2, f"Expected delegated child tasks, got {len(tasks)}"
        assert all(task.agent_name in runtime.agents for task in tasks)

        required_tasks = [task for task in tasks if task.required]
        failed_tasks = [
            {
                "task_id": task.task_id,
                "agent": task.agent_name,
                "status": getattr(task.status, "value", task.status),
                "error": task.error,
            }
            for task in required_tasks
            if getattr(task.status, "value", task.status) != "succeeded"
        ]
        assert required_tasks and not failed_tasks, json.dumps(failed_tasks, ensure_ascii=False)

        assert llm.engine is not None

        memory_after = _accelerator_snapshot(device)
        accelerator_evidence = _engine_accelerator_evidence(llm.engine, device)
        if gpu_available:
            assert accelerator_evidence in {
                "model_parameters_on_accelerator",
                "gpu_layer_offload_configured",
                "gpu_engine_initialized",
            }, (
                f"No supported accelerator execution evidence was found for the selected inference engine: "
                f"engine={llm.engine.model_type}, device={device}"
            )

        model = getattr(llm.engine, "model", None)
        model_device = getattr(model, "device", None) or getattr(llm.engine, "device", None)
        capabilities = runtime.state.context.get("capabilities", [])

        print(json.dumps({
            "status": state.status.value,
            "model": llm.cur_model_name,
            "available_models": available_models,
            "engine": type(llm.engine).__name__,
            "model_device": str(model_device) if model_device is not None else None,
            "gpu_available": gpu_available,
            "accelerator_device": str(device),
            "accelerator_name": device_name,
            "accelerator_execution_evidence": accelerator_evidence,
            "pytorch_accelerator_memory_allocated_before": memory_before,
            "pytorch_accelerator_memory_allocated_after": memory_after,
            "capability_count": len(capabilities),
            "task_count": len(tasks),
            "tasks": [
                {
                    "task_id": task.task_id,
                    "agent": task.agent_name,
                    "status": getattr(task.status, "value", task.status),
                    "dependencies": list(task.dependencies),
                }
                for task in tasks
            ],
            "final_result": state.final_result,
        }, ensure_ascii=False, indent=2))
    finally:
        try:
            if runtime is not None:
                await runtime.aclose()
        finally:
            task = llm.task
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            llm.unload_model()


if __name__ == "__main__":
    test_agent_system()
