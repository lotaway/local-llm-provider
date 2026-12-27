import asyncio
import json
import os
import sys
import uuid
from contextlib import suppress

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_providers import LocalLLModel
from clients.agents.runtime_factory import RuntimeFactory
from rag import LocalRAG


def test_agent_system():
    asyncio.run(_run_agent_system())


async def _run_agent_system():
    available_models = LocalLLModel.get_local_models()
    if not available_models:
        raise RuntimeError("No local models were discovered by the application model registry")

    llm = LocalLLModel.init_local_model()
    if llm.cur_model_name not in available_models:
        llm = LocalLLModel.init_local_model(available_models[0])

    gpu_available = torch.cuda.is_available()
    if os.getenv("LLP_REQUIRE_GPU") == "1" and not gpu_available:
        raise RuntimeError("GPU validation requested, but PyTorch reports no CUDA/ROCm device")

    if gpu_available:
        torch.cuda.synchronize()
        memory_before = torch.cuda.memory_allocated(0)
        device_name = torch.cuda.get_device_name(0)
    else:
        memory_before = None
        device_name = None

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

        required_tasks = [
            task for task in tasks
            if task.input.get("required", True) is not False
        ]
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

        if gpu_available:
            torch.cuda.synchronize()
            memory_after = torch.cuda.memory_allocated(0)
        else:
            memory_after = None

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
            "gpu_name": device_name,
            "gpu_memory_allocated_before": memory_before,
            "gpu_memory_allocated_after": memory_after,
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
