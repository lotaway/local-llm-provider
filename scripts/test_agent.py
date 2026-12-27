import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.getenv("PYTHON", sys.executable)


def run(title, *args):
    print(f"\n=== {title} ===", flush=True)
    subprocess.run([PYTHON, *args], cwd=ROOT, check=True)


def pytest(*paths, extra=()):
    run("pytest", "-m", "pytest", "-q", *paths, *extra)


def main():
    if not (ROOT / "pyproject.toml").is_file():
        raise RuntimeError("Run this script from a valid project checkout")

    run("Python environment", "-c", "import pytest")

    pytest(
        "tests/test_planning_agent.py",
        "tests/test_agent_plan_validation.py",
        "tests/test_orchestration_planning.py",
        "tests/test_multi_agent_orchestrator.py",
        "tests/test_agent_task_dag.py",
        "tests/test_agent_task_dag_scheduler.py",
        "tests/test_agent_task_dispatcher.py",
        "tests/test_agent_task_context.py",
        "tests/test_agent_result_aggregator.py",
        "tests/test_agent_task_pending.py",
        "tests/test_agent_task_cancellation.py",
        "tests/test_task_failure_policy.py",
        "tests/test_orchestration_scheduler_integration.py",
        "tests/test_runtime_factory_orchestration.py",
        "tests/test_runtime_orchestration_entry.py",
        "tests/test_agent_runtime_cleanup.py",
    )

    pytest(
        "tests/test_agent_host_api.py",
        "tests/test_agent_host_boundaries.py",
        "tests/test_runtime_factory_authorization.py",
        "tests/test_orchestration_security.py",
        "tests/test_agent_protocol.py",
        "tests/test_agent_protocol_integration.py",
        "tests/test_task_execution_lease.py",
        "tests/test_runtime_worker_takeover.py",
        "tests/test_runtime_worker_routing.py",
        "tests/test_shared_run_store.py",
        "tests/test_agent_run_store_versioning.py",
    )

    pytest(
        "tests/test_agent_task_dag_scheduler.py",
        "tests/test_agent_llm_budget.py",
        "tests/test_distributed_semaphore.py",
        "tests/test_agent_task_observability.py",
        "tests/test_runtime_factory_orchestration.py",
    )
    pytest(
        "tests/test_agent_host_api.py",
        extra=("-k", "run_orchestration_policy_reaches_runtime_through_http or run_request_accepts_bounded_orchestration_policy or run_request_rejects_invalid_orchestration_agent_policy"),
    )

    if os.getenv("LLP_RUN_REDIS_INTEGRATION") == "1":
        if not os.getenv("REDIS_URL"):
            raise RuntimeError("REDIS_URL is required when LLP_RUN_REDIS_INTEGRATION=1")
        pytest(
            "tests/test_global_concurrency_redis_integration.py",
            "tests/test_runtime_worker_redis_integration.py",
            extra=("-k", "independent_redis_clients_share_global_concurrency_capacity or independent_host_managers_resolve_and_fail_closed_on_shared_owner_lease"),
        )

    if os.getenv("LLP_RUN_REAL_PLANNER_EVAL") == "1":
        model = os.getenv("OPENAI_MODEL")
        if not model:
            raise RuntimeError("OPENAI_MODEL is required when LLP_RUN_REAL_PLANNER_EVAL=1")
        run(
            "Real model Planner evaluation",
            "scripts/planner_decision_eval.py",
            "--base-url",
            os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            "--model",
            model,
            "--api-key",
            os.getenv("OPENAI_API_KEY", ""),
        )

    if os.getenv("LLP_RUN_LOCAL_AGENT_SMOKE") == "1":
        pytest("tests/test_agent_system.py")

    if os.getenv("LLP_RUN_GPU_CHECK") == "1":
        run(
            "PyTorch accelerator check",
            "-c",
            "import json, torch; available = torch.cuda.is_available(); device = torch.cuda.get_device_name(0) if available else None; print(json.dumps({'torch': torch.__version__, 'hip': torch.version.hip, 'cuda': torch.version.cuda, 'accelerator_available': available, 'device': device}, ensure_ascii=False)); assert available, 'No PyTorch CUDA/ROCm accelerator is available'; value = torch.randn((512, 512), device='cuda'); result = value @ value; torch.cuda.synchronize(); assert torch.isfinite(result).all().item()",
        )

    if os.getenv("LLP_RUN_FULL_TEST_SUITE") == "1":
        pytest()

    print("\nAgent test run completed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Test command failed with exit code {error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode)
    except Exception as error:
        print(f"Test setup failed: {error}", file=sys.stderr)
        raise SystemExit(2)
