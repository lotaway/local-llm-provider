#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  printf '%s\n' "Python executable not found: $PYTHON" >&2
  exit 2
fi

if ! "$PYTHON" -m pytest --version >/dev/null 2>&1; then
  printf '%s\n' "pytest is not installed in the selected Python environment" >&2
  exit 2
fi

run_tests() {
  "$PYTHON" -m pytest -q "$@"
}

printf '\n%s\n' "=== Agent orchestration and lifecycle ==="
run_tests \
  tests/test_planning_agent.py \
  tests/test_agent_plan_validation.py \
  tests/test_orchestration_planning.py \
  tests/test_multi_agent_orchestrator.py \
  tests/test_agent_task_dag.py \
  tests/test_agent_task_dag_scheduler.py \
  tests/test_agent_task_dispatcher.py \
  tests/test_agent_task_context.py \
  tests/test_agent_result_aggregator.py \
  tests/test_agent_task_pending.py \
  tests/test_agent_task_cancellation.py \
  tests/test_task_failure_policy.py \
  tests/test_orchestration_scheduler_integration.py \
  tests/test_runtime_factory_orchestration.py \
  tests/test_runtime_orchestration_entry.py \
  tests/test_agent_runtime_cleanup.py

printf '\n%s\n' "=== Host API, authorization and recovery ==="
run_tests \
  tests/test_agent_host_api.py \
  tests/test_agent_host_boundaries.py \
  tests/test_runtime_factory_authorization.py \
  tests/test_orchestration_security.py \
  tests/test_agent_protocol.py \
  tests/test_agent_protocol_integration.py \
  tests/test_task_execution_lease.py \
  tests/test_runtime_worker_takeover.py \
  tests/test_runtime_worker_routing.py \
  tests/test_shared_run_store.py \
  tests/test_agent_run_store_versioning.py

printf '\n%s\n' "=== Agent resource limits ==="
bash scripts/test_agent_resource_limits.sh

if [[ "${LLP_RUN_REDIS_INTEGRATION:-0}" == "1" ]]; then
  if [[ -z "${REDIS_URL:-}" ]]; then
    printf '%s\n' "REDIS_URL is required when LLP_RUN_REDIS_INTEGRATION=1" >&2
    exit 2
  fi
  printf '\n%s\n' "=== Redis multi-client integration ==="
  run_tests \
    tests/test_global_concurrency_redis_integration.py \
    tests/test_runtime_worker_redis_integration.py \
    -k "independent_redis_clients_share_global_concurrency_capacity or independent_host_managers_resolve_and_fail_closed_on_shared_owner_lease"
fi

if [[ "${LLP_RUN_REAL_PLANNER_EVAL:-0}" == "1" ]]; then
  if [[ -z "${OPENAI_MODEL:-}" ]]; then
    printf '%s\n' "OPENAI_MODEL is required when LLP_RUN_REAL_PLANNER_EVAL=1" >&2
    exit 2
  fi
  printf '\n%s\n' "=== Real model Planner evaluation ==="
  "$PYTHON" scripts/planner_decision_eval.py \
    --base-url "${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}" \
    --model "$OPENAI_MODEL" \
    --api-key "${OPENAI_API_KEY:-}"
fi

if [[ "${LLP_RUN_LOCAL_AGENT_SMOKE:-0}" == "1" ]]; then
  printf '\\n%s\\n' "=== Real local model Agent execution ==="
  run_tests tests/test_agent_system.py
fi

if [[ "${LLP_RUN_GPU_CHECK:-0}" == "1" ]]; then
  printf '\n%s\n' "=== PyTorch accelerator check ==="
  "$PYTHON" -c 'import json, torch; available = torch.cuda.is_available(); device = torch.cuda.get_device_name(0) if available else None; result = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda, "accelerator_available": available, "device": device}; print(json.dumps(result, ensure_ascii=False)); assert available, "No PyTorch CUDA/ROCm accelerator is available"; value = torch.randn((512, 512), device="cuda"); result = value @ value; torch.cuda.synchronize(); assert torch.isfinite(result).all().item()'
fi

if [[ "${LLP_RUN_FULL_TEST_SUITE:-0}" == "1" ]]; then
  printf '\n%s\n' "=== Full pytest regression ==="
  run_tests
fi

printf '\n%s\n' "Agent test run completed"
