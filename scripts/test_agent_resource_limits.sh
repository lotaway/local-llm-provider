#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"

run_tests() {
  "$PYTHON" -m pytest "$@"
}

run_tests -q \
  tests/test_agent_task_dag_scheduler.py \
  tests/test_agent_llm_budget.py \
  tests/test_distributed_semaphore.py \
  tests/test_agent_task_observability.py \
  tests/test_runtime_factory_orchestration.py

run_tests -q tests/test_agent_host_api.py -k "run_orchestration_policy_reaches_runtime_through_http or run_request_accepts_bounded_orchestration_policy or run_request_rejects_invalid_orchestration_agent_policy"

if [[ "${LLP_RUN_REDIS_INTEGRATION:-0}" == "1" ]]; then
  if [[ -z "${REDIS_URL:-}" ]]; then
    printf '%s\n' "REDIS_URL is required when LLP_RUN_REDIS_INTEGRATION=1" >&2
    exit 2
  fi
  run_tests -q tests/test_global_concurrency_redis_integration.py tests/test_runtime_worker_redis_integration.py -k "independent_redis_clients_share_global_concurrency_capacity or independent_host_managers_resolve_and_fail_closed_on_shared_owner_lease"
fi

if [[ "${LLP_RUN_REAL_PLANNER_EVAL:-0}" == "1" ]]; then
  if [[ -z "${OPENAI_MODEL:-}" ]]; then
    printf '%s\n' "OPENAI_MODEL is required when LLP_RUN_REAL_PLANNER_EVAL=1" >&2
    exit 2
  fi
  "$PYTHON" scripts/planner_decision_eval.py \
    --base-url "${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1}" \
    --model "$OPENAI_MODEL" \
    --api-key "${OPENAI_API_KEY:-}"
fi

if [[ "${LLP_RUN_FULL_TEST_SUITE:-0}" == "1" ]]; then
  run_tests -q
fi
