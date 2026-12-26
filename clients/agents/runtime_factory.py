import logging
import math
import os
from typing import List, Dict, Any, Optional, Mapping
from .agent_runtime import AgentRuntime
from application.conversation.session_context import SessionContextService
from constants import DATA_PATH
from schemas.capability import Capability, CapabilityKind
from schemas.permission import SafetyLevel, normalize_safety_level

MCP_LOAD_FAILURES = (ImportError, OSError, ValueError, TypeError, AttributeError)


class RuntimeFactory:
    @staticmethod
    def create_with_all_agents(
        llm_model: Any,
        rag_instance: Any = None,
        permission_manager: Any = None,
        max_iterations: int = 100,
        context_storage: Any = None,
        session_id: Optional[str] = None,
        trace_collector: Any = None,
        session_context_service: Optional[SessionContextService] = None,
        model_registry: Dict[str, Any] = None,
        model_costs: Dict[str, float] = None,
        max_cost_usd: float = None,
    ) -> AgentRuntime:
        rag = RuntimeFactory._ensure_rag(llm_model, rag_instance)
        perm = RuntimeFactory._ensure_permission_manager(permission_manager)

        runtime = RuntimeFactory._build_runtime_instance(
            llm_model, max_iterations, context_storage, session_id, rag,
            session_context_service,
        )

        return RuntimeFactory._initialize_runtime(
            runtime, trace_collector, llm_model, rag, perm,
            model_registry, model_costs, max_cost_usd,
        )

    @staticmethod
    def _initialize_runtime(runtime, trace_collector, llm_model, rag, perm, model_registry=None, model_costs=None, max_cost_usd=None):
        try:
            if trace_collector:
                runtime.set_trace_collector(trace_collector)
            RuntimeFactory._register_agents(runtime, llm_model, rag, perm)
            RuntimeFactory._setup_llm_runtime(runtime, llm_model, rag, model_registry, model_costs, max_cost_usd, trace_collector)
            RuntimeFactory._setup_context(runtime, perm)
            RuntimeFactory._setup_orchestration(runtime, llm_model, perm)
            runtime.initialize()
            return runtime
        except Exception:
            runtime.close()
            raise

    @staticmethod
    def _build_runtime_instance(
        llm, max_iters, storage, session_id, rag,
        session_context_service: Optional[SessionContextService],
    ) -> AgentRuntime:
        from services.feedback_judge import FeedbackJudge

        return AgentRuntime(
            llm,
            max_iterations=max_iters,
            context_storage=storage,
            session_id=session_id,
            feedback_judge=FeedbackJudge(),
            evolution_dispatcher=RuntimeFactory._evolution_dispatcher(rag, llm),
            session_context_service=session_context_service,
        )

    @staticmethod
    def _evolution_dispatcher(rag, llm):
        from bootstrap.molt_dependencies import build_memory_tiers
        from services.evolution_dispatcher import EvolutionDispatcher
        from services.skill_researcher import SkillResearcher, SkillCreatorBridge
        from skills import registry

        tiers = build_memory_tiers(rag)
        return EvolutionDispatcher(
            memory_repo=getattr(rag, "mongo_repo", None),
            skill_researcher=SkillResearcher(llm),
            skill_creator=SkillCreatorBridge(registry),
            sensory_cache=tiers.sensory_cache,
            working_memory=tiers.working_memory,
        )

    @staticmethod
    def _ensure_rag(llm, instance):
        if instance is not None:
            return instance
        from rag import LocalRAG

        return LocalRAG(llm, data_path=DATA_PATH)

    @staticmethod
    def _ensure_permission_manager(pm):
        if pm is not None:
            return pm
        from permission_manager import PermissionManager
        from schemas.permission import SafetyLevel

        return PermissionManager(human_approval_threshold=SafetyLevel.HIGH)

    @staticmethod
    def _register_agents(runtime, llm, rag, perm):
        RuntimeFactory._register_core(runtime, llm)
        RuntimeFactory._register_tasks(runtime, llm, rag, perm)

    @staticmethod
    def _register_core(runtime, llm):
        from .qa_agent import QAAgent
        from .planning_agent import PlanningAgent
        from .router_agent import RouterAgent
        from .verification_agent import VerificationAgent
        from .risk_agent import RiskAgent, RiskLevel
        from .error_handler_agent import ErrorHandlerAgent

        runtime.register_agent("qa", QAAgent(llm))
        runtime.register_agent("planning", PlanningAgent(llm))
        runtime.register_agent("router", RouterAgent(llm))
        runtime.register_agent("verification", VerificationAgent(llm))
        runtime.register_agent("risk", RiskAgent(llm, risk_threshold=RiskLevel.HIGH))
        runtime.register_agent("error_handler", ErrorHandlerAgent(llm))

    @staticmethod
    def _register_tasks(runtime, llm, rag, perm):
        from .task_agents.llm_agent import LLMTaskAgent
        from .task_agents.rag_agent import RAGTaskAgent
        from .task_agents.mcp_agent import MCPTaskAgent

        runtime.register_agent("task_llm", LLMTaskAgent(llm))
        runtime.register_agent("task_rag", RAGTaskAgent(llm, rag_instance=rag))
        from .task_agents.skill_agent import SkillTaskAgent
        skill_agent = SkillTaskAgent(llm)
        skill_agent.permission_manager = perm
        runtime.register_agent("task_skill", skill_agent)

        mcp = MCPTaskAgent(llm)
        mcp.permission_manager = perm
        runtime.register_agent("task_mcp", mcp)

        from .task_agents.figma_agent import FigmaRestAgent

        figma = FigmaRestAgent(llm)
        figma.configure_permissions(perm)
        from application.runtime.resource_lock import get_global_resource_lock_manager
        resource_locks = get_global_resource_lock_manager()
        for agent in (mcp, figma, skill_agent):
            agent.require_run_identity = True
            agent.resource_lock_manager = resource_locks
        runtime.register_agent("task_figma", figma)

        RuntimeFactory._load_mcp(mcp, runtime)

    @staticmethod
    def _load_mcp(mcp, runtime):
        registry = None
        try:
            from utils.mcp_loader import MCPConnectionRegistry, load_from_env

            registry = MCPConnectionRegistry()
            runtime.state.context["mcp_registry"] = registry
            load_from_env(mcp, registry)
        except Exception as error:
            if registry is not None:
                from utils.mcp_loader import stop_all
                stop_all(registry)
            runtime.state.context.pop("mcp_registry", None)
            if not isinstance(error, MCP_LOAD_FAILURES):
                raise
            logging.getLogger(__name__).error(
                "Failed to load MCP tools into runtime context (%s)",
                type(error).__name__,
                extra={"error_type": type(error).__name__},
            )
        runtime.state.context["available_mcp_tools"] = mcp.get_available_tools()

    @staticmethod
    def _setup_llm_runtime(runtime, llm, rag, model_registry, model_costs, max_cost_usd, trace_collector=None):
        from application.runtime.llm_budget import AdaptiveTokenCounter, LLMCallBudget
        from application.runtime.llm_model_router import LLMModelRouter
        from application.runtime.quota_ledger import get_quota_ledger

        default_id = RuntimeFactory._model_id(llm)
        models = dict(model_registry or {})
        models.setdefault(default_id, llm)
        router = LLMModelRouter(models, default_id)
        rates = {key: value for key, value in (model_costs or {}).items() if key in models}
        from application.runtime.task_observability import TaskObservability
        sink = getattr(trace_collector, "record_task_event", None)
        observability = TaskObservability(sink if callable(sink) else None)

        async def llm_wait_sink(reason_code, event_type="llm_waiting", wait_ms=None):
            from application.runtime.task_observability import TASK_TRACE_CONTEXT
            metadata = {"reason_code": reason_code}
            if wait_ms is not None:
                metadata["wait_ms"] = round(wait_ms, 2)
            await observability.emit_context(
                event_type,
                TASK_TRACE_CONTEXT.get(),
                **metadata,
            )

        quota_ledger = get_quota_ledger()
        budget = LLMCallBudget(
            AdaptiveTokenCounter(router),
            allowed_model_ids=router.allowed_model_ids,
            max_requests=RuntimeFactory._bounded_env_int("MAX_LLM_REQUESTS_PER_RUN", 40, 1000),
            max_total_tokens=RuntimeFactory._bounded_env_int("MAX_LLM_TOKENS_PER_RUN", 32768, 131072),
            max_concurrency=RuntimeFactory._bounded_env_int("MAX_LLM_CONCURRENCY_PER_RUN", 4, 64),
            max_output_tokens=RuntimeFactory._bounded_env_int("MAX_LLM_OUTPUT_TOKENS", 2048, 16384),
            timeout_seconds=RuntimeFactory._bounded_env_float("LLM_CALL_TIMEOUT_SECONDS", 120.0, 600.0),
            max_cost=max_cost_usd,
            cost_per_1k_tokens=rates or None,
            metric_sink=observability.record_llm_metric,
            quota_ledger=quota_ledger,
            wait_sink=llm_wait_sink,
        )
        runtime.quota_ledger = quota_ledger
        runtime.set_llm_budget(budget, router)
        runtime.task_observability = observability
        rag.model_router = router
        rag.llm_budget = budget
        runtime.state.context["default_model_id"] = default_id

    @staticmethod
    def _bounded_env_int(name, default, maximum):
        try:
            value = int(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            value = default
        return min(max(value, 1), maximum)

    @staticmethod
    def _bounded_env_float(name, default, maximum):
        try:
            value = float(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            value = default
        if not 0 < value <= maximum:
            value = default
        return value

    @staticmethod
    def _model_id(model):
        for name in ("model_id", "model_name", "model"):
            value = getattr(model, name, None)
            if isinstance(value, str) and value.strip():
                return value
        return type(model).__name__

    @staticmethod
    def _setup_context(runtime, perm):
        from skills import init_skills, registry

        init_skills()
        run_registry = registry.create_run_scope(runtime.state.context.get("authorized_capabilities"))
        runtime.skill_registry = run_registry
        from application.runtime.resource_lock import get_global_resource_lock_manager
        skill_agent = runtime.agents.get("task_skill")
        if skill_agent is not None:
            skill_agent.configure_registry(
                run_registry, perm, get_global_resource_lock_manager()
            )
        skills = run_registry.list_skills()
        runtime.state.context["available_skills"] = [s.to_dict() for s in skills]
        runtime.state.context["skill_load_errors"] = list(run_registry.load_errors())

        caps = RuntimeFactory._build_capabilities(
            skills, runtime.agents.get("task_mcp"), perm, runtime.agents.get("task_figma"),
            runtime.state.context.get("authorized_capabilities"),
        )
        runtime.state.context["available_mcp_tools"] = [
            capability["name"] for capability in caps
            if capability.get("kind") == CapabilityKind.MCP.value
        ]
        runtime.state.context["available_figma_tools"] = [
            capability["name"] for capability in caps
            if capability.get("kind") == CapabilityKind.REST.value
        ]
        runtime.state.context["capabilities"] = caps
        runtime.state.context["planning_hints"] = {"capabilities": caps}
        runtime.state.context["planning_policy"] = {
            "allowed_agent_types": ["llm", "rag", "mcp", "rest", "skill"],
            "max_tasks": 12,
            "max_dependencies": 36,
            "max_dependency_depth": 8,
            "max_total_timeout_seconds": 1800,
            "max_task_timeout_seconds": 600,
            "max_total_attempts": 24,
            "max_repair_attempts": 1,
            "automatic_delegation": {
                "always_delegate_operations": [
                    "compile",
                    "build",
                    "package",
                    "test",
                    "static_analysis",
                    "lint",
                    "benchmark",
                    "parse",
                    "source_analysis",
                    "batch_processing",
                    "long_running_retrieval",
                    "crawl",
                    "download",
                    "index",
                ],
                "single_task_delegation": True,
                "parallelize_independent_tasks": True,
                "await_required_results_before_completion": True,
            },
            "allowed_model_ids": list(runtime.model_router.allowed_model_ids),
        }
        from application.runtime.tool_call_budget import ToolCallBudget
        runtime.tool_call_budget = ToolCallBudget(
            RuntimeFactory._bounded_env_int("MAX_TOOL_CALLS_PER_RUN", 100, 10000),
            quota_ledger=getattr(runtime, "quota_ledger", None),
        )
        for agent in runtime.agents.values():
            setattr(agent, "tool_call_budget", runtime.tool_call_budget)
        runtime.state.context["llm_budget_policy"] = {
            "max_requests": 40,
            "max_total_tokens": 32768,
            "max_concurrency": 4,
            "max_output_tokens": 2048,
            "timeout_seconds": 120,
            "max_cost_usd": None,
        }
        RuntimeFactory._setup_orchestration_policy(runtime)
        runtime.state.context["runtime_environment_version"] = "1"

    @staticmethod
    def _setup_orchestration_policy(runtime):
        max_tasks = RuntimeFactory._bounded_env_int("AGENT_ORCHESTRATION_MAX_TASKS", 12, 128)
        max_parallel_tasks = min(
            RuntimeFactory._bounded_env_int("AGENT_ORCHESTRATION_MAX_PARALLEL_TASKS", 4, 64),
            max_tasks,
        )
        max_parallel_tasks_per_agent = min(
            RuntimeFactory._bounded_env_int("AGENT_ORCHESTRATION_MAX_PARALLEL_PER_AGENT", 2, 64),
            max_parallel_tasks,
        )
        allowed_agent_names = tuple(
            name.strip()
            for name in os.getenv("AGENT_ORCHESTRATION_ALLOWED_AGENTS", "").split(",")
            if name.strip()
        )
        runtime.state.context["orchestration_policy"] = {
            "max_tasks": max_tasks,
            "max_parallel_tasks": max_parallel_tasks,
            "max_parallel_tasks_per_agent": max_parallel_tasks_per_agent,
            "allowed_agent_names": allowed_agent_names or None,
            "max_replans": RuntimeFactory._bounded_env_int("AGENT_ORCHESTRATION_MAX_REPLANS", 1, 10),
            "max_validation_repairs": RuntimeFactory._bounded_env_int("AGENT_ORCHESTRATION_MAX_VALIDATION_REPAIRS", 1, 10),
            "total_timeout_seconds": RuntimeFactory._bounded_env_float(
                "AGENT_ORCHESTRATION_TOTAL_TIMEOUT_SECONDS", 300.0, 3600.0
            ),
        }

    @staticmethod
    def _setup_orchestration(runtime, llm_model, permission_manager):
        from application.orchestration import AgentTaskDispatcher, MultiAgentOrchestrator
        from application.runtime.resource_lock import get_global_resource_lock_manager
        from application.runtime.task_result_aggregator import (
            TaskResultAggregator,
            VerificationExecutionError,
        )
        from application.runtime.llm_budget import LLMBudgetExceededError
        from clients.agents.planning_agent import PlanningAgent

        planning_agent = runtime.agents.get("planning") or PlanningAgent(llm_model)
        planning_agent.llm_budget = runtime.llm_budget
        planning_agent.model_router = runtime.model_router
        runtime.orchestration_planning_agent = planning_agent

        async def planner(request):
            from application.runtime.task_observability import TASK_TRACE_CONTEXT
            context = dict(request.runtime_context)
            token = TASK_TRACE_CONTEXT.set({
                "run_id": request.run_id,
                "session_id": request.session_id,
                "agent_name": "planning",
            })
            try:
                return await planning_agent.execute(
                    request.original_query,
                    context,
                    {},
                )
            finally:
                TASK_TRACE_CONTEXT.reset(token)

        def bind():
            run_id = str(runtime.state.context.get("run_id") or "").strip()
            session_id = str(runtime.state.context.get("session_id") or runtime.session_id or "").strip() or run_id
            if not run_id:
                runtime.orchestrator = None
                runtime.orchestration_dispatcher = None
                runtime.orchestration_result_aggregator = None
                return None
            snapshot = runtime.state.context.get("context_snapshot_obj")
            runtime_context = dict(runtime.state.context)
            worker_id = os.getenv("AGENT_HOST_WORKER_ID", "").strip()
            task_execution_lease_store = None
            lease_seconds = max(
                5,
                RuntimeFactory._bounded_env_int(
                    "AGENT_TASK_EXECUTION_LEASE_SECONDS", 30, 3600
                ),
            )
            if worker_id and os.getenv("AGENT_HOST_PUBLIC_URL", "").strip():
                from application.runtime.task_execution_lease import get_redis_task_execution_lease_store

                task_execution_lease_store = get_redis_task_execution_lease_store()
            dispatcher = AgentTaskDispatcher(
                run_id=run_id,
                agents=dict(runtime.agents),
                session_id=session_id,
                runtime_context=runtime_context,
                context_snapshot=snapshot,
                llm_budget=runtime.llm_budget,
                model_router=runtime.model_router,
                authorization_checker=lambda task, ctx: RuntimeFactory._task_authorized(task, ctx, permission_manager),
                task_execution_lease_store=task_execution_lease_store,
                worker_id=worker_id,
                task_execution_lease_seconds=lease_seconds,
                run_owner_epoch=int(getattr(runtime, "runtime_owner_epoch", 1) or 1),
            )
            orchestrator = MultiAgentOrchestrator(
                planner=planner,
                dispatcher=dispatcher,
                pending_registry=runtime.task_pending_registry,
                observability=runtime.task_observability,
                resource_locks=get_global_resource_lock_manager(),
                session_id=session_id,
                state_persister=runtime._persist_orchestration_checkpoint,
            )
            runtime.orchestrator = orchestrator
            runtime.orchestration_dispatcher = dispatcher
            policy = runtime.state.context.get("orchestration_policy") or {}
            verification_enabled = os.getenv(
                "AGENT_ORCHESTRATION_VERIFICATION_ENABLED", "false"
            ).strip().lower() in {"1", "true", "yes", "on"}
            quality_evaluator = None
            if verification_enabled:
                verification_agent = runtime.agents.get("verification")
                if verification_agent is None or not callable(getattr(verification_agent, "execute", None)):
                    raise RuntimeError("orchestration verification is enabled but VerificationAgent is unavailable")

                async def quality_evaluator(value, task):
                    verification_context = {
                        "original_query": str(
                            runtime.state.context.get("original_query")
                            or runtime.state.context.get("initial_input")
                            or ""
                        ),
                        "current_task": {
                            "task_id": task.task_id,
                            "agent_name": task.agent_name,
                            "description": str(task.input.get("description") or ""),
                            "output_schema": dict(task.output_schema),
                        },
                    }
                    result = await verification_agent.execute(value, verification_context, {})
                    status = getattr(getattr(result, "status", None), "value", getattr(result, "status", None))
                    reports = verification_context.get("verifications")
                    if not isinstance(reports, list) or not reports:
                        metadata = getattr(result, "metadata", None)
                        error_type = metadata.get("error_type") if isinstance(metadata, Mapping) else None
                        if error_type == "LLMBudgetExceededError":
                            raise LLMBudgetExceededError("verification_budget_exhausted")
                        raise VerificationExecutionError("verification_execution_failed")
                    report = reports[-1]
                    if not isinstance(report, Mapping):
                        raise VerificationExecutionError("verification_report_invalid")
                    if status != "success" or report.get("is_valid") is not True or report.get("needs_retry") is True:
                        return 0.0
                    return report.get("quality_score")

            runtime.orchestration_result_aggregator = TaskResultAggregator(
                dispatcher.result_loader(),
                quality_evaluator=quality_evaluator,
                min_quality=RuntimeFactory._bounded_env_float(
                    "AGENT_ORCHESTRATION_MIN_QUALITY", 0.7, 1.0
                ),
                max_replans=int(policy.get("max_replans", 1)),
            )
            return orchestrator

        runtime._orchestration_binder = bind
        bind()

    @staticmethod
    def _task_authorized(task, runtime_context, permission_manager):
        permission = task.input.get("permission")
        capability_id = task.input.get("capability_id")
        tool_name = task.input.get("tool_name")
        authorized = runtime_context.get("authorized_capabilities")
        bound = next(
            (
                item for item in (runtime_context.get("capabilities") or ())
                if isinstance(item, Mapping) and str(item.get("id") or "") == str(capability_id or "")
            ),
            None,
        )
        required_capability = task.input.get("required_capability")
        if required_capability and bound and required_capability not in {
            str(capability_id),
            bound.get("name"),
            bound.get("permission"),
            *(bound.get("capability_aliases") or ()),
        }:
            return False
        aliases = bound.get("capability_aliases") or () if bound else ()
        candidates = {
            str(value)
            for value in (
                permission,
                capability_id,
                tool_name,
                required_capability,
                bound.get("name") if bound else None,
                *aliases,
            )
            if value
        }
        if authorized is not None and candidates:
            if not isinstance(authorized, (list, tuple, set)):
                return False
            authorized_set = {str(item) for item in authorized}
            if "*" not in authorized_set and not candidates.intersection(authorized_set):
                return False
        if not isinstance(permission, str) or not permission.strip() or permission_manager is None:
            return True
        check = permission_manager.check_permission(permission)
        if isinstance(check, Mapping):
            return bool(check.get("allowed", False) or check.get("needs_human", False))
        return bool(check)

    @staticmethod
    def _build_capabilities(skills, mcp_agent, perm, rest_agent=None, authorized_capabilities=None) -> List[Dict]:
        caps = []
        for skill in skills:
            for tool in skill.tools:
                capability = RuntimeFactory._skill_to_cap(skill, tool, authorized_capabilities)
                if capability:
                    caps.append(capability)

        if mcp_agent:
            for t_name, tool in mcp_agent.tools.items():
                if not RuntimeFactory._tool_authorized(t_name, tool, "mcp", authorized_capabilities):
                    continue
                caps.append(RuntimeFactory._mcp_to_cap(t_name, tool, perm))
        if rest_agent:
            for t_name, tool in rest_agent.tools.items():
                if not RuntimeFactory._tool_authorized(t_name, tool, "rest", authorized_capabilities):
                    continue
                execution_mode = str(tool.get("execution_mode") or "normal").strip().lower()
                if execution_mode not in {"normal", "long_running", "interactive"}:
                    execution_mode = "normal"
                estimated_duration = tool.get("estimated_duration_seconds")
                if (
                    isinstance(estimated_duration, bool)
                    or not isinstance(estimated_duration, (int, float))
                    or not math.isfinite(estimated_duration)
                    or estimated_duration <= 0
                ):
                    estimated_duration = None
                caps.append(Capability(
                    id=f"rest.{t_name}",
                    kind=CapabilityKind.REST,
                    name=t_name,
                    description=tool.get("description", t_name),
                    input_schema=tool.get("input_schema", {}),
                    safety_level=normalize_safety_level(tool.get("safety_level") or "UNKNOWN"),
                    permission=tool.get("permission"),
                    capability_aliases=list(tool.get("capability_aliases") or []),
                    requires_approval=tool.get("effect") != "read",
                    execution_mode=execution_mode,
                    requires_wait=tool.get("requires_wait") is True,
                    estimated_duration_seconds=estimated_duration,
                ).to_dict())
        return caps

    @staticmethod
    def _tool_authorized(name, tool, transport, authorized_capabilities=None) -> bool:
        if authorized_capabilities is None:
            return True
        if not isinstance(authorized_capabilities, (list, tuple, set)):
            return False
        authorized = set(authorized_capabilities)
        if "*" in authorized:
            return True
        candidates = {
            name,
            f"{transport}.{name}",
            tool.get("permission"),
        }
        candidates.update(tool.get("capability_aliases") or [])
        return bool({item for item in candidates if isinstance(item, str)} & authorized)

    @staticmethod
    def _skill_to_cap(skill, tool, authorized_capabilities=None) -> Dict | None:
        required = set(skill.required_permissions) | set(tool.required_permissions)
        if authorized_capabilities is not None and (
            not isinstance(authorized_capabilities, (list, tuple, set))
            or any(not isinstance(item, str) or not item.strip() for item in authorized_capabilities)
        ):
            raise ValueError("authorized skill capabilities must be non-empty strings")
        authorized = None if authorized_capabilities is None else set(authorized_capabilities)
        if authorized is not None and "*" not in authorized and required and not required.issubset(authorized):
            return None
        if authorized is not None and "*" not in authorized and not required:
            if skill.stable_id not in authorized and f"{skill.stable_id}.{tool.name}" not in authorized:
                return None
        permission = (tool.required_permissions or skill.required_permissions or [f"{skill.stable_id}.{tool.name}"])[0]
        capability = Capability(
            id=f"{skill.stable_id}.{tool.name}",
            kind=CapabilityKind.SKILL,
            name=tool.name,
            description=tool.description,
            input_schema=tool.input_schema or {"type": "object", "properties": tool.parameters},
            output_schema=tool.output_schema,
            safety_level=SafetyLevel.LOW.name,
            permission=permission,
            execution_mode=tool.execution_mode,
            requires_wait=tool.requires_wait,
            estimated_duration_seconds=tool.estimated_duration_seconds,
        ).to_dict()
        capability["skill_name"] = skill.name
        capability["skill_version"] = skill.version
        capability["skill_source"] = skill.source
        capability["skill_schema_version"] = skill.schema_version
        capability["required_permissions"] = list(set(skill.required_permissions + tool.required_permissions))
        capability["effect"] = tool.effect
        capability["safety_level"] = tool.safety_level if tool.effect == "read" else SafetyLevel.HIGH.name
        capability["requires_approval"] = (
            tool.effect != "read"
            or normalize_safety_level(tool.safety_level) in {"HIGH", "CRITICAL", "UNKNOWN"}
        )
        return capability

    @staticmethod
    def _mcp_to_cap(name, tool, perm) -> Dict:
        p_name = tool.get("permission")
        safety = tool.get("safety_level") or "UNKNOWN"
        needs_human = False
        if perm and p_name:
            r = perm.check_permission(p_name)
            if not tool.get("safety_level"):
                safety = r.get("safety_level", "UNKNOWN")
            needs_human = bool(r.get("needs_human", False))

        return Capability(
            id=f"mcp.{name}",
            kind=CapabilityKind.MCP,
            name=name,
            description=name,
            input_schema=tool.get("input_schema") or {},
            safety_level=normalize_safety_level(safety),
            permission=p_name,
            capability_aliases=list(tool.get("capability_aliases") or []),
            requires_approval=needs_human,
            latency_hint=(
                f"{tool.get('estimated_duration_seconds')}s"
                if tool.get("estimated_duration_seconds") is not None
                else tool.get("execution_mode")
            ),
            when_to_use=tool.get("description") or name,
            execution_mode=tool.get("execution_mode", "normal"),
            requires_wait=tool.get("requires_wait") is True,
            estimated_duration_seconds=tool.get("estimated_duration_seconds"),
        ).to_dict()
