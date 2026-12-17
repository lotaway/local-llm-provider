import logging
import os
from typing import List, Dict, Any, Optional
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
            RuntimeFactory._setup_orchestrator(runtime)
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

        default_id = RuntimeFactory._model_id(llm)
        models = dict(model_registry or {})
        models.setdefault(default_id, llm)
        router = LLMModelRouter(models, default_id)
        rates = {key: value for key, value in (model_costs or {}).items() if key in models}
        from application.runtime.task_observability import TaskObservability
        sink = getattr(trace_collector, "record_task_event", None)
        observability = TaskObservability(sink if callable(sink) else None)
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
            usage_sink=runtime._persist_budget_usage,
        )
        runtime.set_llm_budget(budget, router)
        runtime.task_observability = observability
        rag.model_router = router
        rag.llm_budget = budget
        runtime.state.context["default_model_id"] = default_id

    @staticmethod
    def _env_bool(name, default=True):
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _configured_agent_types():
        value = os.getenv("AGENT_ORCHESTRATION_ALLOWED_AGENT_TYPES")
        if value is None:
            return ["llm", "rag", "mcp", "rest", "skill"]
        allowed = {"llm", "rag", "mcp", "rest", "skill"}
        configured = sorted({item.strip().lower() for item in value.split(",") if item.strip().lower() in allowed})
        if not configured:
            raise ValueError("AGENT_ORCHESTRATION_ALLOWED_AGENT_TYPES must include a supported Agent type")
        return configured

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
            "allowed_agent_types": RuntimeFactory._configured_agent_types(),
            "max_tasks": RuntimeFactory._bounded_env_int("MAX_AGENT_TASKS_PER_RUN", 12, 64),
            "max_dependencies": RuntimeFactory._bounded_env_int("MAX_AGENT_DEPENDENCIES_PER_RUN", 36, 192),
            "max_dependency_depth": RuntimeFactory._bounded_env_int("MAX_AGENT_DEPENDENCY_DEPTH", 8, 16),
            "max_total_timeout_seconds": RuntimeFactory._bounded_env_int("MAX_AGENT_TOTAL_TIMEOUT_SECONDS", 1800, 86400),
            "max_run_timeout_seconds": RuntimeFactory._bounded_env_int("MAX_AGENT_RUN_TIMEOUT_SECONDS", 1800, 86400),
            "max_task_timeout_seconds": RuntimeFactory._bounded_env_int("MAX_AGENT_TASK_TIMEOUT_SECONDS", 600, 3600),
            "max_total_attempts": RuntimeFactory._bounded_env_int("MAX_AGENT_TOTAL_ATTEMPTS", 24, 256),
            "max_repair_attempts": RuntimeFactory._bounded_env_int("MAX_AGENT_PLAN_REPAIR_ATTEMPTS", 1, 3),
            "allowed_model_ids": list(runtime.model_router.allowed_model_ids),
        }
        runtime.state.context["llm_budget_policy"] = {
            "max_requests": 40,
            "max_total_tokens": 32768,
            "max_concurrency": 4,
            "max_output_tokens": 2048,
            "timeout_seconds": 120,
            "max_cost_usd": None,
        }
        runtime.state.context["runtime_environment_version"] = "1"

    @staticmethod
    def _setup_orchestrator(runtime):
        if not RuntimeFactory._env_bool("AGENT_ORCHESTRATION_ENABLED", True):
            runtime.orchestrator = None
            runtime.task_scheduler = None
            runtime.task_dispatcher = None
            runtime.orchestration_mode = "single_agent_disabled"
            return
        from application.runtime.agent_task_dispatcher import AgentTaskDispatcher
        from application.runtime.multi_agent_orchestrator import MultiAgentOrchestrator
        from application.runtime.task_dag_scheduler import TaskDAGScheduler
        from application.runtime.task_result_aggregator import RunFinalResultRegistry, TaskResultAggregator
        from application.runtime.resource_lock import get_global_resource_lock_manager

        scheduler = TaskDAGScheduler(
            max_concurrency=RuntimeFactory._bounded_env_int("MAX_AGENT_TASK_CONCURRENCY_PER_RUN", 4, 64),
            pending_registry=runtime.task_pending_registry,
            observability=runtime.task_observability,
            session_id=runtime.session_id or "",
        )
        scheduler.set_state_persister(runtime._persist_task_dag)
        scheduler.set_pending_persister(runtime._persist_task_pending_records)
        dispatcher = AgentTaskDispatcher(
            runtime.agents,
            lambda: runtime.state.context,
            lambda: runtime.state.private_contexts,
            resource_lock_manager=get_global_resource_lock_manager(),
            pending_executor=runtime._resume_task_pending,
            result_storage=runtime.context_storage,
            tool_call_budget=runtime.tool_call_budget,
        )
        aggregator = TaskResultAggregator(
            dispatcher.load_output,
            max_replans=RuntimeFactory._bounded_env_int("MAX_AGENT_PLAN_REVISIONS", 2, 6) - 1,
            final_result_registry=RunFinalResultRegistry(runtime.context_storage),
        )
        runtime.task_scheduler = scheduler
        runtime.task_dispatcher = dispatcher
        from clients.agents.plan_validator import AGENT_NAMES

        configured_types = RuntimeFactory._configured_agent_types()
        allowed_types = [
            agent_type for agent_type in configured_types
            if agent_type in AGENT_NAMES and AGENT_NAMES[agent_type] in runtime.agents
        ]
        if not allowed_types:
            raise ValueError("no configured delegatable Agent is registered in this Run")
        planning_policy = dict(runtime.state.context.get("planning_policy") or {})
        planning_policy.update({
            "allowed_agent_types": allowed_types,
            "max_tasks": RuntimeFactory._bounded_env_int("MAX_AGENT_TASKS_PER_RUN", 12, 64),
            "max_dependencies": RuntimeFactory._bounded_env_int("MAX_AGENT_DEPENDENCIES_PER_RUN", 36, 256),
            "max_dependency_depth": RuntimeFactory._bounded_env_int("MAX_AGENT_DEPENDENCY_DEPTH", 8, 32),
            "max_total_timeout_seconds": RuntimeFactory._bounded_env_float("MAX_AGENT_TOTAL_TIMEOUT_SECONDS", 1800.0, 86400.0),
            "max_task_timeout_seconds": RuntimeFactory._bounded_env_float("MAX_AGENT_TASK_TIMEOUT_SECONDS", 600.0, 3600.0),
            "max_total_attempts": RuntimeFactory._bounded_env_int("MAX_AGENT_TOTAL_ATTEMPTS", 24, 256),
            "max_repair_attempts": RuntimeFactory._bounded_env_int("MAX_AGENT_PLAN_REPAIR_ATTEMPTS", 1, 3),
        })
        runtime.state.context["planning_policy"] = planning_policy
        allowed_agent_names = {AGENT_NAMES[agent_type] for agent_type in allowed_types}
        planner = runtime.agents.get("planning")
        if planner is None:
            if RuntimeFactory._env_bool("AGENT_ORCHESTRATION_FALLBACK_ENABLED", True):
                runtime.orchestrator = None
                runtime.state.context["orchestration_fallback_reason"] = "planner_unavailable"
                logging.getLogger(__name__).warning("Planner is not registered; using single-Agent fallback")
                return
            raise RuntimeError("Multi-Agent orchestration is enabled but Planner is not registered")
        if not allowed_agent_names:
            raise RuntimeError("Multi-Agent orchestration has no registered Agent in its delegation allowlist")
        dispatcher.set_allowed_agent_names(allowed_agent_names)
        runtime.orchestrator = MultiAgentOrchestrator(
            scheduler,
            dispatcher,
            aggregator,
            planner=planner,
            context_provider=lambda: runtime.state.context,
            private_contexts_provider=lambda: runtime.state.private_contexts,
            allowed_agent_names=allowed_agent_names,
            cancel_event_provider=lambda: runtime._cancel_event,
        )
        runtime.orchestration_mode = "multi_agent_enabled"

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
        ).to_dict()
