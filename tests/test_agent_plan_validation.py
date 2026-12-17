import pytest

from clients.agents.plan_validator import AgentPlanValidator, PlanValidationError
from clients.agents.planning_agent import PlanningAgent


def plan_task(task_id="T1", dependencies=None, **values):
    return {
        "task_id": task_id,
        "description": "Read the project",
        "agent_type": "llm",
        "dependencies": dependencies or [],
        "output_schema": {"type": "string"},
        **values,
    }


def plan(tasks):
    return {"completed": False, "plan": tasks, "reasoning": "decompose", "change_reason": "initial_plan"}


def context():
    return {
        "run_id": "run-1",
        "original_query": "Review project",
        "planning_policy": {
            "max_tasks": 3,
            "max_dependencies": 3,
            "max_dependency_depth": 2,
            "max_total_timeout_seconds": 600,
            "max_task_timeout_seconds": 300,
            "max_total_attempts": 4,
            "max_repair_attempts": 1,
        },
        "client_capabilities": ["filesystem"],
        "authorized_capabilities": ["filesystem"],
        "capabilities": [
            {
                "id": "mcp.list_files",
                "kind": "MCP",
                "name": "list_files",
                "permission": "mcp.list_files",
                "safety_level": "LOW",
                "requires_approval": False,
                "input_schema": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {"path": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
            {
                "id": "rest.get_file",
                "kind": "REST",
                "name": "get_file",
                "permission": "figma.file.read",
                "input_schema": {"type": "object", "required": ["file_key"]},
            },
        ],
    }


def test_planner_converts_model_plan_into_validated_dag():
    dag = AgentPlanValidator(context()["planning_policy"]).validate(
        plan([plan_task("T1"), plan_task("T2", ["T1"])]),
        context(),
        "run-1",
    )

    assert [task.task_id for task in dag.tasks] == ["T1", "T2"]
    assert dag.tasks[0].agent_name == "task_llm"
    assert dag.tasks[1].dependencies == ("T1",)
    assert dag.tasks[0].output_schema["type"] == "string"


def test_planner_rejects_unknown_agents_and_tools():
    with pytest.raises(PlanValidationError, match="agent_type"):
        AgentPlanValidator().validate(plan([plan_task(agent_type="python")]), context(), "run-1")
    with pytest.raises(PlanValidationError, match="registered capability"):
        AgentPlanValidator().validate(
            plan([plan_task(agent_type="mcp", tool_name="unknown", arguments={})]),
            context(),
            "run-1",
        )


def test_planner_validates_registered_tool_arguments_and_permissions():
    task = plan_task(agent_type="mcp", tool_name="list_files", arguments={"path": "/tmp"})
    dag = AgentPlanValidator().validate(plan([task]), context(), "run-1")

    assert dag.tasks[0].input["permission"] == "mcp.list_files"
    assert dag.tasks[0].input["requires_approval"] is False

    invalid = plan_task(agent_type="mcp", tool_name="list_files", arguments={"other": "/tmp"})
    with pytest.raises(PlanValidationError, match="required fields"):
        AgentPlanValidator().validate(plan([invalid]), context(), "run-1")


def test_planner_requires_client_capability_for_local_actions():
    local = plan_task(
        agent_type="mcp",
        tool_name="filesystem",
        execution_location="client",
        arguments={},
    )
    restricted = context()
    restricted["client_capabilities"] = []
    with pytest.raises(PlanValidationError, match="client capability"):
        AgentPlanValidator().validate(plan([local]), restricted, "run-1")

    local = plan_task(
        agent_type="mcp",
        tool_name="read_file",
        execution_location="client",
        arguments={"path": "/tmp"},
    )
    dag = AgentPlanValidator().validate(plan([local]), context(), "run-1")
    assert dag.tasks[0].input["execution_location"] == "client"


def test_planner_rejects_cycles_and_budget_overruns():
    with pytest.raises(ValueError, match="cycle"):
        AgentPlanValidator().validate(
            plan([plan_task("T1", ["T2"]), plan_task("T2", ["T1"])]),
            context(),
            "run-1",
        )
    with pytest.raises(PlanValidationError, match="task count"):
        AgentPlanValidator().validate(
            plan([plan_task("1"), plan_task("2"), plan_task("3"), plan_task("4")]),
            context(),
            "run-1",
        )


def test_planner_rejects_invalid_output_schema_and_unbounded_retry():
    invalid = plan_task(output_schema={"type": "javascript"})
    with pytest.raises(PlanValidationError, match="output_schema"):
        AgentPlanValidator().validate(plan([invalid]), context(), "run-1")

    invalid = plan_task(retry_policy={"max_attempts": 10})
    with pytest.raises(PlanValidationError, match="retry attempt budget"):
        AgentPlanValidator().validate(plan([invalid]), context(), "run-1")


def test_planning_agent_persists_versioned_plan_and_returns_first_ready_task():
    agent = PlanningAgent(object())
    data = plan([plan_task("T1"), plan_task("T2", ["T1"])])
    runtime_context = context()
    result = agent._handle_response({"response": __import__("json").dumps(data), "thought": ""}, runtime_context)

    assert result.data["task_id"] == "T1"
    assert result.next_agent == "router"
    assert runtime_context["current_plan"]["version"] == 1


def test_planning_agent_fails_closed_for_invalid_completed_response():
    agent = PlanningAgent(object())

    with pytest.raises(PlanValidationError):
        agent._handle_response({"response": '{"completed": true}', "thought": ""}, context())



def test_planner_allows_authorized_client_only_tasks_without_server_tool_registration():
    local = plan_task(
        agent_type="mcp",
        tool_name="filesystem",
        execution_location="client",
        arguments={"path": "/tmp"},
    )
    dag = AgentPlanValidator().validate(plan([local]), context(), "run-1")

    assert dag.tasks[0].input["execution_location"] == "client"
    assert "permission" not in dag.tasks[0].input


def test_planner_rejects_client_execution_for_server_capabilities():
    server = plan_task(
        agent_type="mcp",
        tool_name="list_files",
        execution_location="client",
        arguments={"path": "/tmp"},
    )

    with pytest.raises(PlanValidationError, match="only allowed for local"):
        AgentPlanValidator().validate(plan([server]), context(), "run-1")


def test_planner_obeys_server_agent_allowlist_and_output_schema_contract():
    restricted = context()
    restricted["planning_policy"]["allowed_agent_types"] = ["llm"]

    with pytest.raises(PlanValidationError, match="not allowed"):
        AgentPlanValidator(restricted["planning_policy"]).validate(
            plan([plan_task(agent_type="rag")]),
            restricted,
            "run-1",
        )

    invalid_schema = plan_task(output_schema={
        "type": "object",
        "required": ["missing"],
        "properties": {"value": {"type": "string"}},
    })
    with pytest.raises(PlanValidationError, match="required fields"):
        AgentPlanValidator().validate(plan([invalid_schema]), context(), "run-1")



def test_planner_accepts_only_server_allowlisted_model_ids():
    data = context()
    data["default_model_id"] = "model-a"
    data["planning_policy"]["allowed_model_ids"] = ["model-a", "model-b"]
    selected = plan_task(model_id="model-b")
    dag = AgentPlanValidator(data["planning_policy"]).validate(plan([selected]), data, "run-1")

    assert dag.tasks[0].model_id == "model-b"
    assert dag.tasks[0].input["model_id"] == "model-b"

    with pytest.raises(PlanValidationError, match="model_id"):
        AgentPlanValidator(data["planning_policy"]).validate(
            plan([plan_task(model_id="model-c")]),
            data,
            "run-1",
        )


def test_plan_accepts_json_pointer_binding_from_a_declared_dependency():
    dag = AgentPlanValidator(context()["planning_policy"]).validate(
        plan([
            plan_task("T1"),
            plan_task("T2", ["T1"], input_bindings=[{
                "target": "arguments.file_id",
                "source_task_id": "T1",
                "source_path": "/id",
            }]),
        ]),
        context(),
        "run-1",
    )

    assert dag.task_map["T2"].input["input_bindings"] == [{
        "target": "arguments.file_id",
        "source_task_id": "T1",
        "source_path": "/id",
    }]


@pytest.mark.parametrize("binding", [
    {
        "target": "arguments.file_id",
        "source_task_id": "T1",
        "source_path": "/id",
    },
    {
        "target": "description",
        "source_task_id": "T1",
        "source_path": "/id",
    },
    {
        "target": "arguments.__proto__.polluted",
        "source_task_id": "T1",
        "source_path": "/id",
    },
])
def test_plan_rejects_input_bindings_outside_declared_dependencies_and_argument_paths(binding):
    with pytest.raises(PlanValidationError):
        AgentPlanValidator(context()["planning_policy"]).validate(
            plan([plan_task("T1"), plan_task("T2", [], input_bindings=[binding])]),
            context(),
            "run-1",
        )
