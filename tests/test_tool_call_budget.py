from application.runtime.tool_call_budget import ToolCallBudget
from clients.agents.callable_tool_agent import CallableToolAgent


def test_tool_call_budget_is_shared_and_enforced_by_callable_agent():
    budget = ToolCallBudget(2)
    first = CallableToolAgent(name="first")
    second = CallableToolAgent(name="second")
    first.tool_call_budget = budget
    second.tool_call_budget = budget

    assert first._reserve_tool_call({})
    assert second._reserve_tool_call({})
    assert not first._reserve_tool_call({})
    assert budget.snapshot() == {"max_calls": 2, "used": 2, "remaining": 0}


def test_tool_call_budget_rejects_invalid_limits_and_reservations():
    import pytest

    with pytest.raises(ValueError):
        ToolCallBudget(0)

    budget = ToolCallBudget(3)
    with pytest.raises(ValueError):
        budget.reserve(0)
