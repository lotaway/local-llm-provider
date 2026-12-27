import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_providers import LocalLLModel
from clients.agents.runtime_factory import RuntimeFactory
from rag import LocalRAG


def test_agent_system():
    llm = LocalLLModel()
    rag = LocalRAG(llm, use_hybrid_search=True, use_reranking=True)
    runtime = RuntimeFactory.create_with_all_agents(
        llm,
        rag_instance=rag,
        max_iterations=10,
    )

    test_query = "What is 2 + 2?"
    state = asyncio.run(runtime.execute(test_query))

    print(f"Status: {state.status.value}")
    print(f"Final Result:\n{state.final_result}")

    if state.error_message:
        print(f"Error: {state.error_message}")

    assert state.status.value == "completed", state.error_message or state.status.value


if __name__ == "__main__":
    success = test_agent_system()
    sys.exit(0 if success else 1)
