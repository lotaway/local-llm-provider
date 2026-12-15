from pathlib import Path


DOMAIN_DOCUMENT = Path(__file__).resolve().parents[1] / "docs" / "agent-session-domain.md"


def test_session_run_and_memory_boundaries_are_documented():
    document = DOMAIN_DOCUMENT.read_text(encoding="utf-8")

    assert "### 3.1 Session" in document
    assert "### 3.2 Conversation" in document
    assert "### 3.3 Run" in document
    assert "### 3.4 Agent Task" in document
    assert "### 3.5 Long-term Memory" in document


def test_session_and_run_state_machines_are_documented():
    document = DOMAIN_DOCUMENT.read_text(encoding="utf-8")

    assert "## 7. State Machine Contract" in document
    assert "### 7.1 Session states" in document
    assert "### 7.2 Run states" in document
    assert "### 7.3 Session concurrency invariant" in document
    assert "Terminal states are immutable." in document


def test_context_assembly_contract_is_documented():
    document = DOMAIN_DOCUMENT.read_text(encoding="utf-8")

    assert "## 11. Context Assembly Contract" in document
    assert "context_snapshot_id" in document
    assert "policy_version" in document
    assert "Retrieval and summary failures follow explicit degradation policy" in document


def test_conversation_history_is_distinct_from_prompt_context():
    document = DOMAIN_DOCUMENT.read_text(encoding="utf-8")

    assert "## 12. Conversation History and Prompt Context" in document
    assert "Truncating Prompt Context never deletes or modifies Conversation History." in document
    assert "Conversation messages are not automatically promoted to Long-term Memory." in document
