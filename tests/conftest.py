import pytest
from dotenv import load_dotenv


load_dotenv()


def pytest_collection_modifyitems(items):
    categories = {
        "unit",
        "integration",
        "agent",
        "llm",
        "gpu",
        "e2e",
        "security",
        "slow",
        "optional",
    }

    for item in items:
        if not any(item.get_closest_marker(name) for name in categories):
            item.add_marker(pytest.mark.unit)
