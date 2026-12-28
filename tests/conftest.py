import pytest
from dotenv import load_dotenv


load_dotenv()


def pytest_collection_modifyitems(items):
    for item in items:
        if not any(item.iter_markers()):
            item.add_marker(pytest.mark.unit)
