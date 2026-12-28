import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.getenv("PYTHON", sys.executable)


def run(title, *args, env=None):
    print(f"\n=== {title} ===", flush=True)
    subprocess.run([PYTHON, *args], cwd=ROOT, env=env, check=True)


def pytest(*paths, extra=(), env=None):
    run("pytest", "-q", *paths, *extra, env=env)


def main():
    if not (ROOT / "pyproject.toml").is_file():
        raise RuntimeError("Run this script from a valid project checkout")

    run("Python environment", "-c", "import pytest")
    pytest()

    if os.getenv("REDIS_URL"):
        pytest(
            "tests/test_global_concurrency_redis_integration.py",
            "tests/test_runtime_worker_redis_integration.py",
            extra=(
                "-k",
                "independent_redis_clients_share_global_concurrency_capacity or independent_host_managers_resolve_and_fail_closed_on_shared_owner_lease",
            ),
        )

    print("\nAgent test run completed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Test command failed with exit code {error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode)
    except Exception as error:
        print(f"Test setup failed: {error}", file=sys.stderr)
        raise SystemExit(2)
