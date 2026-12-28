import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    return pytest.main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
