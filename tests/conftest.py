import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.resume import load_resume  # noqa: E402

SAMPLE = ROOT / "data" / "resume" / "sample_resume.json"


@pytest.fixture(scope="session")
def resume():
    return load_resume(SAMPLE)


@pytest.fixture
def settings():
    return Settings()
