import pytest

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.registry import ProviderRegistry


@pytest.fixture
def settings(tmp_path):
    return Settings(database_path=tmp_path / "test.db", data_dir=tmp_path, live_enabled=False)


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


@pytest.fixture
def registry(settings):
    return ProviderRegistry(settings)
