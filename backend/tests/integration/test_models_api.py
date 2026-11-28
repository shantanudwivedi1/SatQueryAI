"""GET /api/models with the project registry file."""

from fastapi.testclient import TestClient

from satquery.core.config import REPO_ROOT
from satquery.main import app
from satquery.registry import get_registry
from satquery.registry.registry import ModelRegistry

client = TestClient(app)


def use_registry(**kwargs):
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml", **kwargs)
    app.dependency_overrides[get_registry] = lambda: registry


def teardown_function():
    app.dependency_overrides.clear()


def test_lists_models_and_flags_mock_as_unusable():
    use_registry()
    body = client.get("/api/models").json()
    assert body["allow_mocks"] is False
    by_id = {m["card"]["id"]: m for m in body["models"]}
    assert by_id["qwen3-vl-2b-ollama"]["usable"] is True
    assert by_id["mock-vlm"]["usable"] is False
    assert by_id["mock-vlm"]["card"]["is_mock"] is True


def test_mock_usable_only_when_allowed():
    use_registry(allow_mocks=True)
    by_id = {m["card"]["id"]: m for m in client.get("/api/models").json()["models"]}
    assert by_id["mock-vlm"]["usable"] is True
