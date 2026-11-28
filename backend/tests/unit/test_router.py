"""Router: capability + modality -> model, with a reason for every card; no fallback."""

from satquery.agent.router import select_model
from satquery.agent.schemas import TaskType
from satquery.core.config import REPO_ROOT
from satquery.core.schemas import Modality
from satquery.registry.registry import ModelRegistry

from ..agent_fakes import make_registry


def reasons(decision):
    return {c.id: (c.accepted, c.reason) for c in decision.candidates}


def test_project_registry_routes_optical_vqa_to_qwen():
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    decision = select_model(registry, TaskType.VQA_SINGLE, Modality.MULTISPECTRAL)
    assert decision.selected == "qwen3-vl-2b-ollama"
    assert reasons(decision)["mock-vlm"] == (False, "mock model; mocks are disabled")


def test_sar_has_no_model():
    registry, _ = make_registry()
    decision = select_model(registry, TaskType.CAPTION, Modality.SAR)
    assert decision.selected is None
    assert reasons(decision)["fake-real-vlm"] == (False, "does not support sar images")


def test_unknown_modality_has_no_model():
    registry, _ = make_registry()
    assert select_model(registry, TaskType.CAPTION, Modality.UNKNOWN).selected is None


def test_real_model_preferred_even_when_mocks_allowed():
    registry, _ = make_registry(allow_mocks=True)
    decision = select_model(registry, TaskType.CAPTION, Modality.OPTICAL_RGB)
    assert decision.selected == "fake-real-vlm"
    accepted, reason = reasons(decision)["mock-vlm"]
    assert not accepted and "comes first" in reason


def test_mock_selected_only_when_allowed_and_alone():
    registry, _ = make_registry(allow_mocks=True, include_real=False)
    assert select_model(registry, TaskType.CAPTION, Modality.OPTICAL_RGB).selected == "mock-vlm"
    registry, _ = make_registry(allow_mocks=False, include_real=False)
    assert select_model(registry, TaskType.CAPTION, Modality.OPTICAL_RGB).selected is None


def test_capability_mapping():
    registry, _ = make_registry()
    assert (
        select_model(registry, TaskType.VQA_SINGLE, Modality.OPTICAL_RGB).capability == "vqa_single"
    )
    assert select_model(registry, TaskType.CAPTION, Modality.OPTICAL_RGB).capability == "caption"
