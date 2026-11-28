"""Registry: card validation, capability lookup, lazy adapters, and the mock policy."""

import pytest
from pydantic import ValidationError

from satquery.core.config import REPO_ROOT
from satquery.registry.card import ModelCard
from satquery.registry.registry import (
    MockNotAllowedError,
    ModelRegistry,
    RegistryError,
    UnknownModelError,
)
from satquery.tools.base import UnsupportedInputError, VLMRequest, VLMTask
from satquery.tools.prompts import build_prompt
from satquery.tools.vlm_mock import MockVLMAdapter

REGISTRY_FILE = REPO_ROOT / "configs" / "registry.toml"
PNG = b"\x89PNG fake bytes"


def card(**overrides) -> ModelCard:
    base = {
        "id": "m",
        "family": "vlm",
        "description": "d",
        "capabilities": ["caption"],
        "modalities": ["optical_rgb"],
        "license": "mit",
        "license_verified": True,
        "adapted": False,
        "backend": {"kind": "mock"},
        "is_mock": True,
    }
    return ModelCard.model_validate({**base, **overrides})


# --- The real configs/registry.toml --------------------------------------------


def test_project_registry_file_is_valid():
    registry = ModelRegistry.from_file(REGISTRY_FILE)
    ids = {c.id for c in registry.cards()}
    assert {"qwen3-vl-2b-ollama", "mock-vlm"} <= ids
    qwen = registry.card("qwen3-vl-2b-ollama")
    assert qwen.adapted is False  # honest: the VLM is used zero-shot
    assert qwen.license_verified and qwen.produces_thinking


def test_find_hides_mocks_by_default():
    registry = ModelRegistry.from_file(REGISTRY_FILE)
    assert [c.id for c in registry.find("caption")] == ["qwen3-vl-2b-ollama"]


def test_find_lists_real_models_before_mocks_when_allowed():
    registry = ModelRegistry.from_file(REGISTRY_FILE, allow_mocks=True)
    assert [c.id for c in registry.find("caption")] == ["qwen3-vl-2b-ollama", "mock-vlm"]


def test_find_filters_by_modality():
    registry = ModelRegistry.from_file(REGISTRY_FILE)
    assert registry.find("caption", modality="sar") == []  # the VLM does not claim SAR


def test_get_mock_refused_when_mocks_disabled():
    registry = ModelRegistry.from_file(REGISTRY_FILE)
    with pytest.raises(MockNotAllowedError):
        registry.get("mock-vlm")


def test_get_unknown_model():
    with pytest.raises(UnknownModelError):
        ModelRegistry.from_file(REGISTRY_FILE).get("no-such-model")


def test_adapters_are_created_once():
    registry = ModelRegistry.from_file(REGISTRY_FILE)
    assert registry.get("qwen3-vl-2b-ollama") is registry.get("qwen3-vl-2b-ollama")


# --- Card validation -----------------------------------------------------------


def test_typo_in_card_field_is_rejected():
    with pytest.raises(ValidationError):
        card(capabilites=["caption"])  # misspelled on purpose


def test_adapted_without_training_record_is_rejected():
    with pytest.raises(ValidationError, match="adaptation"):
        card(adapted=True)


def test_ollama_backend_needs_tag():
    with pytest.raises(ValidationError, match="tag"):
        card(backend={"kind": "ollama", "url": "http://x"})


def test_duplicate_ids_rejected():
    with pytest.raises(RegistryError, match="Duplicate"):
        ModelRegistry([card(), card()])


def test_broken_registry_file(tmp_path):
    bad = tmp_path / "r.toml"
    bad.write_text("[[models]\nid = ")
    with pytest.raises(RegistryError, match="Cannot read"):
        ModelRegistry.from_file(bad)


# --- Mock adapter and requests ----------------------------------------------------


def test_mock_output_is_flagged():
    response = MockVLMAdapter(card()).predict(
        VLMRequest(task=VLMTask.CAPTION, images=[{"data": PNG, "modality": "optical_rgb"}])
    )
    assert response.is_mock and response.text.startswith("[MOCK]")


def test_mock_rejects_sar_like_the_real_adapter():
    request = VLMRequest(task=VLMTask.CAPTION, images=[{"data": PNG, "modality": "sar"}])
    with pytest.raises(UnsupportedInputError):
        MockVLMAdapter(card()).predict(request)


def test_mock_adapter_refuses_real_card():
    with pytest.raises(ValueError):
        MockVLMAdapter(card(is_mock=False))


def test_vqa_request_needs_question():
    with pytest.raises(ValidationError, match="question"):
        VLMRequest(
            task=VLMTask.VQA, images=[{"data": PNG, "modality": "optical_rgb"}], question="  "
        )


def test_request_needs_an_image():
    with pytest.raises(ValidationError):
        VLMRequest(task=VLMTask.CAPTION, images=[])


def test_prompts():
    assert "Question: Is there water?" in build_prompt("vqa", " Is there water? ")
    assert "satellite image" in build_prompt("caption", None)
