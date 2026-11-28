"""TEST DOUBLES for orchestrator tests. Never registered in configs/registry.toml.

FakeVLM stands in for the Ollama adapter so the orchestrator can be tested
without the real model: it returns a fixed answer or raises a chosen error,
and records what it was sent and how many calls overlapped. The real model
is tested separately in tests/integration/test_*_real.py (marker "vlm").
"""

import threading
import time

from satquery.registry.card import ModelCard
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import VLMRequest, VLMResponse
from satquery.tools.prompts import build_prompt
from satquery.tools.vlm_mock import MockVLMAdapter

REAL_CARD = {
    "id": "fake-real-vlm",
    "family": "vlm",
    "description": "test double standing in for a real VLM",
    "capabilities": ["vqa_single", "caption"],
    "modalities": ["optical_rgb", "multispectral"],
    "max_images": 2,
    "license": "test",
    "license_verified": True,
    "adapted": False,
    "is_mock": False,
    "backend": {"kind": "ollama", "url": "http://fake.invalid", "tag": "fake:1"},
}
MOCK_CARD = {
    **REAL_CARD,
    "id": "mock-vlm",
    "description": "MOCK",
    "is_mock": True,
    "backend": {"kind": "mock"},
}


class FakeVLM:
    def __init__(
        self,
        card: ModelCard,
        answer: str = "Yes",
        error: Exception | None = None,
        delay_s: float = 0.0,
        reasoning_chars: int = 123,
    ) -> None:
        self.card = card
        self.answer, self.error, self.delay_s = answer, error, delay_s
        self.reasoning_chars = reasoning_chars
        self.requests: list[VLMRequest] = []
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def predict(self, request: VLMRequest) -> VLMResponse:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.requests.append(request)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            if self.error is not None:
                raise self.error
            return VLMResponse(
                text=self.answer,
                reasoning_chars=self.reasoning_chars,
                prompt=build_prompt(request.task.value, request.question),
                finish_reason="stop",
                model_id=self.card.id,
                model_version="fake-1",
                adapted=False,
                is_mock=False,
            )
        finally:
            with self._lock:
                self.active -= 1


def make_registry(
    allow_mocks: bool = False, include_real: bool = True, include_mock: bool = True, **fake_kwargs
) -> tuple[ModelRegistry, FakeVLM | None]:
    """Registry whose real card is served by a FakeVLM (and whose mock card by MockVLMAdapter)."""
    cards = []
    if include_real:
        cards.append(ModelCard.model_validate(REAL_CARD))
    if include_mock:
        cards.append(ModelCard.model_validate(MOCK_CARD))
    fake = FakeVLM(cards[0], **fake_kwargs) if include_real else None
    registry = ModelRegistry(
        cards,
        allow_mocks=allow_mocks,
        factories={"ollama": lambda card: fake, "mock": MockVLMAdapter},
    )
    return registry, fake
