"""MOCK VLM adapter, for UI development and tests only.

It does not look at the images. Its text starts with "[MOCK]" and every response
has is_mock=True, so it cannot be mistaken for a model output. The registry
refuses to hand it out unless mocks are explicitly allowed.
"""

from satquery.registry.card import ModelCard
from satquery.tools.base import UnsupportedInputError, VLMRequest, VLMResponse
from satquery.tools.prompts import build_prompt


class MockVLMAdapter:
    def __init__(self, card: ModelCard) -> None:
        if not card.is_mock:
            raise ValueError("MockVLMAdapter may only be used with a card that has is_mock = true.")
        self.card = card

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def predict(self, request: VLMRequest) -> VLMResponse:
        # Same input rules as the real adapter, so the UI cannot rely on the mock accepting more.
        for image in request.images:
            if image.modality not in self.card.modalities:
                raise UnsupportedInputError(f"{self.card.id} does not support {image.modality}.")
        return VLMResponse(
            text=f"[MOCK] Placeholder {request.task.value} text. No model looked at this image.",
            prompt=build_prompt(request.task.value, request.question, request.context),
            finish_reason="mock",
            model_id=self.card.id,
            model_version="mock",
            adapted=False,
            is_mock=True,
        )
