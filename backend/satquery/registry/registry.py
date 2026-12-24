"""Load model cards and hand out adapters by id or capability.

Mock policy: mock models are hidden from `find` and refused by `get` unless
the registry was created with allow_mocks=True. This is what stops a placeholder
from quietly standing in for a real model.
"""

import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from satquery.registry.card import ModelCard


class RegistryError(ValueError):
    """The registry file is invalid."""


class UnknownModelError(KeyError):
    pass


class MockNotAllowedError(PermissionError):
    pass


AdapterFactory = Callable[[ModelCard], Any]


def _default_factories() -> dict[str, AdapterFactory]:
    # Imported here so that loading cards does not require importing every adapter.
    from satquery.tools.change_adapter import ChangeDetectorAdapter
    from satquery.tools.optical_sar_adapter import OpticalSarAdapter
    from satquery.tools.vlm_mock import MockVLMAdapter
    from satquery.tools.vlm_ollama import OllamaVLMAdapter

    def builtin(card: ModelCard) -> Any:
        tool = OpticalSarAdapter if "cross_modal" in card.capabilities else ChangeDetectorAdapter
        return tool(card)

    return {"ollama": OllamaVLMAdapter, "mock": MockVLMAdapter, "builtin": builtin}


class ModelRegistry:
    def __init__(
        self,
        cards: list[ModelCard],
        allow_mocks: bool = False,
        factories: dict[str, AdapterFactory] | None = None,
    ) -> None:
        ids = [c.id for c in cards]
        if dupes := {i for i in ids if ids.count(i) > 1}:
            raise RegistryError(f"Duplicate model ids: {sorted(dupes)}")
        self._cards = {c.id: c for c in cards}
        self.allow_mocks = allow_mocks
        self._factories = factories if factories is not None else _default_factories()
        for card in cards:
            if card.backend.kind not in self._factories:
                raise RegistryError(f"{card.id}: no adapter for backend kind '{card.backend.kind}'")
        self._adapters: dict[str, Any] = {}

    @classmethod
    def from_file(cls, path: Path, allow_mocks: bool = False, **kwargs: Any) -> "ModelRegistry":
        try:
            raw = tomllib.loads(Path(path).read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise RegistryError(f"Cannot read registry {path}: {exc}") from exc
        try:
            cards = [ModelCard.model_validate(entry) for entry in raw.get("models", [])]
        except ValueError as exc:
            raise RegistryError(f"Invalid model card in {path}: {exc}") from exc
        return cls(cards, allow_mocks=allow_mocks, **kwargs)

    def cards(self) -> list[ModelCard]:
        """All cards, mocks included (they are listed, but flagged)."""
        return list(self._cards.values())

    def card(self, model_id: str) -> ModelCard:
        if model_id not in self._cards:
            raise UnknownModelError(model_id)
        return self._cards[model_id]

    def find(self, capability: str, modality: str | None = None) -> list[ModelCard]:
        """Usable cards with this capability (and modality). Real models come before mocks."""
        found = [
            c
            for c in self._cards.values()
            if capability in c.capabilities
            and (modality is None or modality in c.modalities)
            and (self.allow_mocks or not c.is_mock)
        ]
        return sorted(found, key=lambda c: c.is_mock)

    def get(self, model_id: str) -> Any:
        """The adapter for a model, created on first use (lazy loading)."""
        card = self.card(model_id)
        if card.is_mock and not self.allow_mocks:
            raise MockNotAllowedError(
                f"'{model_id}' is a mock and mocks are disabled (set SATQUERY_ALLOW_MOCKS=1)."
            )
        if model_id not in self._adapters:
            self._adapters[model_id] = self._factories[card.backend.kind](card)
        return self._adapters[model_id]
