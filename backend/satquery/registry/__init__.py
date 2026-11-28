"""Model registry: which models exist, what they can do, and how to reach them."""

from functools import lru_cache

from satquery.core.config import get_settings
from satquery.registry.registry import ModelRegistry


@lru_cache
def get_registry() -> ModelRegistry:
    """The app-wide registry, loaded once from the configured file."""
    settings = get_settings()
    return ModelRegistry.from_file(settings.registry_path, allow_mocks=settings.allow_mocks)
