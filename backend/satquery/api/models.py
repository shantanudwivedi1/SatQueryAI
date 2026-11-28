"""GET /api/models: list the registry, so the UI (and you) can see what is available.

`?check=true` also asks each real model whether it is reachable right now.
"""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from satquery.registry import get_registry
from satquery.registry.card import ModelCard
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ModelUnavailableError

router = APIRouter(prefix="/api")


class ModelStatus(BaseModel):
    card: ModelCard
    usable: bool  # False for mocks while mocks are disabled
    available: bool | None = None  # only filled when check=true
    detail: str | None = None


class ModelsResponse(BaseModel):
    allow_mocks: bool
    models: list[ModelStatus]


@router.get("/models", response_model=ModelsResponse)
def list_models(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    check: bool = False,
) -> ModelsResponse:
    statuses = []
    for card in registry.cards():
        status = ModelStatus(card=card, usable=registry.allow_mocks or not card.is_mock)
        if check and status.usable:
            try:
                registry.get(card.id).load()
                status.available = True
            except ModelUnavailableError as exc:
                status.available, status.detail = False, str(exc)
        statuses.append(status)
    return ModelsResponse(allow_mocks=registry.allow_mocks, models=statuses)
