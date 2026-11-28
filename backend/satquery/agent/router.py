"""Choose a model for a task and image modality, using only the registry's model cards.

The choice is the first card returned by `registry.find(capability, modality)`:
registry order, real models before mocks, mocks only when explicitly allowed.
Every card is listed in the decision with the reason it was accepted or not, so
the trace shows why a model was (or was not) chosen. There is no fallback: if
nothing fits, the request is unsupported.
"""

from satquery.agent.schemas import Candidate, RouteDecision, TaskType
from satquery.core.schemas import Modality
from satquery.registry.registry import ModelRegistry

CAPABILITY = {TaskType.VQA_SINGLE: "vqa_single", TaskType.CAPTION: "caption"}


def select_model(registry: ModelRegistry, task: TaskType, modality: Modality) -> RouteDecision:
    capability = CAPABILITY[task]
    usable = registry.find(capability, modality.value)
    selected = usable[0].id if usable else None

    candidates = []
    for card in registry.cards():
        if capability not in card.capabilities:
            reason = f"cannot do {capability}"
        elif modality.value not in card.modalities:
            reason = f"does not support {modality.value} images"
        elif card.is_mock and not registry.allow_mocks:
            reason = "mock model; mocks are disabled"
        elif card.id == selected:
            reason = f"supports {capability} on {modality.value}" + (
                " (MOCK)" if card.is_mock else ""
            )
        else:
            reason = f"compatible, but '{selected}' comes first in the registry"
        candidates.append(Candidate(id=card.id, accepted=card.id == selected, reason=reason))

    return RouteDecision(
        capability=capability, modality=modality, selected=selected, candidates=candidates
    )
