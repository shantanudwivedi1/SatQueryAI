"""Choose models/tools for a task and image modality, using only the registry's cards.

Each needed capability is resolved to the first card returned by
`registry.find(capability, modality)`: registry order, real models before mocks,
mocks only when explicitly allowed. Every card is listed in the decision with the
reason it was accepted or not, so the trace shows why something was (or was not)
chosen. There is no fallback: if a needed capability has no card, the request is
unsupported.

M5.2: a task can need more than one capability. Describing changes needs the
change detector ("change_detect") AND a model that can explain them
("change_describe").
"""

from satquery.agent.schemas import Candidate, RouteDecision, TaskType
from satquery.core.schemas import Modality
from satquery.registry.registry import ModelRegistry

# The main capability of each task (shown as the trace's `routing`).
CAPABILITY = {
    TaskType.VQA_SINGLE: "vqa_single",
    TaskType.CAPTION: "caption",
    TaskType.CHANGE_DETECT: "change_detect",
    TaskType.CHANGE_DESCRIBE: "change_describe",
    TaskType.CROSS_MODAL: "cross_modal",
}

# Every capability a task needs, in the order they run.
REQUIRED = {
    TaskType.VQA_SINGLE: ["vqa_single"],
    TaskType.CAPTION: ["caption"],
    TaskType.CHANGE_DETECT: ["change_detect"],
    TaskType.CHANGE_DESCRIBE: ["change_detect", "change_describe"],
    TaskType.CROSS_MODAL: ["cross_modal"],
}


def select_capability(
    registry: ModelRegistry, capability: str, modality: Modality
) -> RouteDecision:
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


def select_model(registry: ModelRegistry, task: TaskType, modality: Modality) -> RouteDecision:
    """The card for a task's main capability (single-image tasks need only this one)."""
    return select_capability(registry, CAPABILITY[task], modality)


def select_routes(
    registry: ModelRegistry, task: TaskType, modality: Modality
) -> list[RouteDecision]:
    """One decision per capability the task needs, in run order."""
    return [select_capability(registry, cap, modality) for cap in REQUIRED[task]]
