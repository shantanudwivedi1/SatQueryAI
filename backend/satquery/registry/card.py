"""ModelCard: the checked description of one model or tool in the registry."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BackendSpec(BaseModel):
    """How to reach the model. `kind` selects the adapter class."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ollama", "mock", "builtin"]  # builtin = in-process tool (M5.2)
    url: str | None = None
    tag: str | None = None
    timeout_s: float = 300
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ollama_needs_url_and_tag(self) -> "BackendSpec":
        if self.kind == "ollama" and not (self.url and self.tag):
            raise ValueError("An ollama backend needs both 'url' and 'tag'.")
        return self


class ModelCard(BaseModel):
    # extra="forbid": a typo like "capabilites" fails loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid")

    id: str
    family: Literal["vlm", "algorithm", "classifier"]
    description: str
    capabilities: list[str]
    modalities: list[str]
    max_images: int = 1
    input_max_side_px: int = 1024
    license: str
    license_verified: bool
    license_source: str | None = None
    adapted: bool  # True only if WE fine-tuned/adapted it, with a training record
    adaptation: dict[str, Any] | None = None
    is_mock: bool = False
    produces_thinking: bool = False
    backend: BackendSpec

    @model_validator(mode="after")
    def _adapted_needs_record(self) -> "ModelCard":
        if self.adapted and not self.adaptation:
            raise ValueError(f"{self.id}: 'adapted = true' needs an 'adaptation' record.")
        return self
