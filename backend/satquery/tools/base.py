"""The contract every model adapter follows.

An adapter wraps one concrete model (here: Qwen3-VL behind Ollama) and turns our
standard request into the model's native format and back. The rest of the app
only sees these types, so swapping a model means writing a new adapter, not
changing the agent.
"""

from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field, model_validator

from satquery.core.schemas import Modality
from satquery.registry.card import ModelCard


class ModelUnavailableError(RuntimeError):
    """The model cannot be reached or is not installed (a setup problem, with a fix)."""


class ModelOutputError(RuntimeError):
    """The model ran but returned an unusable result. No answer is produced."""


class UnsupportedInputError(ValueError):
    """The request asks the model for something its card does not support (e.g. SAR images)."""


class VLMTask(StrEnum):
    VQA = "vqa"  # answer a question about the image(s)
    CAPTION = "caption"  # describe the image
    CHANGE_DESCRIBE = "change_describe"  # describe what changed between two images (M5.2)


class ImageInput(BaseModel):
    """One image already rendered to 8-bit RGB PNG/JPEG bytes (see geo.render)."""

    data: bytes = Field(min_length=1)
    # Modality of the SOURCE data (from validation), not of the rendered PNG. Required,
    # so an adapter can refuse inputs its card does not support (e.g. SAR for the VLM).
    modality: Modality
    label: str = ""  # e.g. the original filename, for traces


class VLMRequest(BaseModel):
    task: VLMTask
    images: list[ImageInput] = Field(min_length=1)
    question: str | None = None
    # Measured facts given to the model as text (e.g. the change map summary, M5.2).
    context: str | None = None

    @model_validator(mode="after")
    def _question_required_for_vqa(self) -> "VLMRequest":
        if self.task == VLMTask.VQA and not (self.question and self.question.strip()):
            raise ValueError("A VQA request needs a question.")
        return self


class Timings(BaseModel):
    wall_s: float = 0.0  # total time we waited
    load_s: float = 0.0  # loading the model into memory (cold start)
    prompt_eval_s: float = 0.0  # reading the image(s) and prompt
    generation_s: float = 0.0  # writing the output (thinking + answer)
    prompt_tokens: int = 0
    output_tokens: int = 0


class VLMResponse(BaseModel):
    """What a VLM adapter returns. Provenance fields travel with every answer."""

    text: str  # the answer shown to the user
    # The model's private reasoning is never returned or stored, only its size,
    # which explains latency (e.g. 2,500 chars of reasoning = ~20 s).
    reasoning_chars: int = 0
    prompt: str  # exact prompt sent, for traces and reproducibility
    finish_reason: str | None = None  # "stop" = finished normally, "length" = cut off
    model_id: str
    model_version: str | None = None  # e.g. Ollama model digest
    adapted: bool
    is_mock: bool
    timings: Timings = Field(default_factory=Timings)


class ModelAdapter(Protocol):
    card: ModelCard

    def load(self) -> None:
        """Check the model is available (and prepare it if needed). Raise ModelUnavailableError."""

    def unload(self) -> None:
        """Free memory if the backend allows it."""


class VLMAdapter(ModelAdapter, Protocol):
    def predict(self, request: VLMRequest) -> VLMResponse: ...
