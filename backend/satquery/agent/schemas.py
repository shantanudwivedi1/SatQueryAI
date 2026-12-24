"""Data shapes for the orchestrator: decisions, step records, the trace and the API reply.

The trace is "user-safe": it records what the system decided and why, plus
timings, but never image data, server file paths or the model's private
reasoning (the adapter does not even keep that text).
"""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from satquery.core.schemas import Modality, ValidationResponse
from satquery.tools.base import Timings


class TaskType(StrEnum):
    VQA_SINGLE = "vqa_single"
    CAPTION = "caption"
    CHANGE_DETECT = "change_detect"  # two images: has it changed / how much / where (map only)
    CHANGE_DESCRIBE = "change_describe"  # two images: what changed (map + VLM)
    CROSS_MODAL = "cross_modal"  # optical + radar: water and vegetation maps compared (M7.2)


class RequestedTask(StrEnum):
    """What the caller asked for. "auto" means: let the interpreter decide."""

    AUTO = "auto"
    VQA = "vqa"
    CAPTION = "caption"


class AnalyzeStatus(StrEnum):
    OK = "ok"
    INVALID_INPUT = "invalid_input"  # validation found errors
    UNSUPPORTED_TASK = "unsupported_task"  # recognised but not built, or no compatible model
    NEEDS_CLARIFICATION = "needs_clarification"  # the request could not be classified
    MODEL_UNAVAILABLE = "model_unavailable"  # Ollama not running / model not installed
    MODEL_BUSY = "model_busy"  # too many requests waiting for the model (8 GB machine)
    INFERENCE_FAILED = "inference_failed"  # the model ran but gave no usable answer
    INTERNAL_ERROR = "internal_error"  # a bug: unexpected exception (details only in server logs)


class UnsupportedReason(StrEnum):
    CHANGE = "change"
    SAR = "sar"
    GROUNDING = "grounding"
    MEASUREMENT = "measurement"
    TWO_IMAGES = "two_images"
    NOT_MEASURED = "not_measured"  # optical + radar: not something the maps measure
    UNKNOWN_SENSOR = "unknown_sensor"  # cannot tell whether an image is optical or radar


class Interpretation(BaseModel):
    outcome: Literal["task", "unsupported", "clarify"]
    task_type: TaskType | None = None
    unsupported_reason: UnsupportedReason | None = None
    source: Literal["rules", "user"]
    rule: str  # id of the rule that decided
    matched: str | None = None  # the words that triggered it
    message: str | None = None  # user-facing explanation for unsupported / clarify
    # cross_modal only: what the reply is about, what kind of reply, and which maps it uses
    topic: Literal["water", "vegetation", "overview"] | None = None
    form: Literal["yes_no", "amount", "where", "agreement", "describe"] | None = None
    sensors: list[Literal["optical", "radar"]] = Field(default_factory=list)


class Candidate(BaseModel):
    id: str
    accepted: bool
    reason: str


class RouteDecision(BaseModel):
    capability: str
    modality: Modality
    selected: str | None = None
    candidates: list[Candidate] = Field(default_factory=list)


class StepStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"
    SKIPPED = "skipped"


class StepRecord(BaseModel):
    name: str
    required: bool
    status: StepStatus
    ms: float | None = None
    summary: dict[str, Any] = Field(default_factory=dict)  # small, user-safe facts only
    error: str | None = None


class ValidationSummary(BaseModel):
    valid: bool
    modality: Modality | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class InferenceRecord(BaseModel):
    model_id: str
    model_version: str | None = None
    prompt: str
    finish_reason: str | None = None
    reasoning_chars: int = 0  # size of the private reasoning; its text is never kept
    waited_for_model_s: float = 0.0  # time queued behind other requests (inference gate)
    timings: Timings


class Trace(BaseModel):
    request_id: str
    started_at: str
    total_ms: float | None = None
    query: str
    requested_task: RequestedTask
    file_count: int
    interpretation: Interpretation | None = None
    validation: ValidationSummary | None = None
    routing: RouteDecision | None = None  # the main choice (the model, or the tool if no model)
    routes: list[RouteDecision] = Field(default_factory=list)  # every choice made (M5.2)
    inference: InferenceRecord | None = None
    steps: list[StepRecord] = Field(default_factory=list)


class ModelInfo(BaseModel):
    id: str
    version: str | None = None
    adapted: bool
    is_mock: bool
    description: str


class ChangeRegion(BaseModel):
    pixels: int
    area_m2: float | None = None  # only for grids in metres
    position: str  # e.g. "top-right"


class ChangeEvidence(BaseModel):
    """Measured by the classical change detector (M5.1), not by a model."""

    before: str | None = None  # acquisition dates when known
    after: str | None = None
    order_from: str  # "dates" or "upload order"
    changed_fraction: float
    changed_pixels: int
    valid_pixels: int
    region_count: int
    largest_regions: list[ChangeRegion] = Field(default_factory=list)  # up to 5
    threshold: float
    threshold_source: str
    pixel_area_m2: float | None = None
    change_map_png_base64: str | None = None  # red overlay on the later image


class TopicEvidence(BaseModel):
    """Water or vegetation as mapped by the optical + radar tool (M7.1), not by a model."""

    topic: Literal["water", "vegetation"]
    maps: list[str]  # e.g. ["optical_water", "radar_water", "water_agreement"]
    area_pixels: int  # what the pixel numbers are a share of
    optical_pixels: int | None = None  # None = this map was not used
    radar_pixels: int | None = None
    counts: dict[str, int] | None = None  # both / optical_only / sar_only / ...
    overlap: float | None = None  # 1 = identical maps; agreement, not accuracy
    experimental_radar: bool = False
    legend: dict[str, str]  # meaning -> colour (#rrggbb)
    map_png_base64: str


class OpticalSarEvidence(BaseModel):
    optical_date: str | None = None
    radar_date: str | None = None
    compared_pixels: int  # usable in both images
    total_pixels: int
    pixel_area_m2: float | None = None  # only for grids in metres
    sar_threshold_db: float
    sar_threshold_source: str
    topics: list[TopicEvidence]
    caveat_ids: list[str]


class AnalyzeResponse(BaseModel):
    """What POST /api/analyze returns. `answer` is null for every non-ok status."""

    request_id: str
    status: AnalyzeStatus
    task_type: TaskType | None = None
    answer: str | None = None
    message: str | None = None  # what happened and what to do, for non-ok statuses
    model: ModelInfo | None = None
    caveats: list[str] = Field(default_factory=list)
    validation: ValidationResponse | None = None
    preview_png_base64: str | None = None
    evidence: ChangeEvidence | None = None  # two-image requests only (M5.2)
    optical_sar: OpticalSarEvidence | None = None  # optical + radar requests only (M7.2)
    trace: Trace
