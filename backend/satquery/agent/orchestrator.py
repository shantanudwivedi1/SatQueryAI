"""The M3 orchestrator: one request -> structured answer + user-safe trace.

Steps (run in order by agent.executor):
  1 interpret  (required)  query + file count -> task, unsupported, or clarification
  2 validate   (required)  reuse M1 validate_inputs (no previews)
  3 route      (required)  registry model cards -> one compatible model, or unsupported
  4 prepare    (required)  image bytes for the model (agent.inputs)
  5 infer      (required)  real adapter call, one at a time (agent.gate)
  6 integrate  (required)  answer + caveats + model info
  7 preview    (optional)  only if include_preview; failure becomes a caveat

Interpretation runs before validation (a small change from the plan's diagram):
it needs only the text and the file count, so out-of-scope requests are answered
at once. Since M5.2 it runs as its own first phase: the remaining steps are then
chosen from its result: the single-image steps above, or the two-image (change)
steps in agent/pair.py, or the optical + radar steps in agent/optical_sar.py (M7.2).
For two images it first looks at what sensors made them.

There is no fallback anywhere: a failure of the chosen model fails the request.
"""

import base64
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from satquery.agent.errors import (
    ClarificationNeeded,
    InferenceFailed,
    InvalidInput,
    ModelUnavailable,
    UnsupportedTask,
)
from satquery.agent.executor import RunResult, Step, run_steps
from satquery.agent.gate import DEFAULT_GATE, InferenceGate
from satquery.agent.inputs import prepare_vlm_image
from satquery.agent.interpreter import interpret
from satquery.agent.optical_sar import optical_sar_steps
from satquery.agent.pair import pair_steps
from satquery.agent.router import select_model
from satquery.agent.schemas import (
    AnalyzeResponse,
    AnalyzeStatus,
    InferenceRecord,
    ModelInfo,
    RequestedTask,
    StepRecord,
    StepStatus,
    TaskType,
    Trace,
    ValidationSummary,
)
from satquery.core.config import Settings, get_settings
from satquery.core.schemas import Level, Modality, PairMode
from satquery.geo.raster import open_raster
from satquery.geo.render import render_preview
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import (
    ModelOutputError,
    ModelUnavailableError,
    UnsupportedInputError,
    VLMRequest,
    VLMTask,
)
from satquery.validation import validate_inputs
from satquery.validation.single import validate_image

log = logging.getLogger(__name__)

_VLM_TASK = {TaskType.VQA_SINGLE: VLMTask.VQA, TaskType.CAPTION: VLMTask.CAPTION}


def analyze(
    files: list[tuple[str, str]],  # (path on disk, original filename)
    query: str,
    registry: ModelRegistry,
    requested: RequestedTask = RequestedTask.AUTO,
    benchmark_mode: bool = False,
    modality_override: Modality | None = None,
    include_preview: bool = False,
    settings: Settings | None = None,
    gate: InferenceGate = DEFAULT_GATE,
    modality_override_2: Modality | None = None,
) -> AnalyzeResponse:
    settings = settings or get_settings()
    started = time.perf_counter()
    request_id = uuid.uuid4().hex
    trace = Trace(
        request_id=request_id,
        started_at=datetime.now(UTC).isoformat(),
        query=query,
        requested_task=requested,
        file_count=len(files),
    )
    ctx: dict[str, Any] = {}  # values passed between steps (never put into the trace)

    overrides = [modality_override, modality_override_2]

    def look_at_sensors() -> tuple[list[Modality] | None, list[str]]:
        """(what each of the two images is, or None if one is unreadable; the errors)."""
        reports = []
        for (path, name), override in zip(files, overrides, strict=True):
            report, src = validate_image(path, name, benchmark_mode, override)
            if src is not None:
                src.close()
            reports.append(report)
        errors = [
            f"Image {i}: {c.message}"
            for i, r in enumerate(reports, 1)
            for c in r.checks
            if c.level == Level.ERROR
        ]
        if any(r.info is None for r in reports):
            return None, errors
        return [r.info.modality for r in reports], errors

    def step_interpret() -> dict:
        # Two images: the same words mean different things for two dates and for optical + radar.
        sensors, errors = look_at_sensors() if len(files) == 2 else (None, [])
        result = interpret(query, requested, len(files), sensors)
        if len(files) == 2 and sensors is None and result.outcome != "task":
            raise InvalidInput("The images did not pass validation: " + " ".join(errors))
        trace.interpretation = result
        if result.outcome == "unsupported":
            raise UnsupportedTask(result.message or "This request is not supported yet.")
        if result.outcome == "clarify":
            raise ClarificationNeeded(result.message or "Please rephrase the request.")
        ctx["task"] = result.task_type
        summary = {"task_type": result.task_type.value, "rule": result.rule}
        if result.topic:
            summary |= {"topic": result.topic, "form": result.form, "sensors": result.sensors}
        return summary | {"source": result.source}

    def step_validate() -> dict:
        report = validate_inputs(
            PairMode.SINGLE, files, benchmark_mode, [modality_override], with_previews=False
        )
        ctx["validation"] = report
        image = report.images[0]
        trace.validation = ValidationSummary(
            valid=report.valid,
            modality=image.info.modality if image.info else None,
            errors=[c.message for c in image.checks if c.level == Level.ERROR],
            warnings=[c.message for c in image.checks if c.level == Level.WARNING],
        )
        if not report.valid:
            raise InvalidInput(
                "The image did not pass validation: " + " ".join(trace.validation.errors)
            )
        ctx["info"] = image.info
        return {
            "valid": True,
            "modality": image.info.modality.value,
            "warnings": len(trace.validation.warnings),
        }

    def step_route() -> dict:
        info = ctx["info"]
        if info.modality == Modality.UNKNOWN:
            raise UnsupportedTask(
                "The image type could not be determined. "
                "Set the modality (modality_1) and try again."
            )
        decision = select_model(registry, ctx["task"], info.modality)
        trace.routing = decision
        if decision.selected is None:
            raise UnsupportedTask(
                f"No available model can do {decision.capability} on {info.modality.value} "
                "images yet."
                + (
                    " A radar image can be analysed only together with an optical image of the same "
                    "area: upload both."
                    if info.modality == Modality.SAR
                    else ""
                )
            )
        ctx["card"] = registry.card(decision.selected)
        return {"selected": decision.selected}

    def step_prepare() -> dict:
        card = ctx["card"]
        data, how = prepare_vlm_image(files[0][0], ctx["info"], card.input_max_side_px)
        ctx["image_bytes"] = data
        return {"image": how, "bytes": len(data)}

    def step_infer() -> dict:
        card = ctx["card"]
        adapter = registry.get(card.id)
        request = VLMRequest(
            task=_VLM_TASK[ctx["task"]],
            images=[
                {"data": ctx["image_bytes"], "modality": ctx["info"].modality, "label": files[0][1]}
            ],
            question=query if ctx["task"] == TaskType.VQA_SINGLE else None,
        )
        try:
            with gate.slot(settings.max_waiting, settings.model_wait_s) as waited:
                response = adapter.predict(request)
        except ModelUnavailableError as exc:
            raise ModelUnavailable(str(exc)) from exc
        except ModelOutputError as exc:
            raise InferenceFailed(str(exc)) from exc
        except UnsupportedInputError as exc:  # routing should prevent this; kept as a guard
            raise UnsupportedTask(str(exc)) from exc
        ctx.pop("image_bytes", None)  # release the image as soon as the model is done
        ctx["response"] = response
        trace.inference = InferenceRecord(
            model_id=response.model_id,
            model_version=response.model_version,
            prompt=response.prompt,
            finish_reason=response.finish_reason,
            reasoning_chars=response.reasoning_chars,
            waited_for_model_s=round(waited, 3),
            timings=response.timings,
        )
        return {"wall_s": response.timings.wall_s, "waited_s": round(waited, 3)}

    def step_integrate() -> dict:
        card, response, info = ctx["card"], ctx["response"], ctx["info"]
        caveats = []
        if response.is_mock:
            caveats.append("MOCK: placeholder text, not produced by any model.")
        elif not response.adapted:
            caveats.append(
                "Answer from a general vision-language model used zero-shot "
                "(not trained on remote sensing). Verify important details."
            )
        if info.modality == Modality.MULTISPECTRAL:
            caveats.append("Multispectral image shown to the model as a true-colour rendering.")
        caveats.extend(trace.validation.warnings if trace.validation else [])
        ctx["caveats"] = caveats
        ctx["model"] = ModelInfo(
            id=card.id,
            version=response.model_version,
            adapted=card.adapted,
            is_mock=response.is_mock,
            description=card.description,
        )
        return {"caveats": len(caveats)}

    def step_preview() -> dict:
        try:
            with open_raster(files[0][0]) as src:
                png = render_preview(src, ctx["info"].modality)
        except Exception as exc:  # optional step: report, do not fail the request
            raise InvalidInput(f"preview could not be rendered ({type(exc).__name__})") from exc
        ctx["preview"] = base64.b64encode(png).decode()
        return {"bytes": len(png)}

    def later_steps(task: TaskType | None) -> list[Step]:
        if task == TaskType.CROSS_MODAL:
            return optical_sar_steps(
                files=files,
                query=query,
                registry=registry,
                settings=settings,
                gate=gate,
                trace=trace,
                ctx=ctx,
                benchmark_mode=benchmark_mode,
                modality_overrides=overrides,
            )
        if len(files) == 2:
            return pair_steps(
                task=task,
                files=files,
                query=query,
                registry=registry,
                settings=settings,
                gate=gate,
                trace=trace,
                ctx=ctx,
                benchmark_mode=benchmark_mode,
                modality_overrides=overrides,
            )
        steps = [
            Step("validate", step_validate),
            Step("route", step_route),
            Step("prepare", step_prepare),
            Step("infer", step_infer),
            Step("integrate", step_integrate),
        ]
        if include_preview:
            steps.append(Step("preview", step_preview, required=False))
        return steps

    first = run_steps([Step("interpret", step_interpret)])
    if first.failure is not None:  # nothing else runs; list the planned steps as skipped
        skipped = [
            StepRecord(name=s.name, required=s.required, status=StepStatus.SKIPPED)
            for s in later_steps(None)
        ]
        result = RunResult(records=first.records + skipped, failure=first.failure)
    else:
        rest = run_steps(later_steps(ctx["task"]))
        result = RunResult(
            records=first.records + rest.records, failure=rest.failure, caveats=rest.caveats
        )
    trace.steps = result.records
    trace.total_ms = round((time.perf_counter() - started) * 1000, 1)

    failure = result.failure
    response = AnalyzeResponse(
        request_id=request_id,
        status=failure.status if failure else AnalyzeStatus.OK,
        task_type=ctx.get("task"),
        answer=None if failure else (ctx.get("answer") or ctx["response"].text),
        message=failure.message if failure else None,
        model=None if failure else ctx["model"],
        caveats=[] if failure else ctx["caveats"] + result.caveats,
        validation=ctx.get("validation"),
        preview_png_base64=None if failure else ctx.get("preview"),
        evidence=None if failure else ctx.get("evidence"),
        optical_sar=None if failure else ctx.get("optical_sar_evidence"),
        trace=trace,
    )
    if settings.save_traces:
        _save_trace(trace, settings)
    return response


def _save_trace(trace: Trace, settings: Settings) -> None:
    """Write the trace (only the trace: no images, no paths) when saving is enabled."""
    try:
        settings.trace_dir.mkdir(parents=True, exist_ok=True)
        path = settings.trace_dir / f"{trace.request_id}.json"
        path.write_text(json.dumps(trace.model_dump(mode="json"), indent=2, ensure_ascii=False))
    except OSError:
        log.exception("Could not save trace %s", trace.request_id)
