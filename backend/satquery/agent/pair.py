"""Two-image (change) path of the orchestrator (M5.2).

Steps after `interpret`:
  validate   (required)  M1 validate_inputs(BITEMPORAL): both images + pair checks
  route      (required)  change detector (+ a model for change_describe), from the registry
  align      (required)  order by acquisition date, put both on one grid (geo.align)
  detect     (required)  classical change detector (M5.1), one heavy job at a time (gate)
  infer      (required, change_describe only)  VLM explains, given both images + map facts
  integrate  (required)  answer, caveats, evidence (numbers + change-map image)

Numbers (how much, where) always come from the change map, never from the model.
"""

import base64
import math
import warnings
from datetime import date
from typing import Any

import numpy as np
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile

from satquery.agent.errors import (
    InferenceFailed,
    InvalidInput,
    ModelUnavailable,
    UnsupportedTask,
)
from satquery.agent.executor import Step
from satquery.agent.gate import InferenceGate
from satquery.agent.router import CAPABILITY, select_routes
from satquery.agent.schemas import (
    ChangeEvidence,
    ChangeRegion,
    InferenceRecord,
    ModelInfo,
    TaskType,
    Trace,
    ValidationSummary,
)
from satquery.core.config import Settings
from satquery.core.schemas import Level, Modality, PairMode
from satquery.geo.align import AlignmentError, align_pair
from satquery.geo.raster import open_raster, rgb_band_indexes
from satquery.geo.render import percentile_stretch
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import (
    ModelOutputError,
    ModelUnavailableError,
    UnsupportedInputError,
    VLMRequest,
    VLMTask,
)
from satquery.tools.change import ChangeConfig, ChangeInputError, render_change_overlay
from satquery.validation import validate_inputs

DETECTOR_CAVEAT = (
    "Change map from a classical detector (no AI model): it shows where pixel values changed, "
    "not why. Seasons, crops, clouds and shadows also count as change."
)
VLM_MAX_SIDE = 1024
MAX_GRID_PIXELS = ChangeConfig().max_pixels


# --- Small helpers -------------------------------------------------------------------


def _position(bbox: tuple[float, float, float, float], transform, shape) -> str:
    """'top-left' ... 'bottom-right' (or 'centre') for a region's bounding box."""
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    col, row = ~transform @ (cx, cy)
    height, width = shape
    vertical = ("top", "middle", "bottom")[min(2, int(3 * row / height))]
    horizontal = ("left", "centre", "right")[min(2, int(3 * col / width))]
    if vertical == "middle" and horizontal == "centre":
        return "centre"
    if vertical == "middle":
        return f"middle-{horizontal}"
    return f"{vertical}-{horizontal}" if horizontal != "centre" else vertical


def _area_text(region: ChangeRegion) -> str:
    if region.area_m2 is None:
        return f"{region.pixels:,} pixels"
    if region.area_m2 >= 10_000:
        return f"{region.area_m2 / 1e6:.2f} km²"
    return f"{region.area_m2:,.0f} m²"


def _months_apart(a: str, b: str) -> int:
    """Distance between the months of year (0-6), e.g. March vs December = 3."""
    diff = abs(date.fromisoformat(a).month - date.fromisoformat(b).month)
    return min(diff, 12 - diff)


def _rgb_png(array: np.ndarray, rgb: tuple[int, int, int], max_side: int) -> bytes:
    """True-colour PNG of an aligned (bands, H, W) array, longest side <= max_side."""
    step = max(1, math.ceil(max(array.shape[1:]) / max_side))
    small = array[:, ::step, ::step]
    channels = [percentile_stretch(np.ma.masked_invalid(small[i - 1])) for i in rgb]
    out = np.stack(channels)
    with warnings.catch_warnings(), MemoryFile() as memfile:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with memfile.open(
            driver="PNG", width=out.shape[2], height=out.shape[1], count=3, dtype="uint8"
        ) as dst:
            dst.write(out)
        return memfile.read()


# --- The steps --------------------------------------------------------------------------


def pair_steps(
    *,
    task: TaskType | None,
    files: list[tuple[str, str]],
    query: str,
    registry: ModelRegistry,
    settings: Settings,
    gate: InferenceGate,
    trace: Trace,
    ctx: dict[str, Any],
    benchmark_mode: bool,
    modality_override: Modality | None,
) -> list[Step]:
    """The step list for a two-image request (task None = interpretation failed)."""

    def step_validate() -> dict:
        report = validate_inputs(
            PairMode.BITEMPORAL,
            files,
            benchmark_mode,
            [modality_override, None],
            with_previews=False,
        )
        ctx["validation"] = report
        image_checks = [(f"Image {i + 1}: ", img.checks) for i, img in enumerate(report.images)]
        pair_checks = report.pair.checks if report.pair else []
        errors = [p + c.message for p, cs in image_checks for c in cs if c.level == Level.ERROR]
        errors += [c.message for c in pair_checks if c.level == Level.ERROR]
        warns = [p + c.message for p, cs in image_checks for c in cs if c.level == Level.WARNING]
        warns += [c.message for c in pair_checks if c.level == Level.WARNING]
        infos = [img.info for img in report.images]
        trace.validation = ValidationSummary(
            valid=report.valid,
            modality=infos[0].modality if infos[0] else None,
            errors=errors,
            warnings=warns,
        )
        if any(info and info.modality == Modality.SAR for info in infos):
            raise UnsupportedTask(
                "Radar (SAR) images are not supported for change analysis yet "
                "(optical + radar analysis is planned for M7)."
            )
        if not report.valid:
            raise InvalidInput("The images did not pass validation: " + " ".join(errors))
        ctx["infos"] = infos
        return {
            "valid": True,
            "modalities": [i.modality.value for i in infos],
            "warnings": len(warns),
        }

    def step_route() -> dict:
        modalities = {info.modality for info in ctx["infos"]}
        if Modality.UNKNOWN in modalities:
            raise UnsupportedTask("The image type could not be determined for both images.")
        # Different optical types (RGB vs multispectral) are compared on their RGB bands.
        modality = (
            Modality.MULTISPECTRAL
            if modalities == {Modality.MULTISPECTRAL}
            else Modality.OPTICAL_RGB
        )
        decisions = select_routes(registry, task, modality)
        trace.routes = decisions
        trace.routing = next(d for d in decisions if d.capability == CAPABILITY[task])
        missing = [d.capability for d in decisions if d.selected is None]
        if missing:
            raise UnsupportedTask(
                f"No available tool or model can do {', '.join(missing)} on {modality.value} images."
            )
        ctx["modality"] = modality
        ctx["cards"] = {d.capability: registry.card(d.selected) for d in decisions}
        return {"selected": [d.selected for d in decisions]}

    def step_align() -> dict:
        (path_a, _), (path_b, _) = files
        info_a, info_b = ctx["infos"]
        order_from = "upload order"
        if info_a.acquired and info_b.acquired:
            order_from = "dates"
            if info_b.acquired < info_a.acquired:  # uploaded later image first: swap
                (path_a, info_a), (path_b, info_b) = (path_b, info_b), (path_a, info_a)
        with open_raster(path_a) as before, open_raster(path_b) as after:
            if before.width * before.height > MAX_GRID_PIXELS:
                raise InvalidInput(
                    f"The earlier image is {before.width}×{before.height} px; change analysis on "
                    "this machine is limited to 2048×2048 px. Crop the images first."
                )
            try:
                pair = align_pair(before, after)
            except AlignmentError as exc:
                raise InvalidInput(f"The images could not be lined up: {exc}") from exc
            if before.count == after.count:
                bands = None  # same layout: compare all bands
                rgb, _ = rgb_band_indexes(before)
            else:  # e.g. RGB PNG vs 4-band GeoTIFF: compare the shared colour bands
                bands = (
                    [i - 1 for i in rgb_band_indexes(before)[0]],
                    [i - 1 for i in rgb_band_indexes(after)[0]],
                )
                rgb = (1, 2, 3)
        ctx["before"] = pair.reference if bands is None else pair.reference[bands[0]]
        ctx["after"] = pair.other if bands is None else pair.other[bands[1]]
        ctx["rgb"], ctx["grid"] = rgb, (pair.transform, pair.crs)
        ctx["dates"] = (info_a.acquired, info_b.acquired)
        ctx["order_from"] = order_from
        return {
            "grid": list(ctx["before"].shape[1:]),
            "bands": int(ctx["before"].shape[0]),
            "order_from": order_from,
            "before": info_a.acquired,
            "after": info_b.acquired,
        }

    def step_detect() -> dict:
        transform, crs = ctx["grid"]
        detector = registry.get(ctx["cards"]["change_detect"].id)
        try:
            with gate.slot(settings.max_waiting, settings.model_wait_s):
                result = detector.run(ctx["before"], ctx["after"], transform=transform, crs=crs)
        except ChangeInputError as exc:
            raise InvalidInput(str(exc)) from exc
        ctx["change"] = result
        return {
            "changed_fraction": round(result.changed_fraction, 4),
            "regions": result.region_count,
            "threshold": round(result.threshold, 4),
            "threshold_source": result.threshold_source,
        }

    def _evidence() -> ChangeEvidence:
        result = ctx["change"]
        transform, crs = ctx["grid"]
        shape = result.mask.shape
        metres = crs is not None and crs.is_projected and crs.linear_units == "metre"
        regions = [
            ChangeRegion(
                pixels=r.pixels, area_m2=r.area_m2, position=_position(r.bbox, transform, shape)
            )
            for r in result.regions[:5]
        ]
        before, after = ctx["dates"]
        return ChangeEvidence(
            before=before,
            after=after,
            order_from=ctx["order_from"],
            changed_fraction=round(result.changed_fraction, 4),
            changed_pixels=result.changed_pixels,
            valid_pixels=result.valid_pixels,
            region_count=result.region_count,
            largest_regions=regions,
            threshold=round(result.threshold, 4),
            threshold_source=result.threshold_source,
            pixel_area_m2=abs(transform.a * transform.e) if metres else None,
        )

    def step_infer() -> dict:
        evidence = _evidence()
        ctx["evidence"] = evidence
        pct = 100 * evidence.changed_fraction
        places = ", ".join(dict.fromkeys(r.position for r in evidence.largest_regions[:3]))
        context = (
            f"An automatic change detector (not an AI model) found that about {pct:.1f}% of the "
            f"area changed, in {evidence.region_count} separate regions"
            + (f"; the largest are in the {places} of the image." if places else ".")
        )
        card = ctx["cards"]["change_describe"]
        images = [
            {
                "data": _rgb_png(ctx[key], ctx["rgb"], VLM_MAX_SIDE),
                "modality": ctx["modality"],
                "label": label,
            }
            for key, label in (("before", "earlier image"), ("after", "later image"))
        ]
        request = VLMRequest(
            task=VLMTask.CHANGE_DESCRIBE, images=images, question=query or None, context=context
        )
        try:
            with gate.slot(settings.max_waiting, settings.model_wait_s) as waited:
                response = registry.get(card.id).predict(request)
        except ModelUnavailableError as exc:
            raise ModelUnavailable(str(exc)) from exc
        except ModelOutputError as exc:
            raise InferenceFailed(str(exc)) from exc
        except UnsupportedInputError as exc:
            raise UnsupportedTask(str(exc)) from exc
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
        result = ctx["change"]
        evidence = ctx.get("evidence") or _evidence()
        evidence.change_map_png_base64 = base64.b64encode(
            render_change_overlay(ctx["after"], result.mask, rgb=ctx["rgb"])
        ).decode()
        ctx["evidence"] = evidence
        pct = 100 * evidence.changed_fraction
        measured = (
            f"about {pct:.1f}% of the area covered by both images changed "
            f"({evidence.region_count} separate region{'s' if evidence.region_count != 1 else ''})"
        )
        caveats = [DETECTOR_CAVEAT]
        if task == TaskType.CHANGE_DETECT:
            if result.changed_pixels == 0:
                answer = "No change was detected: no part of the compared area passed the change threshold."
            else:
                largest = evidence.largest_regions[0]
                # "Yes:" only answers "has it changed?"; amount/where questions get the facts.
                yes_no = trace.interpretation and trace.interpretation.rule == "change_existence"
                lead = f"Yes: {measured}" if yes_no else measured[0].upper() + measured[1:]
                answer = (
                    f"{lead}. The largest change is about {_area_text(largest)}, "
                    f"in the {largest.position} of the image."
                )
            card = ctx["cards"]["change_detect"]
            ctx["model"] = ModelInfo(
                id=card.id, version=None, adapted=False, is_mock=False, description=card.description
            )
        else:
            response, card = ctx["response"], ctx["cards"]["change_describe"]
            answer = f"{response.text}\n\nMeasured by the change map: {measured}."
            said_no_change = any(
                p in response.text.lower()
                for p in (
                    "no change",
                    "no significant change",
                    "no visible change",
                    "no differences",
                    "no difference",
                    "nothing has changed",
                )
            )
            if said_no_change and pct >= 1:
                caveats.append(
                    f"The model said there is little or no change, but the change map flags "
                    f"{pct:.1f}% of the area. Rely on the map for where pixels changed."
                )
            caveats.append(
                "MOCK: placeholder text, not produced by any model."
                if response.is_mock
                else "Explanation from a general vision-language model used zero-shot "
                "(not trained on remote sensing). Verify important details."
            )
            ctx["model"] = ModelInfo(
                id=card.id,
                version=response.model_version,
                adapted=card.adapted,
                is_mock=response.is_mock,
                description=card.description,
            )
        before, after = ctx["dates"]
        if ctx["order_from"] == "upload order":
            caveats.append(
                "Acquisition dates unknown: the first uploaded image was treated as "
                "the earlier one."
            )
        elif _months_apart(before, after) >= 3:
            caveats.append(
                f"The images are from different times of year ({before} vs {after}); seasonal "
                "differences in crops, vegetation and water are counted as change."
            )
        caveats.extend(trace.validation.warnings if trace.validation else [])
        ctx["answer"], ctx["caveats"] = answer, caveats
        for key in ("before", "after", "change"):  # free the large arrays
            ctx.pop(key, None)
        return {"caveats": len(caveats)}

    steps = [
        Step("validate", step_validate),
        Step("route", step_route),
        Step("align", step_align),
        Step("detect", step_detect),
    ]
    if task == TaskType.CHANGE_DESCRIBE:
        steps.append(Step("infer", step_infer))
    steps.append(Step("integrate", step_integrate))
    return steps
