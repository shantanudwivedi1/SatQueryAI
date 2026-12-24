"""Optical + radar path of the orchestrator (M7.2).

Steps after `interpret`:
  validate   M1 validate_inputs(OPTICAL_SAR): both images + pair checks
  route      the comparison tool, from the registry (no language model: it cannot read radar)
  align      pick the needed bands by NAME, put the radar on the optical image's grid
  compare    the M7.1 tool, one heavy job at a time (gate)
  integrate  answer, caveats and maps, all built from the measured maps
"""

import base64
from dataclasses import dataclass
from typing import Any

import numpy as np
from rasterio.io import DatasetReader

from satquery.agent.errors import InvalidInput, UnsupportedTask
from satquery.agent.executor import Step
from satquery.agent.gate import InferenceGate
from satquery.agent.optical_sar_rules import KIND
from satquery.agent.router import select_routes
from satquery.agent.schemas import (
    Interpretation,
    ModelInfo,
    OpticalSarEvidence,
    TaskType,
    TopicEvidence,
    Trace,
    ValidationSummary,
)
from satquery.core.config import Settings
from satquery.core.schemas import Level, Modality, PairMode
from satquery.geo.align import AlignmentError, align_pair
from satquery.geo.raster import open_raster
from satquery.registry.registry import ModelRegistry
from satquery.tools.optical_sar import (
    AGREEMENT_COLOURS,
    Agreement,
    Comparison,
    OpticalSarConfig,
    OpticalSarInputError,
    OpticalSarResult,
    caveat_items,
    render_agreement,
)
from satquery.validation import validate_inputs

CONFIG = OpticalSarConfig()
_OPTICAL_BANDS = {
    "green": {"b03", "b3", "green"},
    "red": {"b04", "b4", "red"},
    "nir": {"b08", "b8", "nir"},
}
_LEGEND = {
    Agreement.BOTH: "both sensors",
    Agreement.OPTICAL_ONLY: "only optical",
    Agreement.SAR_ONLY: "only radar",
    Agreement.SAR_WITHOUT_OPTICAL: "radar, no optical data there",
    Agreement.OPTICAL_WITHOUT_SAR: "optical, no radar data there",
}
AGREEMENT_CAVEAT = (
    "The overlap shows how far the two sensors agree, not how accurate either map is: there is no "
    "ground truth for this place."
)
NO_RADAR_VEGETATION_CAVEAT = (
    "The radar image has no VH band, so there is no radar vegetation map; only the optical one is "
    "used."
)
_PAIR_CHECK_IDS = {"overlap": "partial_overlap", "resolution": "pixel_size_differs"}


# --- Bands ---------------------------------------------------------------------------------------


def _named(src: DatasetReader) -> dict[str, int]:
    """Lower-case band name -> 0-based index."""
    return {d.strip().lower(): i for i, d in enumerate(src.descriptions) if d and d.strip()}


def optical_band_indexes(src: DatasetReader) -> dict[str, int]:
    names = _named(src)
    found = {
        band: names[n] for band, options in _OPTICAL_BANDS.items() for n in options if n in names
    }
    if len(found) == len(_OPTICAL_BANDS):
        return found
    if not names and src.count >= 4:
        raise InvalidInput(
            "The optical image has no band names, so the green, red and near-infrared bands cannot "
            "be identified. Name them (e.g. B03, B04, B08) and try again."
        )
    if "nir" not in found:
        raise InvalidInput(
            "The optical image has no near-infrared band (B08), which the water and vegetation "
            "maps need. A colour picture is not enough."
        )
    missing = " and ".join(b for b in _OPTICAL_BANDS if b not in found)
    raise InvalidInput(f"The optical image has no {missing} band, which the maps need.")


def radar_band_indexes(src: DatasetReader) -> dict[str, int]:
    names = _named(src)
    if "vv" in names:
        return {b: names[b] for b in ("vv", "vh") if b in names}
    if not names:
        raise InvalidInput(
            "The radar image has no band names, so VV and VH cannot be told apart. Name the bands "
            "and try again."
        )
    raise InvalidInput(
        "The radar image has no VV band. The water limit is only known for VV, so "
        f"{', '.join(sorted(n.upper() for n in names))} cannot be used."
    )


# --- Facts about one topic ------------------------------------------------------------------------


@dataclass
class Facts:
    """One class (water or vegetation) as each sensor maps it. None = that map is not used."""

    topic: str
    optical: np.ndarray | None
    radar: np.ndarray | None
    comparison: Comparison | None  # only when both maps are used
    area: np.ndarray  # pixels that percentages refer to
    pixel_area_m2: float | None

    def size(self, pixels: int) -> str:
        if self.pixel_area_m2 is None:
            return f"{pixels:,} pixels"
        m2 = pixels * self.pixel_area_m2
        return f"{m2 / 1e6:.2f} km²" if m2 >= 10_000 else f"{m2:,.0f} m²"

    def measured(self, mask: np.ndarray) -> str:
        n = int((mask & self.area).sum())
        return f"{self.size(n)} ({100 * n / max(1, int(self.area.sum())):.1f}%)"


def _present(mask: np.ndarray | None) -> bool:
    return mask is not None and int(mask.sum()) >= CONFIG.min_region_px


def _places(mask: np.ndarray) -> str:
    """The parts of the image that hold most of the class, e.g. 'centre and top'."""
    total = int(mask.sum())
    if not total:
        return "nowhere"
    rows, cols = (np.array_split(np.arange(n), 3) for n in mask.shape)
    shares = []
    for v, row in zip(("top", "middle", "bottom"), rows, strict=True):
        for h, col in zip(("left", "centre", "right"), cols, strict=True):
            name = {"middle-centre": "centre", "top-centre": "top", "bottom-centre": "bottom"}.get(
                f"{v}-{h}", f"{v}-{h}"
            )
            part = mask[row[0] : row[-1] + 1, col[0] : col[-1] + 1] if len(row) and len(col) else []
            shares.append((float(np.sum(part)) / total, name))
    top = sorted(shares, reverse=True)[:3]
    names = [name for share, name in top if share >= 0.15] or [top[0][1]]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _facts(topic: str, r: OpticalSarResult, sensors: list[str]) -> Facts:
    optical = {"water": r.optical_water, "vegetation": r.optical_vegetation}[topic]
    radar = {"water": r.sar_water, "vegetation": r.sar_vegetation}[topic]
    comparison = {"water": r.water, "vegetation": r.vegetation}[topic]
    optical = optical if "optical" in sensors else None
    radar = radar if "radar" in sensors else None
    if optical is None or radar is None:
        comparison = None
    if comparison is not None:
        codes = (Agreement.BOTH, Agreement.OPTICAL_ONLY, Agreement.SAR_ONLY, Agreement.NEITHER)
        area = np.isin(comparison.agreement, codes)
    else:
        area = r.sar_valid if optical is None else r.optical_valid
    return Facts(topic, optical, radar, comparison, area, r.pixel_area_m2)


# --- Sentences --------------------------------------------------------------------------------------


def _amounts(f: Facts) -> str:
    if f.optical is None:
        return f"The radar image shows {f.measured(f.radar)} of {f.topic}."
    if f.radar is None:
        return f"The optical image shows {f.measured(f.optical)} of {f.topic}."
    o, s = (int((m & f.area).sum()) for m in (f.optical, f.radar))
    more = (
        "Both show the same amount." if o == s
        else f"The {'optical' if o > s else 'radar'} image shows more."
    )  # fmt: skip
    return (
        f"The optical image shows {f.measured(f.optical)} of {f.topic} and the radar image "
        f"{f.measured(f.radar)}, as a share of the area both cover. {more}"
    )


def _unconfirmed(f: Facts) -> str:
    """What one sensor sees where the other has no data."""
    out = ""
    if f.comparison is not None:
        c = f.comparison.counts
        if c["sar_without_optical"] >= CONFIG.min_region_px:
            out += (
                f" Radar also shows {f.size(c['sar_without_optical'])} of {f.topic} where the "
                "optical image has no usable data."
            )
        if c["optical_without_sar"] >= CONFIG.min_region_px:
            out += (
                f" The optical image also shows {f.size(c['optical_without_sar'])} of {f.topic} "
                "where the radar image has no data."
            )
    return out


def _agreement(f: Facts) -> str:
    if f.comparison is None:
        return _amounts(f)
    c = f.comparison
    if c.iou is None:
        return f"Where both images have data, neither sensor shows any {f.topic}."
    codes = c.agreement
    parts = [f"both show {f.topic} on {f.size(c.counts['both'])}"]
    for key, code, name in (
        ("optical_only", Agreement.OPTICAL_ONLY, "only optical"),
        ("sar_only", Agreement.SAR_ONLY, "only radar"),
    ):
        n = c.counts[key]
        where = f" (mostly {_places(codes == code)})" if n else ""
        parts.append(f"{name} on {f.size(n)}{where}")
    return (
        f"{f.topic.capitalize()}: {'; '.join(parts)}. The two maps overlap by {c.iou:.2f} "
        "(1 = identical, 0 = no overlap)."
    )


def _where(f: Facts) -> str:
    out = []
    for name, mask in (("optical", f.optical), ("radar", f.radar)):
        if mask is not None:
            mask = mask & f.area  # the same area as the amounts
            out.append(
                f"The {name} image shows {f.topic} mainly in the {_places(mask)} of the image "
                f"({f.size(int(mask.sum()))})."
                if _present(mask)
                else f"The {name} image shows no {f.topic}."
            )
    return " ".join(out) + " See the map."


def _yes_no(f: Facts) -> str:
    seen = {"optical": _present(f.optical), "radar": _present(f.radar)}
    if f.optical is None or f.radar is None:
        name = "radar" if f.optical is None else "optical"
        if seen[name]:
            return f"Yes: the {name} image shows {f.topic}. {_amounts(f)}"
        return f"No: the {name} image shows no {f.topic}."
    if f.topic == "vegetation":  # the radar map is experimental, so it does not decide
        lead = "Yes: the optical image shows vegetation." if seen["optical"] else (
            "No: the optical image shows no vegetation."
        )  # fmt: skip
        return f"{lead} {_amounts(f)} The radar map is experimental and only a hint."
    if not any(seen.values()):
        return f"No: neither the optical nor the radar image shows {f.topic}."
    counts = f.comparison.counts
    if counts["both"] >= CONFIG.min_region_px:
        return f"Yes: both the optical and the radar image show {f.topic}. {_amounts(f)}"
    if all(seen.values()):
        return (
            f"The sensors disagree: each shows {f.topic}, but not in the same places. {_amounts(f)}"
        )
    name, other = ("optical", "radar") if seen["optical"] else ("radar", "optical")
    without = counts["optical_without_sar" if name == "optical" else "sar_without_optical"]
    alone = counts["optical_only" if name == "optical" else "sar_only"]
    if without > alone:
        return (
            f"The {name} image shows {f.topic} ({f.size(without)}) where the {other} image has no "
            f"usable data, so the {other} image cannot confirm it."
        )
    return (
        f"The sensors disagree: only the {name} image shows {f.topic} ({f.size(alone)}); the "
        f"{other} image shows none there."
    )


def build_answer(facts: list[Facts], form: str, query: str) -> str:
    text = query.lower()
    sentences = {
        "amount": _amounts, "where": _where, "yes_no": _yes_no,
        "agreement": _agreement, "describe": lambda f: f"{_amounts(f)} {_where(f)}",
    }[form]  # fmt: skip
    answer = " ".join(sentences(f) + (_unconfirmed(f) if form != "yes_no" else "") for f in facts)
    if match := KIND.search(text):
        answer += (
            f" The maps show {' and '.join(f.topic for f in facts)}, not which kind, so they cannot "
            f"confirm that it is what you call '{match.group(0)}'."
        )
    if "cloud" in text:
        answer += (
            " Radar passes through clouds, but no cloud mask was given, so this pair cannot show "
            "which places were cloudy."
        )
    return answer


# --- Evidence -----------------------------------------------------------------------------------------


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _topic_evidence(f: Facts, base: np.ndarray) -> TopicEvidence:
    if f.comparison is not None:
        codes = f.comparison.agreement
        legend = {_LEGEND[c]: _hex(v) for c, v in AGREEMENT_COLOURS.items() if (codes == c).any()}
        maps = [f"optical_{f.topic}", f"radar_{f.topic}", f"{f.topic}_agreement"]
    else:
        name, mask = ("radar", f.radar) if f.optical is None else ("optical", f.optical)
        codes = np.where(mask, Agreement.BOTH, Agreement.NOT_COMPARED).astype(np.uint8)
        legend = {f"{f.topic} ({name})": _hex(AGREEMENT_COLOURS[Agreement.BOTH])}
        maps = [f"{name}_{f.topic}"]
    return TopicEvidence(
        topic=f.topic,
        maps=maps,
        area_pixels=int(f.area.sum()),
        optical_pixels=None if f.optical is None else int((f.optical & f.area).sum()),
        radar_pixels=None if f.radar is None else int((f.radar & f.area).sum()),
        counts=f.comparison.counts if f.comparison else None,
        overlap=None
        if f.comparison is None or f.comparison.iou is None
        else round(f.comparison.iou, 4),
        experimental_radar=f.topic == "vegetation" and f.radar is not None,
        legend=legend,
        map_png_base64=base64.b64encode(render_agreement(base, codes)).decode(),
    )


# --- The steps ------------------------------------------------------------------------------------------


def optical_sar_steps(
    *,
    files: list[tuple[str, str]],
    query: str,
    registry: ModelRegistry,
    settings: Settings,
    gate: InferenceGate,
    trace: Trace,
    ctx: dict[str, Any],
    benchmark_mode: bool,
    modality_overrides: list[Modality | None],
) -> list[Step]:
    def request() -> Interpretation:
        return trace.interpretation

    def step_validate() -> dict:
        report = validate_inputs(
            PairMode.OPTICAL_SAR, files, benchmark_mode, modality_overrides, with_previews=False
        )
        ctx["validation"] = report
        image_checks = [(f"Image {i + 1}: ", img.checks) for i, img in enumerate(report.images)]
        # The date gap is left out here: the tool's own caveat states it, whatever its size.
        pair_checks = [c for c in report.pair.checks if c.name != "dates"] if report.pair else []
        errors, warns = (
            [p + c.message for p, cs in image_checks for c in cs if c.level == level]
            + [c.message for c in pair_checks if c.level == level]
            for level in (Level.ERROR, Level.WARNING)
        )
        infos = [img.info for img in report.images]
        trace.validation = ValidationSummary(
            valid=report.valid,
            modality=infos[0].modality if infos[0] else None,
            errors=errors,
            warnings=warns,
        )
        if not report.valid:
            raise InvalidInput("The images did not pass validation: " + " ".join(errors))
        radar = next(i for i, info in enumerate(infos) if info.modality == Modality.SAR)
        ctx["order"] = (1 - radar, radar)  # positions of the optical and the radar image
        ctx["infos"] = infos
        ctx["pair_caveats"] = [
            (_PAIR_CHECK_IDS[c.name], c.message)
            for c in pair_checks
            if c.level == Level.WARNING and c.name in _PAIR_CHECK_IDS
        ]
        return {
            "valid": True,
            "modalities": [i.modality.value for i in infos],
            "warnings": len(warns),
        }

    def step_route() -> dict:
        decisions = select_routes(registry, TaskType.CROSS_MODAL, Modality.SAR)
        trace.routes, trace.routing = decisions, decisions[0]
        if decisions[0].selected is None:
            raise UnsupportedTask("No available tool can compare optical and radar images.")
        ctx["card"] = registry.card(decisions[0].selected)
        return {"selected": decisions[0].selected}

    def step_align() -> dict:
        optical_at, radar_at = ctx["order"]
        with open_raster(files[optical_at][0]) as optical, open_raster(files[radar_at][0]) as radar:
            for name, src in (("optical", optical), ("radar", radar)):
                if src.width * src.height > CONFIG.max_pixels:
                    raise InvalidInput(
                        f"The {name} image is {src.width}×{src.height} px; this machine is limited "
                        "to 2048×2048 px. Crop the images first."
                    )
            o, s = optical_band_indexes(optical), radar_band_indexes(radar)
            if (
                "vh" not in s
                and request().sensors == ["radar"]
                and request().topic in ("vegetation", "overview")
            ):
                raise InvalidInput(
                    "The radar image has no VH band, which the radar vegetation map needs."
                )
            try:
                pair = align_pair(optical, radar)
            except AlignmentError as exc:
                raise InvalidInput(f"The images could not be lined up: {exc}") from exc
        ctx["bands"] = {k: pair.reference[i] for k, i in o.items()} | {
            k: pair.other[i] for k, i in s.items()
        }
        ctx["grid"] = (pair.transform, pair.crs)
        ctx["dates"] = tuple(ctx["infos"][i].acquired for i in ctx["order"])
        return {
            "grid": list(pair.reference.shape[1:]),
            "optical_bands": sorted(o),
            "radar_bands": sorted(s),
            "optical_date": ctx["dates"][0],
            "radar_date": ctx["dates"][1],
        }

    def step_compare() -> dict:
        transform, crs = ctx["grid"]
        try:
            with gate.slot(settings.max_waiting, settings.model_wait_s):
                result = registry.get(ctx["card"].id).run(
                    **ctx["bands"], transform=transform, crs=crs
                )
        except OpticalSarInputError as exc:
            raise InvalidInput(str(exc)) from exc
        ctx["result"] = result
        return {
            "compared_pixels": result.common_pixels,
            "water_overlap": None if result.water.iou is None else round(result.water.iou, 4),
            "sar_threshold_db": round(result.sar_threshold_db, 2),
            "sar_threshold_source": result.sar_threshold_source,
        }

    def step_integrate() -> dict:
        r: OpticalSarResult = ctx["result"]
        asked, sensors = request(), request().sensors
        topics = ["water", "vegetation"] if asked.topic == "overview" else [asked.topic]
        facts = [_facts(t, r, sensors) for t in topics]
        base = ctx["bands"]["nir"] if "optical" in sensors else r.vv_db

        wanted = {"smooth_surface", "fixed_threshold"} if "water" in topics else set()
        if "vegetation" in topics:
            wanted |= {"radar_vegetation_experimental"}
        if "radar" not in sensors:
            wanted = set()
        if "optical" in sensors:
            wanted |= {"no_cloud_mask", "offset_suspected"}
        if len(sensors) == 2:
            wanted |= {"date_gap", "dates_unknown", "missing_data"}
        items = [(k, text) for k, text in caveat_items(r, *ctx["dates"]) if k in wanted]
        if "vegetation" in topics and "radar" in sensors and r.sar_vegetation is None:
            items.append(("no_radar_vegetation", NO_RADAR_VEGETATION_CAVEAT))
        if len(sensors) == 2 and (asked.form == "agreement" or asked.topic == "overview"):
            items.append(("agreement_not_accuracy", AGREEMENT_CAVEAT))
        items += ctx["pair_caveats"]
        texts = [text for _, text in items]
        texts += [w for w in trace.validation.warnings if w not in texts]

        ctx["answer"] = build_answer(facts, asked.form, query)
        ctx["caveats"] = texts
        ctx["optical_sar_evidence"] = OpticalSarEvidence(
            optical_date=ctx["dates"][0],
            radar_date=ctx["dates"][1],
            compared_pixels=r.common_pixels,
            total_pixels=int(r.ndwi.size),
            pixel_area_m2=r.pixel_area_m2,
            sar_threshold_db=round(r.sar_threshold_db, 2),
            sar_threshold_source=r.sar_threshold_source,
            topics=[_topic_evidence(f, base) for f in facts],
            caveat_ids=[k for k, _ in items],
        )
        card = ctx["card"]
        ctx["model"] = ModelInfo(
            id=card.id, version=None, adapted=False, is_mock=False, description=card.description
        )
        for key in ("bands", "result"):  # free the large arrays
            ctx.pop(key, None)
        return {"caveats": len(texts), "topics": topics}

    return [
        Step("validate", step_validate),
        Step("route", step_route),
        Step("align", step_align),
        Step("compare", step_compare),
        Step("integrate", step_integrate),
    ]
