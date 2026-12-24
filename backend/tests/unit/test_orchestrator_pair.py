"""Two-image (change) path of the orchestrator (M5.2), on synthetic GeoTIFF pairs.

The change detector is the REAL one (M5.1). The VLM is the FakeVLM test double,
which records what it was sent; the real model is tested in test_change_real.py.
"""

import base64
from dataclasses import replace

import numpy as np
import pytest

from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeStatus, StepStatus, TaskType
from satquery.core.config import REPO_ROOT, get_settings
from satquery.registry.card import ModelCard
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ModelOutputError
from satquery.tools.change_adapter import ChangeDetectorAdapter

from ..agent_fakes import REAL_CARD, FakeVLM
from .test_change import BOX, painted, scene

CHANGE_CARD = {
    "id": "cva-otsu-change",
    "family": "algorithm",
    "description": "classical change detector",
    "capabilities": ["change_detect"],
    "modalities": ["optical_rgb", "multispectral"],
    "max_images": 2,
    "license": "project code",
    "license_verified": True,
    "adapted": False,
    "backend": {"kind": "builtin"},
}
TRUTH_FRACTION = (BOX[0].stop - BOX[0].start) * (BOX[1].stop - BOX[1].start) / (256 * 256)


def registry_with(fake_kwargs=None):
    vlm_card = ModelCard.model_validate(
        {**REAL_CARD, "capabilities": ["vqa_single", "caption", "change_describe"]}
    )
    fake = FakeVLM(vlm_card, **(fake_kwargs or {}))
    registry = ModelRegistry(
        [ModelCard.model_validate(CHANGE_CARD), vlm_card],
        factories={"builtin": ChangeDetectorAdapter, "ollama": lambda card: fake},
    )
    return registry, fake


@pytest.fixture
def settings(tmp_path):
    return replace(get_settings(), save_traces=False, trace_dir=tmp_path / "traces")


def pair(
    make_raster, before_name="site_20251201.tif", after_name="site_20251228.tif", after_data=None
):
    base = scene()
    size = {"width": 256, "height": 256, "dtype": "uint16"}  # the helper defaults to 64x64
    before = make_raster(before_name, data=base, **size)
    after = make_raster(
        after_name, data=painted(base) if after_data is None else after_data, **size
    )
    return before, after


def run(paths, query, registry, settings):
    files = [(str(p), p.name) for p in paths]
    return analyze(files, query, registry, settings=settings, gate=InferenceGate())


# --- change_detect: numbers from the map, no model ------------------------------------------


def test_has_anything_changed_is_answered_from_the_map(make_raster, settings):
    registry, fake = registry_with()
    response = run(pair(make_raster), "Has anything changed?", registry, settings)

    assert response.status == AnalyzeStatus.OK, response.message
    assert response.task_type == TaskType.CHANGE_DETECT
    assert response.answer.startswith("Yes: about 3.7% of the area")
    assert fake.requests == []  # no model involved
    assert response.model.id == "cva-otsu-change"
    evidence = response.evidence
    assert evidence.changed_fraction == pytest.approx(TRUTH_FRACTION, abs=0.002)
    assert evidence.largest_regions[0].area_m2 == pytest.approx(2400 * 100, rel=0.15)
    assert evidence.largest_regions[0].position == "centre"  # box centre: row 120, col 90 of 256
    assert base64.b64decode(evidence.change_map_png_base64).startswith(b"\x89PNG")
    assert [s.name for s in response.trace.steps] == [
        "interpret",
        "validate",
        "route",
        "align",
        "detect",
        "integrate",
    ]
    assert [r.selected for r in response.trace.routes] == ["cva-otsu-change"]
    assert any("classical detector" in c for c in response.caveats)


def test_identical_images_report_no_change(make_raster, settings):
    registry, _ = registry_with()
    base = scene().astype("uint16")
    response = run(pair(make_raster, after_data=base), "How much has changed?", registry, settings)
    assert response.status == AnalyzeStatus.OK
    assert response.answer.startswith("No change was detected")
    assert response.evidence.changed_pixels == 0


# --- change_describe: map + model ------------------------------------------------------------


def test_what_changed_uses_the_model_with_map_facts(make_raster, settings):
    registry, fake = registry_with({"answer": "A new bright structure appeared on the left."})
    response = run(pair(make_raster), "What changed?", registry, settings)

    assert response.status == AnalyzeStatus.OK, response.message
    assert response.task_type == TaskType.CHANGE_DESCRIBE
    assert response.answer.startswith("A new bright structure appeared on the left.")
    assert "Measured by the change map: about 3.7%" in response.answer
    sent = fake.requests[0]
    assert len(sent.images) == 2 and all(i.data.startswith(b"\x89PNG") for i in sent.images)
    assert "3.7%" in sent.context and sent.question == "What changed?"
    assert [r.capability for r in response.trace.routes] == ["change_detect", "change_describe"]
    assert response.trace.routing.selected == "fake-real-vlm"
    assert response.trace.inference is not None
    assert response.model.id == "fake-real-vlm"


def test_model_contradicting_the_map_gets_a_caveat(make_raster, settings):
    registry, _ = registry_with({"answer": "There is no change between the two images."})
    response = run(pair(make_raster), "Compare these two images", registry, settings)
    assert any("change map flags 3.7%" in c for c in response.caveats)


def test_model_failure_gives_no_answer_and_no_evidence(make_raster, settings):
    registry, _ = registry_with({"error": ModelOutputError("The model returned no answer.")})
    response = run(pair(make_raster), "What changed?", registry, settings)
    assert response.status == AnalyzeStatus.INFERENCE_FAILED
    assert response.answer is None and response.evidence is None


# --- Order, dates and caveats ------------------------------------------------------------------


def test_images_are_ordered_by_date_not_upload_order(make_raster, settings):
    registry, _ = registry_with()
    before, after = pair(make_raster)
    response = run([after, before], "Has anything changed?", registry, settings)  # later first
    assert (response.evidence.before, response.evidence.after) == ("2025-12-01", "2025-12-28")
    assert response.evidence.order_from == "dates"


def test_unknown_dates_use_upload_order_with_a_caveat(make_raster, settings):
    registry, _ = registry_with()
    paths = pair(make_raster, before_name="a.tif", after_name="b.tif")
    response = run(paths, "Has anything changed?", registry, settings)
    assert response.evidence.order_from == "upload order"
    assert any("first uploaded image was treated as the earlier" in c for c in response.caveats)


def test_different_seasons_get_a_caveat(make_raster, settings):
    registry, _ = registry_with()
    paths = pair(make_raster, before_name="s_20190330.tif", after_name="s_20251228.tif")
    response = run(paths, "Has anything changed?", registry, settings)
    assert any("different times of year" in c for c in response.caveats)


# --- Benchmark PNG pairs (no map coordinates), e.g. CDVQA/SECOND (M5.4) ----------------------------


def test_benchmark_png_pair_reports_pixels_not_area(make_raster, settings):
    registry, fake = registry_with()
    rng = np.random.default_rng(0)
    before_data = rng.normal(120, 12, (3, 256, 256)).clip(0, 255)
    after_data = before_data.copy()
    after_data[:, 100:140, 60:120] = np.array([30, 160, 40])[:, None, None]  # 40 x 60 px
    png = {"driver": "PNG", "crs": None, "width": 256, "height": 256}
    paths = [
        make_raster("before.png", data=before_data, **png),
        make_raster("after.png", data=after_data, **png),
    ]
    files = [(str(p), p.name) for p in paths]

    refused = analyze(
        files, "How much has changed?", registry, settings=settings, gate=InferenceGate()
    )
    assert refused.status == AnalyzeStatus.INVALID_INPUT  # PNG only in benchmark mode
    assert refused.evidence is None

    response = analyze(
        files,
        "How much has changed?",
        registry,
        benchmark_mode=True,
        settings=settings,
        gate=InferenceGate(),
    )
    assert response.status == AnalyzeStatus.OK, response.message
    assert response.evidence.changed_fraction == pytest.approx(40 * 60 / 256**2, abs=0.002)
    region = response.evidence.largest_regions[0]
    assert region.area_m2 is None  # no map coordinates: no m² / km²
    assert region.pixels == pytest.approx(40 * 60, rel=0.05)
    assert "pixels" in response.answer and "km²" not in response.answer
    assert response.evidence.order_from == "upload order"
    assert any("assume they are already aligned" in c for c in response.caveats)
    assert fake.requests == []


# --- Refusals ---------------------------------------------------------------------------------------


def test_radar_pair_is_refused_before_any_tool_runs(make_raster, settings):
    registry, fake = registry_with()
    optical = make_raster("o_20250101.tif")
    sar = make_raster("s_20250201.tif", count=2, dtype="float32", descriptions=["VV", "VH"])
    response = run([optical, sar], "What changed?", registry, settings)
    assert response.status == AnalyzeStatus.UNSUPPORTED_TASK
    assert "cannot show change over time" in response.message  # M7.2 wording
    assert fake.requests == [] and response.trace.routes == []


def test_pair_that_does_not_overlap_is_invalid(make_raster, settings):
    registry, _ = registry_with()
    a = make_raster("a_20190101.tif")
    b = make_raster("b_20250101.tif", origin=(230_000.0, 1_930_000.0))  # 10 km away
    response = run([a, b], "Has anything changed?", registry, settings)
    assert response.status == AnalyzeStatus.INVALID_INPUT and "do not overlap" in response.message


def test_unclear_two_image_request_runs_nothing(make_raster, settings):
    registry, fake = registry_with()
    response = run(pair(make_raster), "Describe both images", registry, settings)
    assert response.status == AnalyzeStatus.NEEDS_CLARIFICATION and fake.requests == []
    assert {s.status for s in response.trace.steps[1:]} == {StepStatus.SKIPPED}


# --- Privacy and registry --------------------------------------------------------------------------


def test_trace_holds_no_image_data(make_raster, settings):
    registry, _ = registry_with({"answer": "Some change."})
    response = run(pair(make_raster), "What changed?", registry, settings)
    trace_json = response.trace.model_dump_json()
    assert response.evidence.change_map_png_base64[:100] not in trace_json
    assert "iVBORw0KGgo" not in trace_json  # base64 PNG signature


def test_project_registry_routes_change_to_the_builtin_detector():
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    assert [c.id for c in registry.find("change_detect", "multispectral")] == ["cva-otsu-change"]
    assert [c.id for c in registry.find("change_describe", "multispectral")] == [
        "qwen3-vl-2b-ollama"
    ]
    assert isinstance(registry.get("cva-otsu-change"), ChangeDetectorAdapter)


def test_size_guard_refuses_huge_pairs(make_raster, settings, monkeypatch):
    from satquery.agent import pair as pair_module

    monkeypatch.setattr(pair_module, "MAX_GRID_PIXELS", 100 * 100)
    registry, _ = registry_with()
    response = run(pair(make_raster), "Has anything changed?", registry, settings)
    assert response.status == AnalyzeStatus.INVALID_INPUT and "2048" in response.message


def test_amount_question_is_not_answered_with_yes(make_raster, settings):
    registry, _ = registry_with()
    response = run(pair(make_raster), "What percentage of the area changed?", registry, settings)
    assert response.answer.startswith("About 3.7% of the area")
