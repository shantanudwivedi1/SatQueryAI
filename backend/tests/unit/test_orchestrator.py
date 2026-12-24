"""Orchestrator end to end with a FakeVLM test double: every status and the trace."""

import json
from dataclasses import replace

import pytest

from satquery.agent import orchestrator
from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeStatus, RequestedTask, StepStatus, TaskType
from satquery.core.config import get_settings
from satquery.core.schemas import Modality
from satquery.tools.base import ModelOutputError, ModelUnavailableError

from ..agent_fakes import make_registry


@pytest.fixture
def settings(tmp_path):
    return replace(get_settings(), save_traces=False, trace_dir=tmp_path / "traces")


def files_for(*paths):
    return [(str(p), p.name) for p in paths]


def run(paths, query, registry, settings, **kwargs):
    return analyze(
        files_for(*paths), query, registry, settings=settings, gate=InferenceGate(), **kwargs
    )


def step_status(response):
    return {s.name: s.status for s in response.trace.steps}


S2 = {"count": 4, "dtype": "uint16", "descriptions": ["B02", "B03", "B04", "B08"]}


# --- Success ---------------------------------------------------------------------


def test_vqa_on_multispectral_geotiff(make_raster, settings):
    registry, fake = make_registry(answer="Yes")
    response = run([make_raster("s2_20251213.tif", **S2)], "Is there water?", registry, settings)

    assert response.status == AnalyzeStatus.OK
    assert (response.task_type, response.answer) == (TaskType.VQA_SINGLE, "Yes")
    assert response.model.id == "fake-real-vlm" and response.model.is_mock is False
    assert any("zero-shot" in c for c in response.caveats)
    assert any("true-colour rendering" in c for c in response.caveats)

    sent = fake.requests[0]
    assert sent.question == "Is there water?" and sent.images[0].modality == Modality.MULTISPECTRAL
    assert sent.images[0].data.startswith(b"\x89PNG")  # GeoTIFF was rendered

    trace = response.trace
    assert set(step_status(response).values()) == {StepStatus.OK}
    assert [s.name for s in trace.steps] == [
        "interpret",
        "validate",
        "route",
        "prepare",
        "infer",
        "integrate",
    ]
    assert trace.interpretation.rule == "question_mark"
    assert trace.routing.selected == "fake-real-vlm"
    assert trace.inference.reasoning_chars == 123 and trace.inference.model_version == "fake-1"
    assert trace.total_ms > 0


def test_caption_sends_no_question(make_raster, settings):
    registry, fake = make_registry(answer="A city with a lake.")
    response = run([make_raster("rgb.tif")], "Describe this image", registry, settings)
    assert response.task_type == TaskType.CAPTION and response.answer == "A city with a lake."
    assert fake.requests[0].question is None


def test_benchmark_png_is_sent_unchanged(make_raster, settings):
    registry, fake = make_registry()
    png = make_raster("bench.png", driver="PNG", crs=None)
    response = run([png], "Is there water?", registry, settings, benchmark_mode=True)
    assert response.status == AnalyzeStatus.OK
    assert fake.requests[0].images[0].data == png.read_bytes()
    assert any("benchmark mode" in c for c in response.caveats)  # validation warning surfaced


def test_explicit_task_overrides_rules(make_raster, settings):
    registry, _ = make_registry()
    response = run(
        [make_raster("rgb.tif")], "roads", registry, settings, requested=RequestedTask.CAPTION
    )
    assert response.status == AnalyzeStatus.OK and response.trace.interpretation.source == "user"


# --- Every failure status ------------------------------------------------------------


def test_unsupported_change_question_never_reaches_the_model(make_raster, settings):
    registry, fake = make_registry()
    response = run([make_raster("rgb.tif")], "What changed since 2019?", registry, settings)
    assert response.status == AnalyzeStatus.UNSUPPORTED_TASK
    assert response.answer is None and "two images" in response.message  # M5.2 wording
    assert fake.requests == []
    assert step_status(response)["validate"] == StepStatus.SKIPPED


def test_two_files_without_change_question_ask_to_rephrase(make_raster, settings):
    # M5.2: two images are supported for change questions; "Describe" alone is unclear.
    registry, fake = make_registry()
    response = run([make_raster("a.tif"), make_raster("b.tif")], "Describe", registry, settings)
    assert response.status == AnalyzeStatus.NEEDS_CLARIFICATION and fake.requests == []


def test_unclear_request_needs_clarification(make_raster, settings):
    registry, fake = make_registry()
    response = run([make_raster("rgb.tif")], "roads", registry, settings)
    assert response.status == AnalyzeStatus.NEEDS_CLARIFICATION
    assert response.answer is None and fake.requests == []


def test_invalid_image(make_file, settings):
    registry, fake = make_registry()
    response = run(
        [make_file("broken.tif", b"not an image")], "Is there water?", registry, settings
    )
    assert response.status == AnalyzeStatus.INVALID_INPUT
    assert "could not be read" in response.message
    assert response.validation is not None and response.validation.valid is False
    assert fake.requests == []


def test_sar_image_unsupported_without_calling_the_model(make_raster, settings):
    registry, fake = make_registry()
    sar = make_raster("s1.tif", count=2, dtype="float32", descriptions=["VV", "VH"])
    response = run([sar], "Is there water?", registry, settings)
    assert response.status == AnalyzeStatus.UNSUPPORTED_TASK
    assert "together with an optical image" in response.message  # M7.2 wording
    assert fake.requests == []
    assert response.trace.routing.selected is None


def test_unknown_modality_asks_for_override(make_raster, settings):
    registry, _ = make_registry()
    response = run([make_raster("pan.tif", count=1)], "Is there water?", registry, settings)
    assert response.status == AnalyzeStatus.UNSUPPORTED_TASK and "modality" in response.message


def test_model_unavailable(make_raster, settings):
    registry, _ = make_registry(error=ModelUnavailableError("Start the Ollama app"))
    response = run([make_raster("rgb.tif")], "Is there water?", registry, settings)
    assert response.status == AnalyzeStatus.MODEL_UNAVAILABLE
    assert response.answer is None and "Ollama" in response.message
    assert response.task_type == TaskType.VQA_SINGLE  # interpretation still reported


def test_inference_failure_gives_no_answer(make_raster, settings):
    registry, _ = make_registry(error=ModelOutputError("The model returned no answer."))
    response = run([make_raster("rgb.tif")], "Is there water?", registry, settings)
    assert response.status == AnalyzeStatus.INFERENCE_FAILED
    assert response.answer is None and response.model is None and response.caveats == []
    assert step_status(response)["integrate"] == StepStatus.SKIPPED


def test_model_busy(make_raster, settings):
    registry, _ = make_registry()
    gate = InferenceGate()
    gate._lock.acquire()  # simulate another request using the model
    try:
        response = analyze(
            files_for(make_raster("rgb.tif")),
            "Is there water?",
            registry,
            settings=replace(settings, max_waiting=0),
            gate=gate,
        )
    finally:
        gate._lock.release()
    assert response.status == AnalyzeStatus.MODEL_BUSY and response.answer is None


# --- Mocks and preview ----------------------------------------------------------------


def test_mock_used_only_when_allowed_and_flagged(make_raster, settings):
    registry, _ = make_registry(allow_mocks=True, include_real=False)
    response = run([make_raster("rgb.tif")], "Is there water?", registry, settings)
    assert response.status == AnalyzeStatus.OK
    assert response.model.is_mock and response.answer.startswith("[MOCK]")
    assert response.caveats[0].startswith("MOCK")

    registry, _ = make_registry(allow_mocks=False, include_real=False)
    response = run([make_raster("rgb.tif")], "Is there water?", registry, settings)
    assert response.status == AnalyzeStatus.UNSUPPORTED_TASK  # no silent mock


def test_preview_included_on_request(make_raster, settings):
    registry, _ = make_registry()
    response = run(
        [make_raster("rgb.tif")], "Describe it", registry, settings, include_preview=True
    )
    assert response.preview_png_base64 and step_status(response)["preview"] == StepStatus.OK


def test_preview_failure_is_only_a_caveat(make_raster, settings, monkeypatch):
    registry, _ = make_registry()

    def broken(*args, **kwargs):
        raise RuntimeError("renderer exploded")

    monkeypatch.setattr(orchestrator, "render_preview", broken)
    response = run(
        [make_raster("rgb.tif")], "Describe it", registry, settings, include_preview=True
    )
    assert response.status == AnalyzeStatus.OK and response.preview_png_base64 is None
    assert step_status(response)["preview"] == StepStatus.FAILED
    assert any("Optional step 'preview' failed" in c for c in response.caveats)


# --- Trace saving -----------------------------------------------------------------------


def test_traces_not_saved_by_default(make_raster, settings):
    registry, _ = make_registry()
    run([make_raster("rgb.tif")], "Is there water?", registry, settings)
    assert not settings.trace_dir.exists()


def test_trace_saved_when_enabled(make_raster, settings):
    registry, _ = make_registry()
    enabled = replace(settings, save_traces=True)
    response = run([make_raster("rgb.tif")], "Is there water?", registry, enabled)
    saved = json.loads((settings.trace_dir / f"{response.request_id}.json").read_text())
    assert saved["request_id"] == response.request_id
    assert saved["routing"]["selected"] == "fake-real-vlm"
