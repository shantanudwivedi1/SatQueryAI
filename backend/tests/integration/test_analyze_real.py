"""Real model through the orchestrator (marker "vlm"; run with: uv run pytest -m vlm).

Needs Ollama running with qwen3-vl:2b and the sample files from
scripts/m0_fetch_sentinel2_sample.py and scripts/m1_fetch_real_samples.py.
"""

import pytest

from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeStatus, StepStatus
from satquery.core.config import REPO_ROOT
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ModelUnavailableError

pytestmark = pytest.mark.vlm

SAMPLES = REPO_ROOT / "data" / "samples"
LAKE_PNG = SAMPLES / "m0" / "hyderabad_city_lake.png"
S2_TIF = SAMPLES / "m1" / "s2_hyd_lake_2025-12-13.tif"
S1_TIF = SAMPLES / "m1" / "s1_hyd_lake_2026-01-11.tif"


@pytest.fixture(scope="module")
def registry():
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    try:
        registry.get("qwen3-vl-2b-ollama").load()
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    for path in (LAKE_PNG, S2_TIF, S1_TIF):
        if not path.exists():
            pytest.skip(f"Sample missing: {path}")
    return registry


def run(path, query, registry, **kwargs):
    return analyze([(str(path), path.name)], query, registry, gate=InferenceGate(), **kwargs)


def test_caption_real_geotiff(registry):
    response = run(S2_TIF, "Describe this image", registry)
    assert response.status == AnalyzeStatus.OK, response.message
    assert response.model.id == "qwen3-vl-2b-ollama" and not response.model.is_mock
    assert len(response.answer.split()) >= 15
    assert response.trace.inference.reasoning_chars > 0


def test_vqa_real_png_lake(registry):
    response = run(
        LAKE_PNG, "Is there a large water body in this image?", registry, benchmark_mode=True
    )
    assert response.status == AnalyzeStatus.OK, response.message
    assert response.answer.lower().startswith("yes")


def test_real_sar_is_refused_before_the_model(registry):
    response = run(S1_TIF, "Is there water?", registry)
    assert response.status == AnalyzeStatus.UNSUPPORTED_TASK
    steps = {s.name: s.status for s in response.trace.steps}
    assert steps["infer"] == StepStatus.SKIPPED and response.trace.inference is None
