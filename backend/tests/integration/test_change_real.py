"""Real model + real data, two-image path (marker "vlm"; run with: uv run pytest -m vlm).

Uses the Sentinel-2 peri-urban pair from scripts/m1_fetch_real_samples.py.
"""

import pytest

from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeStatus, TaskType
from satquery.core.config import REPO_ROOT
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ModelUnavailableError

pytestmark = pytest.mark.vlm

S = REPO_ROOT / "data" / "samples" / "m1"
PAIR = [S / "s2_periurban_2019-03-30.tif", S / "s2_periurban_2025-12-28.tif"]


@pytest.fixture(scope="module")
def registry():
    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    try:
        registry.get("qwen3-vl-2b-ollama").load()
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    if not all(p.exists() for p in PAIR):
        pytest.skip("Sentinel-2 pair missing")
    return registry


def run(query, registry):
    return analyze([(str(p), p.name) for p in PAIR], query, registry, gate=InferenceGate())


def test_real_pair_change_detect(registry):
    response = run("How much has changed?", registry)
    assert response.status == AnalyzeStatus.OK, response.message
    assert response.task_type == TaskType.CHANGE_DETECT
    assert response.trace.inference is None  # numbers only, no model
    assert response.evidence.changed_fraction == pytest.approx(0.2027, abs=0.005)  # M5.1 result
    assert any("different times of year" in c for c in response.caveats)


def test_real_pair_change_describe(registry):
    response = run("What changed between these images?", registry)
    assert response.status == AnalyzeStatus.OK, response.message
    assert response.task_type == TaskType.CHANGE_DESCRIBE
    assert "Measured by the change map: about 20.3%" in response.answer
    assert response.trace.inference.timings.prompt_tokens > 1500  # two images were sent
