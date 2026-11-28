"""Real model test: Qwen3-VL-2B through Ollama on a real Sentinel-2 image.

Skipped by default (marker "vlm"). Run with:  uv run pytest -m vlm
Needs the Ollama app running, `qwen3-vl:2b` pulled, and the M0 sample image
(scripts/m0_fetch_sentinel2_sample.py).
"""

import pytest

from satquery.core.config import REPO_ROOT
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ModelUnavailableError, VLMRequest, VLMTask

pytestmark = pytest.mark.vlm

LAKE_PNG = REPO_ROOT / "data" / "samples" / "m0" / "hyderabad_city_lake.png"


@pytest.fixture(scope="module")
def vlm():
    adapter = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml").get(
        "qwen3-vl-2b-ollama"
    )
    try:
        adapter.load()
    except ModelUnavailableError as exc:
        pytest.skip(str(exc))
    if not LAKE_PNG.exists():
        pytest.skip(f"Sample image missing: {LAKE_PNG}")
    return adapter


def test_caption_real_image(vlm):
    response = vlm.predict(
        VLMRequest(
            task=VLMTask.CAPTION,
            images=[{"data": LAKE_PNG.read_bytes(), "modality": "optical_rgb"}],
        )
    )
    assert response.is_mock is False
    assert len(response.text.split()) >= 15  # a real description, not a one-word reply
    assert response.timings.prompt_tokens > 500  # the image really was sent
    assert response.model_version
    assert response.reasoning_chars > 0  # the model reasoned, but only the size is kept


def test_vqa_obvious_lake(vlm):
    # The image has a ~4 km² lake in the centre; any working VLM should say yes.
    response = vlm.predict(
        VLMRequest(
            task=VLMTask.VQA,
            images=[{"data": LAKE_PNG.read_bytes(), "modality": "optical_rgb"}],
            question="Is there a large water body in this image? Answer yes or no.",
        )
    )
    assert response.text.lower().startswith("yes")
