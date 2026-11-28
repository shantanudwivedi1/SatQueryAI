"""Trace privacy: no image data, no server paths, no private reasoning, in replies or saved files."""

import base64
import json
from dataclasses import replace

import httpx

from satquery.agent.gate import InferenceGate
from satquery.agent.orchestrator import analyze
from satquery.core.config import get_settings
from satquery.registry.card import ModelCard
from satquery.registry.registry import ModelRegistry
from satquery.tools.vlm_ollama import OllamaVLMAdapter

from ..agent_fakes import REAL_CARD

PRIVATE = "PRIVATE-REASONING-MARKER the model's hidden chain of thought"


def registry_with_fake_ollama() -> ModelRegistry:
    """The REAL Ollama adapter, talking to a fake Ollama server that returns private reasoning."""

    def server(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "fake:1", "digest": "abc123"}]})
        return httpx.Response(
            200,
            json={
                "message": {"content": f"<think>{PRIVATE}</think>Yes", "thinking": PRIVATE},
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    card = ModelCard.model_validate(REAL_CARD)
    client = httpx.Client(base_url="http://fake.invalid", transport=httpx.MockTransport(server))
    adapter = OllamaVLMAdapter(card, client=client)
    return ModelRegistry([card], factories={"ollama": lambda c: adapter})


def test_reply_and_saved_trace_contain_no_private_data(make_raster, tmp_path):
    image = make_raster("rgb.tif", width=128, height=128)
    settings = replace(get_settings(), save_traces=True, trace_dir=tmp_path / "traces")
    response = analyze(
        [(str(image), "rgb.tif")],
        "Is there water?",
        registry_with_fake_ollama(),
        settings=settings,
        gate=InferenceGate(),
        include_preview=True,
    )
    assert response.status == "ok" and response.answer == "Yes"

    reply_json = response.model_dump_json()
    trace_json = response.trace.model_dump_json()
    saved_json = (settings.trace_dir / f"{response.request_id}.json").read_text()

    for text in (reply_json, trace_json, saved_json):
        assert "PRIVATE-REASONING-MARKER" not in text  # reasoning text never kept
        assert str(tmp_path) not in text  # no server paths (temp folders, trace folder)
        assert '"thinking"' not in text
    # The trace carries the reasoning SIZE only.
    assert json.loads(saved_json)["inference"]["reasoning_chars"] == len(PRIVATE)

    # No image data in the trace: neither the raw file nor the preview appears in it.
    raw_b64 = base64.b64encode(image.read_bytes()).decode()[:200]
    assert raw_b64 not in trace_json and raw_b64 not in saved_json
    assert response.preview_png_base64 and response.preview_png_base64[:200] not in saved_json
    assert len(saved_json) < 20_000  # small: decisions and timings only
