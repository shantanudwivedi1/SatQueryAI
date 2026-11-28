"""OllamaVLMAdapter request building, response parsing and failure handling.

These tests replace the network with httpx.MockTransport: a FAKE Ollama server
that returns canned JSON. They check OUR code (what we send, how we read the
reply, how we report failures), not the model. The real model is exercised in
tests/integration/test_vlm_real.py.
"""

import base64
import json

import httpx
import pytest

from satquery.registry.card import ModelCard
from satquery.tools.base import (
    ModelOutputError,
    ModelUnavailableError,
    UnsupportedInputError,
    VLMRequest,
    VLMTask,
)
from satquery.tools.vlm_ollama import OllamaVLMAdapter, strip_reasoning

URL = "http://ollama.test"
CARD = ModelCard.model_validate(
    {
        "id": "qwen-test",
        "family": "vlm",
        "description": "d",
        "capabilities": ["caption", "vqa_single"],
        "modalities": ["optical_rgb", "multispectral"],
        "max_images": 2,
        "license": "apache-2.0",
        "license_verified": True,
        "adapted": False,
        "produces_thinking": True,
        "backend": {"kind": "ollama", "url": URL, "tag": "qwen3-vl:2b", "options": {"seed": 0}},
    }
)
TAGS = {"models": [{"name": "qwen3-vl:2b", "digest": "0635d9d857d4abcdef"}]}
IMG = {"data": b"\x89PNG not a real image", "modality": "optical_rgb"}
PRIVATE_REASONING = "private reasoning text that must never be returned"


def chat_reply(content="yes", thinking=PRIVATE_REASONING, done_reason="stop"):
    return {
        "message": {"role": "assistant", "content": content, "thinking": thinking},
        "done_reason": done_reason,
        "load_duration": 5_000_000_000,
        "prompt_eval_count": 1058,
        "prompt_eval_duration": 6_000_000_000,
        "eval_count": 42,
        "eval_duration": 1_000_000_000,
    }


def adapter_with(handler) -> OllamaVLMAdapter:
    client = httpx.Client(base_url=URL, transport=httpx.MockTransport(handler))
    return OllamaVLMAdapter(CARD, client=client)


def chat_handler(reply=None, status=200, raw=None):
    """Fake server: /api/tags lists the model; /api/chat returns `reply` (or raw text)."""

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        if raw is not None:
            return httpx.Response(status, text=raw)
        return httpx.Response(status, json=reply)

    return handler


def caption():
    return VLMRequest(task=VLMTask.CAPTION, images=[IMG])


# --- Availability -------------------------------------------------------------


def test_load_reads_model_digest():
    adapter = adapter_with(lambda req: httpx.Response(200, json=TAGS))
    adapter.load()
    assert adapter.version == "0635d9d857d4"


def test_load_model_not_downloaded():
    adapter = adapter_with(lambda req: httpx.Response(200, json={"models": []}))
    with pytest.raises(ModelUnavailableError, match="ollama pull qwen3-vl:2b"):
        adapter.load()


def test_load_ollama_not_running():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ModelUnavailableError, match="Start the Ollama app"):
        adapter_with(refuse).load()


def test_load_non_json_reply():
    adapter = adapter_with(lambda req: httpx.Response(200, text="<html>proxy page</html>"))
    with pytest.raises(ModelUnavailableError):
        adapter.load()


def test_availability_checked_once_then_reused():
    calls = {"tags": 0, "chat": 0}

    def handler(request):
        key = "tags" if request.url.path == "/api/tags" else "chat"
        calls[key] += 1
        return httpx.Response(200, json=TAGS if key == "tags" else chat_reply())

    adapter = adapter_with(handler)
    for _ in range(3):
        adapter.predict(caption())
    assert calls == {"tags": 1, "chat": 3}


# --- Request and response ------------------------------------------------------


def test_predict_builds_request_and_parses_reply():
    sent = {}

    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        sent.update(json.loads(request.content))
        return httpx.Response(200, json=chat_reply())

    response = adapter_with(handler).predict(
        VLMRequest(task=VLMTask.VQA, images=[IMG], question="Is there water?")
    )

    message = sent["messages"][0]
    assert sent["model"] == "qwen3-vl:2b" and sent["stream"] is False
    assert sent["think"] is True and sent["options"] == {"seed": 0}
    assert message["images"] == [base64.b64encode(IMG["data"]).decode()]
    assert "Question: Is there water?" in message["content"]

    assert response.text == "yes"
    assert response.model_version == "0635d9d857d4"
    assert response.is_mock is False and response.adapted is False
    t = response.timings
    assert (t.load_s, t.prompt_eval_s, t.generation_s) == (5.0, 6.0, 1.0)
    assert (t.prompt_tokens, t.output_tokens) == (1058, 42)


def test_private_reasoning_is_never_returned():
    response = adapter_with(chat_handler(chat_reply())).predict(caption())
    assert response.reasoning_chars == len(PRIVATE_REASONING)
    assert PRIVATE_REASONING not in response.model_dump_json()
    assert not hasattr(response, "thinking")


def test_reasoning_leaked_into_content_is_stripped():
    reply = chat_reply(content=f"<think>{PRIVATE_REASONING}</think>\nYes")
    response = adapter_with(chat_handler(reply)).predict(caption())
    assert response.text == "Yes"


@pytest.mark.parametrize(
    "content, expected",
    [
        ("Yes", "Yes"),
        ("<think>a</think>No", "No"),
        ("<think>a</think> <think>b</think> Lake", "Lake"),
        ("<think>never closed", ""),
        ("Answer: yes</think>", "Answer: yes"),
    ],
)
def test_strip_reasoning(content, expected):
    assert strip_reasoning(content) == expected


# --- Failures never produce an answer ---------------------------------------


def test_reasoning_only_reply_is_an_error():
    reply = chat_reply(content=f"<think>{PRIVATE_REASONING}")
    with pytest.raises(ModelOutputError, match="no answer"):
        adapter_with(chat_handler(reply)).predict(caption())


def test_ran_out_of_tokens_while_reasoning():
    reply = chat_reply(content="", done_reason="length")
    with pytest.raises(ModelOutputError, match="still reasoning"):
        adapter_with(chat_handler(reply)).predict(caption())


def test_cut_off_answer_is_not_returned_as_complete():
    reply = chat_reply(content="This satellite image shows a large", done_reason="length")
    with pytest.raises(ModelOutputError, match="cut off"):
        adapter_with(chat_handler(reply)).predict(caption())


def test_ollama_http_error_is_reported():
    with pytest.raises(ModelOutputError, match="HTTP 500: out of memory"):
        adapter_with(chat_handler(status=500, raw="out of memory")).predict(caption())


def test_non_json_chat_reply_is_reported():
    with pytest.raises(ModelOutputError, match="not valid JSON"):
        adapter_with(chat_handler(raw="garbage")).predict(caption())


def test_timeout_is_reported():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ModelOutputError, match="did not answer within"):
        adapter_with(handler).predict(caption())


# --- Input rules (checked before calling the model) ----------------------------


def _never_called(request):
    pytest.fail("should not call Ollama")


def test_too_many_images_rejected_before_calling_the_model():
    with pytest.raises(UnsupportedInputError, match="at most 2"):
        adapter_with(_never_called).predict(VLMRequest(task=VLMTask.CAPTION, images=[IMG] * 3))


def test_sar_image_rejected_before_calling_the_model():
    sar = {**IMG, "modality": "sar"}
    with pytest.raises(UnsupportedInputError, match="does not support sar"):
        adapter_with(_never_called).predict(VLMRequest(task=VLMTask.CAPTION, images=[sar]))


def test_image_without_modality_is_invalid():
    with pytest.raises(ValueError):
        VLMRequest(task=VLMTask.CAPTION, images=[{"data": b"x"}])
