"""Adapter: Qwen3-VL (or any Ollama vision model) behind Ollama's local HTTP API.

Ollama runs as a separate program on http://127.0.0.1:11434. We send it
the prompt and base64-encoded images, and it returns the answer plus timing
numbers. API reference: POST /api/chat, GET /api/tags.

Private reasoning (ADR-013): the Thinking variant always reasons before
answering. Ollama returns that reasoning in `message.thinking`, separate from the
answer in `message.content`. We discard the reasoning text and keep only its
length (it explains latency). If reasoning ever appears inside the answer text
(between <think> tags), it is stripped out.

Model lifecycle: one adapter (and one HTTP client) per model, created once by the
registry. `load()` only checks availability; Ollama keeps the weights in memory
between calls and frees them after 5 idle minutes (its default keep_alive).
"""

import base64
import re
import time

import httpx

from satquery.registry.card import ModelCard
from satquery.tools.base import (
    ModelOutputError,
    ModelUnavailableError,
    Timings,
    UnsupportedInputError,
    VLMRequest,
    VLMResponse,
)
from satquery.tools.prompts import build_prompt

_NS = 1e9  # Ollama reports durations in nanoseconds
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_reasoning(content: str) -> str:
    """Remove any <think>...</think> reasoning that leaked into the answer text.

    An opening <think> without a closing tag means the answer never came: return "".
    """
    text = _THINK_BLOCK.sub("", content)
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.replace("</think>", "").strip()


class OllamaVLMAdapter:
    def __init__(self, card: ModelCard, client: httpx.Client | None = None) -> None:
        self.card = card
        self.tag = card.backend.tag
        # The client can be injected so tests can replace the network with a fake.
        self._client = client or httpx.Client(
            base_url=card.backend.url, timeout=card.backend.timeout_s
        )
        self.version: str | None = None  # model digest, filled by load()

    def load(self) -> None:
        """Check that Ollama is running and the model is downloaded (no weights are loaded here)."""
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])
        except (httpx.HTTPError, ValueError) as exc:  # ValueError: reply was not JSON
            raise ModelUnavailableError(
                f"Ollama is not reachable at {self.card.backend.url}. "
                "Start the Ollama app and try again."
            ) from exc
        for model in models:
            if model.get("name") == self.tag or model.get("model") == self.tag:
                self.version = model.get("digest", "")[:12] or None
                return
        raise ModelUnavailableError(
            f"Model '{self.tag}' is not downloaded. Run: ollama pull {self.tag}"
        )

    def unload(self) -> None:
        """Ask Ollama to free the model's memory now instead of after 5 minutes."""
        try:
            self._client.post("/api/generate", json={"model": self.tag, "keep_alive": 0})
        except httpx.HTTPError:
            pass  # nothing to free if Ollama is not running

    def _check_inputs(self, request: VLMRequest) -> None:
        if len(request.images) > self.card.max_images:
            raise UnsupportedInputError(
                f"{self.card.id} accepts at most {self.card.max_images} image(s)."
            )
        for image in request.images:
            if image.modality not in self.card.modalities:
                raise UnsupportedInputError(
                    f"{self.card.id} does not support {image.modality} images "
                    f"(supported: {', '.join(self.card.modalities)})."
                )

    def predict(self, request: VLMRequest) -> VLMResponse:
        self._check_inputs(request)
        if self.version is None:
            self.load()  # first call only; later calls reuse self.version

        prompt = build_prompt(request.task.value, request.question, request.context)
        body = {
            "model": self.tag,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [base64.b64encode(img.data).decode() for img in request.images],
                }
            ],
            "stream": False,
            "think": self.card.produces_thinking,
            "options": self.card.backend.options,
        }

        started = time.perf_counter()
        try:
            response = self._client.post("/api/chat", json=body)
        except httpx.TimeoutException as exc:
            raise ModelOutputError(
                f"The model did not answer within {self.card.backend.timeout_s:.0f} s."
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelUnavailableError(
                f"Lost connection to Ollama at {self.card.backend.url}: {exc}"
            ) from exc
        wall = time.perf_counter() - started

        if response.status_code != 200:
            raise ModelOutputError(
                f"Ollama returned HTTP {response.status_code}: {response.text[:300]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ModelOutputError("Ollama returned a reply that is not valid JSON.") from exc

        message = data.get("message") or {}
        answer = strip_reasoning(message.get("content") or "")
        reasoning_chars = len(message.get("thinking") or "")
        finish = data.get("done_reason")

        # Never return a missing or cut-off answer as if it were complete.
        if finish == "length":
            raise ModelOutputError(
                "The model hit its output limit before finishing"
                + (" (it was still reasoning)." if not answer else "; the answer was cut off.")
            )
        if not answer:
            raise ModelOutputError("The model returned no answer.")

        return VLMResponse(
            text=answer,
            reasoning_chars=reasoning_chars,
            prompt=prompt,
            finish_reason=finish,
            model_id=self.card.id,
            model_version=self.version,
            adapted=self.card.adapted,
            is_mock=False,
            timings=Timings(
                wall_s=round(wall, 3),
                load_s=round(data.get("load_duration", 0) / _NS, 3),
                prompt_eval_s=round(data.get("prompt_eval_duration", 0) / _NS, 3),
                generation_s=round(data.get("eval_duration", 0) / _NS, 3),
                prompt_tokens=data.get("prompt_eval_count", 0),
                output_tokens=data.get("eval_count", 0),
            ),
        )
