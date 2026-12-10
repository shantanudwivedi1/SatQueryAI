"""Run benchmark items through SatQuery and record every answer (M6).

- Results are appended to a JSONL file, one line per item, flushed immediately, so a
  crash or a sleeping Mac loses at most one item. A re-run skips items already recorded.
- Every item is recorded, including failures (status not "ok"), which are scored wrong.
  Exception: if the model is unavailable or busy, the run STOPS without recording that
  item, so it can be resumed later instead of filling the file with outage failures.
- Mocks are refused: the registry is loaded without mocks, and any reply that claims a
  mock model aborts the run.
- A run record (git commit, model version, file hashes) is kept next to the results.

Modes:
  pipeline  the full system (interpret -> validate -> route -> tools/model -> integrate)
  vlm_only  ablation: the images and the question go straight to the VLM (no detector,
            no rules), using the standard VQA prompt (tools/prompts.py)
"""

import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import rasterio

from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeStatus
from satquery.core.config import REPO_ROOT
from satquery.core.schemas import Modality
from satquery.evaluation import normalise
from satquery.evaluation.datasets import Item
from satquery.geo.render import render_preview
from satquery.registry.registry import ModelRegistry
from satquery.tools.base import ImageInput, ModelUnavailableError, VLMRequest, VLMTask

VLM_ID = "qwen3-vl-2b-ollama"
STOP_STATUSES = {AnalyzeStatus.MODEL_UNAVAILABLE, AnalyzeStatus.MODEL_BUSY}


class RunAborted(RuntimeError):
    """The run cannot continue (model down, or a mock answered)."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], check=False, cwd=REPO_ROOT, capture_output=True, text=True, timeout=30
        ).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def run_record(registry: ModelRegistry, subsets_path: Path, mode: str) -> dict:
    code = REPO_ROOT / "backend" / "satquery"
    return {
        "started_at": datetime.now(UTC).isoformat(),
        "mode": mode,
        "git": _git(),
        "subsets_sha256": _sha256(subsets_path),
        "models": [c.id for c in registry.cards()],
        "prompts_sha256": _sha256(code / "tools" / "prompts.py"),
        "normalise_sha256": _sha256(code / "evaluation" / "normalise.py"),
        "metrics_sha256": _sha256(code / "evaluation" / "metrics.py"),
        "python": platform.python_version(),
    }


def done_ids(results: Path) -> set[str]:
    if not results.exists():
        return set()
    return {
        json.loads(line)["item_id"] for line in results.read_text().splitlines() if line.strip()
    }


def _score(item: Item, answer: str | None) -> tuple[str | None, bool | None]:
    if item.kind is None:  # captions: scored later with caption metrics
        return None, None
    extracted = normalise.extract(item.kind, answer) if answer else None
    refs = {normalise.reference(item.kind, r) for r in item.references}
    return extracted, extracted is not None and extracted in refs


def _pipeline(item: Item, registry: ModelRegistry) -> dict:
    reply = analyze(item.files, item.query, registry, benchmark_mode=item.benchmark_mode)
    if reply.status in STOP_STATUSES:
        raise RunAborted(f"{reply.status}: {reply.message}")
    if reply.model and reply.model.is_mock:
        raise RunAborted(f"Mock model answered ({reply.model.id}); mocks cannot be evaluated.")
    inference = reply.trace.inference
    return {
        "status": reply.status.value,
        "task_type": reply.task_type.value if reply.task_type else None,
        "answer": reply.answer,
        "message": reply.message,
        "model": reply.model.model_dump() if reply.model else None,
        # Two-image requests list every choice in `routes`; single-image ones use `routing`.
        "routes": [r.selected for r in reply.trace.routes]
        or ([reply.trace.routing.selected] if reply.trace.routing else []),
        "steps": [s.name for s in reply.trace.steps],
        "changed_fraction": reply.evidence.changed_fraction if reply.evidence else None,
        "total_ms": reply.trace.total_ms,
        "vlm_finish_reason": inference.finish_reason if inference else None,
        "vlm_output_tokens": inference.timings.output_tokens if inference else None,
    }


def _vlm_only(item: Item, registry: ModelRegistry, vlm_id: str = VLM_ID) -> dict:
    card = registry.card(vlm_id)
    if card.is_mock:
        raise RunAborted("Mock model selected; mocks cannot be evaluated.")
    adapter = registry.get(vlm_id)
    images = []
    for path, name in item.files:
        with rasterio.open(path) as src:
            data = render_preview(
                src, Modality.OPTICAL_RGB, max_side=card.input_max_side_px or 1024
            )
        images.append(ImageInput(data=data, modality=Modality.OPTICAL_RGB, label=name))
    started = time.perf_counter()
    try:
        response = adapter.predict(VLMRequest(task=VLMTask.VQA, images=images, question=item.query))
    except ModelUnavailableError as exc:
        raise RunAborted(f"Model unavailable: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - every other failure is recorded and scored wrong
        name = type(exc).__name__
        return {"status": "inference_failed", "answer": None, "message": f"{name}: {exc}",
                "total_ms": round(1000 * (time.perf_counter() - started), 1)}  # fmt: skip
    if response.is_mock:
        raise RunAborted("Mock model answered; mocks cannot be evaluated.")
    return {
        "status": "ok",
        "task_type": "vlm_only",
        "answer": response.text,
        "message": None,
        "model": {
            "id": response.model_id,
            "version": response.model_version,
            "adapted": response.adapted,
            "is_mock": response.is_mock,
        },
        "total_ms": round(1000 * (time.perf_counter() - started), 1),
        "vlm_finish_reason": response.finish_reason,
        "vlm_output_tokens": response.timings.output_tokens,
    }


def run(
    items: list[Item],
    registry: ModelRegistry,
    results: Path,
    mode: str = "pipeline",
    subsets_path: Path | None = None,
    limit: int | None = None,
    log=print,
    vlm_id: str = VLM_ID,
) -> int:
    """Run items not yet in `results`. Returns how many were recorded in this call."""
    if any(c.is_mock for c in registry.cards() if c.id == vlm_id):
        raise RunAborted("The registry's VLM is a mock; mocks cannot be evaluated.")
    results.parent.mkdir(parents=True, exist_ok=True)
    meta = results.with_suffix(".runs.jsonl")
    with meta.open("a") as f:
        f.write(
            json.dumps(
                run_record(
                    registry,
                    subsets_path or REPO_ROOT / "eval" / "subsets" / "m6_subsets.json",
                    mode,
                )
            )
            + "\n"
        )

    done = done_ids(results)
    todo = [i for i in items if i.item_id not in done][: limit if limit is not None else None]
    log(f"{len(done)} already recorded, {len(todo)} to run ({mode})")
    recorded = 0
    for n, item in enumerate(todo, 1):
        outcome = (
            _pipeline(item, registry) if mode == "pipeline" else _vlm_only(item, registry, vlm_id)
        )
        extracted, correct = _score(item, outcome.get("answer"))
        record = {
            "item_id": item.item_id, "benchmark": item.benchmark, "qtype": item.qtype,
            "mode": mode, "query": item.query, "references": item.references,
            "kind": item.kind.value if item.kind else None, "extracted": extracted,
            "correct": correct, **outcome, "recorded_at": datetime.now(UTC).isoformat(),
        }  # fmt: skip
        with results.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        recorded += 1
        mark = {True: "✓", False: "✗", None: "·"}[correct]
        log(
            f"[{n}/{len(todo)}] {mark} {item.qtype} {outcome['status']} {outcome.get('total_ms')} ms"
        )
    return recorded
