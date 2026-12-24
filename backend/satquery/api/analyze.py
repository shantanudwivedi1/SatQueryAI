"""POST /api/analyze: ask a question about an image, or ask for a description.

Example (repository root, backend running):
    curl -F files=@data/samples/m1/s2_hyd_lake_2025-12-13.tif \
         -F "query=Is there a large water body?" http://127.0.0.1:8000/api/analyze

Concurrency: this route is `async`, but all blocking work (saving the upload,
validation, rendering, the model call) runs in a worker thread through
run_in_threadpool. The event loop stays free, so other requests are served
while a request waits for, or uses, the model. The one-at-a-time rule for model
calls is enforced by agent.gate inside that worker thread.
"""

import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from satquery.agent.orchestrator import analyze
from satquery.agent.schemas import AnalyzeResponse, RequestedTask
from satquery.core.schemas import Modality
from satquery.registry import get_registry
from satquery.registry.registry import ModelRegistry

router = APIRouter(prefix="/api")

MAX_QUERY_CHARS = 2000


def _run(
    uploads: list[UploadFile],
    query: str,
    task: RequestedTask,
    benchmark_mode: bool,
    modality_1: Modality | None,
    modality_2: Modality | None,
    include_preview: bool,
    registry: ModelRegistry,
) -> AnalyzeResponse:
    """Blocking part, executed in a worker thread."""
    with tempfile.TemporaryDirectory(prefix="satquery_") as tmp:
        saved: list[tuple[str, str]] = []
        for i, upload in enumerate(uploads):
            original = Path(upload.filename or f"upload_{i}").name  # never trust client paths
            target = Path(tmp) / f"{i}_{original}"
            with target.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            saved.append((str(target), original))
        return analyze(
            saved,
            query,
            registry,
            requested=task,
            benchmark_mode=benchmark_mode,
            modality_override=modality_1,
            modality_override_2=modality_2,
            include_preview=include_preview,
        )


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_endpoint(
    files: Annotated[
        list[UploadFile], File(description="One image, two dates, or optical + radar")
    ],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    query: Annotated[str, Form(max_length=MAX_QUERY_CHARS)] = "",
    task: Annotated[RequestedTask, Form()] = RequestedTask.AUTO,
    benchmark_mode: Annotated[bool, Form()] = False,
    modality_1: Annotated[Modality | None, Form()] = None,
    modality_2: Annotated[Modality | None, Form()] = None,
    include_preview: Annotated[bool, Form()] = False,
) -> AnalyzeResponse:
    """Interpret the request, validate the image, choose a model, run it, return a traced answer.

    Every understood outcome returns HTTP 200 with a `status` field (ADR-017);
    only malformed requests (e.g. no file, 3 files, bad field values) return 422.
    """
    if len(files) > 2:
        raise HTTPException(status_code=422, detail="At most 2 files per request.")
    return await run_in_threadpool(
        _run,
        files,
        query,
        task,
        benchmark_mode,
        modality_1,
        modality_2,
        include_preview,
        registry,
    )
