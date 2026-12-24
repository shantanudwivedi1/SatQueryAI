"""POST /api/validate: check uploaded images before any analysis.

Example (from the repository root, logged in with `curl -c "$HOME/.satquery-cookies"`):
    curl -b "$HOME/.satquery-cookies" -F mode=bitemporal \
         -F files=@data/samples/m1/s2_periurban_2019-03-30.tif \
         -F files=@data/samples/m1/s2_periurban_2025-12-28.tif \
         http://127.0.0.1:8000/api/validate
"""

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from satquery.api.uploads import saved_uploads
from satquery.core.schemas import Modality, PairMode, ValidationResponse
from satquery.validation import validate_inputs

router = APIRouter(prefix="/api")


@router.post("/validate", response_model=ValidationResponse)
def validate(
    files: Annotated[list[UploadFile], File(description="1 file (single) or 2 files (pairs)")],
    mode: Annotated[PairMode, Form()] = PairMode.SINGLE,
    benchmark_mode: Annotated[bool, Form()] = False,
    modality_1: Annotated[Modality | None, Form()] = None,
    modality_2: Annotated[Modality | None, Form()] = None,
) -> ValidationResponse:
    """Validate 1-2 images and return a report with previews.

    Files are written to a temporary folder and deleted when the request finishes;
    uploads are never stored (ADR-018).
    """
    if len(files) > 2:
        raise HTTPException(status_code=422, detail="At most 2 files per request.")

    with saved_uploads(files) as saved:
        overrides = [modality_1, modality_2][: len(saved)]
        return validate_inputs(mode, saved, benchmark_mode, overrides)
