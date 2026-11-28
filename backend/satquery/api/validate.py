"""POST /api/validate: check uploaded images before any analysis.

Example (from the repository root):
    curl -F mode=bitemporal \
         -F files=@data/samples/m1/s2_2019.tif -F files=@data/samples/m1/s2_2025.tif \
         http://127.0.0.1:8000/api/validate
"""

import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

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

    Files are written to a temporary folder (rasterio reads from disk) and
    deleted when the request finishes. Nothing is stored yet; that comes in M3.
    """
    if len(files) > 2:
        raise HTTPException(status_code=422, detail="At most 2 files per request.")

    with tempfile.TemporaryDirectory(prefix="satquery_") as tmp:
        saved: list[tuple[str, str]] = []
        for i, upload in enumerate(files):
            # Keep only the base name: never trust a client-supplied path.
            original = Path(upload.filename or f"upload_{i}").name
            target = Path(tmp) / f"{i}_{original}"
            with target.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            saved.append((str(target), original))

        overrides = [modality_1, modality_2][: len(saved)]
        return validate_inputs(mode, saved, benchmark_mode, overrides)
