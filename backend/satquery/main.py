"""FastAPI application entry point.

Run locally (from the backend/ folder):
    uv run uvicorn satquery.main:app --reload --port 8000

Routes: GET /api/health (here), POST /api/validate (api/validate.py),
GET /api/models (api/models.py), POST /api/analyze (api/analyze.py).
"""

from datetime import UTC, datetime

from fastapi import FastAPI
from pydantic import BaseModel

from satquery import __version__
from satquery.api.analyze import router as analyze_router
from satquery.api.models import router as models_router
from satquery.api.validate import router as validate_router

app = FastAPI(title="SatQuery AI", version=__version__)
app.include_router(validate_router)
app.include_router(models_router)
app.include_router(analyze_router)


class HealthResponse(BaseModel):
    """Shape of the /api/health reply. Pydantic validates it before it is sent."""

    status: str
    service: str
    version: str
    time_utc: str


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report that the backend process is up and answering requests.

    This only proves the web server works. It does not check models or data;
    those checks are added in later milestones when those parts exist.
    """
    return HealthResponse(
        status="ok",
        service="satquery-backend",
        version=__version__,
        time_utc=datetime.now(UTC).isoformat(),
    )
