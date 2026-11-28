"""FastAPI application entry point.

Run locally (from the backend/ folder):
    uv run uvicorn satquery.main:app --reload --port 8000

M0 scope: a single health endpoint. Nothing else lives here yet.
"""

from datetime import UTC, datetime

from fastapi import FastAPI
from pydantic import BaseModel

from satquery import __version__

app = FastAPI(title="SatQuery AI", version=__version__)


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
