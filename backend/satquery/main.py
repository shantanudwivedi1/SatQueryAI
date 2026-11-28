"""FastAPI application entry point.

Run locally (from the backend/ folder):
    uv run uvicorn satquery.main:app --reload --port 8000

Routes: GET /api/health (here), POST /api/validate (api/validate.py),
GET /api/models (api/models.py), POST /api/analyze (api/analyze.py),
/api/auth/* (api/auth.py). All but /api/health and /api/auth/* need a login.
"""

from datetime import UTC, datetime

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from satquery import __version__
from satquery.api.analyze import router as analyze_router
from satquery.api.auth import router as auth_router
from satquery.api.models import router as models_router
from satquery.api.validate import router as validate_router
from satquery.auth.dependencies import require_user

app = FastAPI(title="SatQuery AI", version=__version__)
app.include_router(auth_router)  # public: sign up, log in, log out, me

# Everything that touches images or models needs a logged-in user (M4.5).
# /api/health stays public so the UI can show whether the backend is up.
_logged_in = [Depends(require_user)]
app.include_router(validate_router, dependencies=_logged_in)
app.include_router(models_router, dependencies=_logged_in)
app.include_router(analyze_router, dependencies=_logged_in)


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
