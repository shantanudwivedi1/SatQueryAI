"""Application settings, read from environment variables with safe defaults.

SATQUERY_REGISTRY          path to the model registry file (default: configs/registry.toml)
SATQUERY_ALLOW_MOCKS       "1"/"true" to allow mock models (default: off)
SATQUERY_SAVE_TRACES       "1"/"true" to save each request's trace as JSON (default: off)
SATQUERY_TRACE_DIR         where saved traces go (default: data/traces, gitignored)
SATQUERY_MAX_WAITING       requests allowed to queue for the model (default: 2)
SATQUERY_MODEL_WAIT_S      longest a request waits for its turn at the model (default: 300)
SATQUERY_AUTH_DB           SQLite file for users and sessions (default: data/auth.db, gitignored)
SATQUERY_SESSION_DAYS      how long a login stays valid (default: 7)
SATQUERY_COOKIE_SECURE     "1"/"true" to send the session cookie over HTTPS only (set it in production)
"""

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]  # core -> satquery -> backend -> repo


def _flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class Settings:
    registry_path: Path
    allow_mocks: bool
    save_traces: bool = False
    trace_dir: Path = REPO_ROOT / "data" / "traces"
    max_waiting: int = 2
    model_wait_s: float = 300.0
    auth_db_path: Path = REPO_ROOT / "data" / "auth.db"
    session_days: int = 7
    cookie_secure: bool = False


def get_settings() -> Settings:
    return Settings(
        registry_path=Path(
            os.environ.get("SATQUERY_REGISTRY", REPO_ROOT / "configs" / "registry.toml")
        ),
        allow_mocks=_flag("SATQUERY_ALLOW_MOCKS"),
        save_traces=_flag("SATQUERY_SAVE_TRACES"),
        trace_dir=Path(os.environ.get("SATQUERY_TRACE_DIR", REPO_ROOT / "data" / "traces")),
        max_waiting=int(os.environ.get("SATQUERY_MAX_WAITING", "2")),
        model_wait_s=float(os.environ.get("SATQUERY_MODEL_WAIT_S", "300")),
        auth_db_path=Path(os.environ.get("SATQUERY_AUTH_DB", REPO_ROOT / "data" / "auth.db")),
        session_days=int(os.environ.get("SATQUERY_SESSION_DAYS", "7")),
        cookie_secure=_flag("SATQUERY_COOKIE_SECURE"),
    )
