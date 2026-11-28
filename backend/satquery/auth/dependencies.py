"""FastAPI dependencies: the auth store and the "must be logged in" check."""

from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, Request

from satquery.auth.store import AuthStore, User
from satquery.core.config import get_settings

COOKIE_NAME = "satquery_session"


@lru_cache
def _store_for(path: str) -> AuthStore:
    return AuthStore(Path(path))


def get_store() -> AuthStore:
    return _store_for(str(get_settings().auth_db_path))


def require_user(request: Request) -> User:
    """Return the logged-in user, or answer 401 if there is no valid session cookie."""
    token = request.cookies.get(COOKIE_NAME)
    user = get_store().user_for_session(token) if token else None
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    return user
