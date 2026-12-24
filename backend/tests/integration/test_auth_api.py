"""Authentication end to end over HTTP (M4.5), with a fresh SQLite file per test."""

import sqlite3
import stat

import pytest
from fastapi.testclient import TestClient

from satquery.auth.passwords import hash_password, verify_password
from satquery.main import app

pytestmark = pytest.mark.real_auth  # no signed-in test user: the real check runs

ALICE = {"name": "Alice", "email": "alice@example.com", "password": "correct horse 42"}


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "auth.db"
    monkeypatch.setenv("SATQUERY_AUTH_DB", str(path))
    return path


@pytest.fixture
def client(db_path):
    return TestClient(app)  # keeps cookies between requests, like a browser


def register(client, **overrides):
    return client.post("/api/auth/register", json={**ALICE, **overrides})


# --- Registration ---------------------------------------------------------------------


def test_register_creates_account_and_logs_in(client):
    response = register(client)
    assert response.status_code == 201
    assert response.json() == {"id": 1, "name": "Alice", "email": "alice@example.com"}
    cookie = response.headers["set-cookie"].lower()
    assert "satquery_session=" in cookie and "httponly" in cookie and "samesite=lax" in cookie
    assert client.get("/api/auth/me").json()["email"] == "alice@example.com"


def test_password_is_stored_hashed_never_plain(client, db_path):
    register(client)
    with sqlite3.connect(db_path) as db:
        stored = db.execute("SELECT password_hash FROM users").fetchone()[0]
    assert ALICE["password"] not in stored and stored.startswith("scrypt$")
    assert verify_password(ALICE["password"], stored)


def test_session_token_is_stored_hashed(client, db_path):
    register(client)
    token = client.cookies.get("satquery_session")
    with sqlite3.connect(db_path) as db:
        stored = db.execute("SELECT token_hash FROM sessions").fetchone()[0]
    assert token and token != stored and len(stored) == 64


def test_duplicate_email_is_refused_case_insensitively(client):
    register(client)
    response = register(TestClient(app), email="  ALICE@Example.com ")
    assert response.status_code == 409
    assert response.json()["detail"] == "An account with this email already exists."


@pytest.mark.parametrize(
    "overrides",
    [
        {"email": "not-an-email"},
        {"password": "short"},
        {"name": "   "},
        {"password": "x" * 129},
    ],
)
def test_invalid_registration_is_rejected(client, overrides):
    assert register(client, **overrides).status_code == 422


# --- Login ------------------------------------------------------------------------------


def test_login_with_valid_credentials(client):
    register(client)
    fresh = TestClient(app)
    response = fresh.post(
        "/api/auth/login", json={"email": "Alice@Example.com", "password": ALICE["password"]}
    )
    assert response.status_code == 200 and response.json()["name"] == "Alice"
    assert fresh.get("/api/auth/me").status_code == 200


@pytest.mark.parametrize(
    "email, password",
    [("alice@example.com", "wrong password"), ("nobody@example.com", "correct horse 42")],
)
def test_bad_credentials_get_one_generic_error(client, email, password):
    register(client)
    fresh = TestClient(app)
    response = fresh.post("/api/auth/login", json={"email": email, "password": password})
    assert response.status_code == 401
    assert response.json()["detail"] == "Incorrect email or password."
    assert "satquery_session" not in fresh.cookies


# --- Protected endpoints and logout ---------------------------------------------------------


@pytest.mark.parametrize(
    "method, path",
    [("get", "/api/models"), ("post", "/api/validate"), ("post", "/api/analyze")],
)
def test_protected_endpoints_need_login(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 401
    assert response.json()["detail"] == "Please log in to continue."


def test_logged_in_user_can_use_protected_endpoints(client):
    register(client)
    assert client.get("/api/models").status_code == 200


def test_health_stays_public(client):
    assert client.get("/api/health").status_code == 200


def test_logout_ends_the_session_on_the_server(client):
    register(client)
    old_token = client.cookies.get("satquery_session")
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401
    # The old cookie value is useless even if someone kept a copy.
    replay = TestClient(app, cookies={"satquery_session": old_token})
    assert replay.get("/api/models").status_code == 401


def test_session_survives_a_new_client_with_the_same_cookie(client):
    """What a page refresh does: the browser sends the same cookie again."""
    register(client)
    refreshed = TestClient(
        app, cookies={"satquery_session": client.cookies.get("satquery_session")}
    )
    assert refreshed.get("/api/auth/me").json()["email"] == "alice@example.com"


def test_expired_session_is_rejected(client, db_path):
    register(client)
    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00+00:00'")
    assert client.get("/api/auth/me").status_code == 401


def test_forged_cookie_is_rejected(db_path):
    forged = TestClient(app, cookies={"satquery_session": "made-up-token"})
    assert forged.get("/api/auth/me").status_code == 401


# --- Password hashing unit check ------------------------------------------------------------


def test_hash_uses_a_random_salt():
    a, b = hash_password("same password"), hash_password("same password")
    assert a != b and verify_password("same password", a) and verify_password("same password", b)
    assert not verify_password("other password", a)
    assert not verify_password("anything", "not-a-valid-hash")


def test_new_database_is_private_to_its_owner(client, db_path):
    register(client)
    assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
