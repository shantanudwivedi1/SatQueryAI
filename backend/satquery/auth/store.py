"""Users and sessions in a small SQLite database (Python standard library).

Sessions are server-side: the browser holds a random token in an HttpOnly cookie,
and only a SHA-256 hash of that token is stored here. A copy of this database
therefore cannot be used to log in as anyone. Logging out deletes the session row.
"""

import hashlib
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from satquery.auth.passwords import DUMMY_HASH, hash_password, verify_password

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
"""


class DuplicateEmailError(ValueError):
    pass


@dataclass(frozen=True)
class User:
    id: int
    name: str
    email: str


def _now() -> datetime:
    return datetime.now(UTC)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class AuthStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(mode=0o600)  # a new file is readable by its owner only
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    # --- Users ----------------------------------------------------------------------

    def create_user(self, name: str, email: str, password: str) -> User:
        """Create an account. Email is stored lower-cased; duplicates are refused."""
        email = email.strip().lower()
        password_hash = hash_password(password)
        try:
            with closing(self._connect()) as db, db:
                cursor = db.execute(
                    "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (name.strip(), email, password_hash, _now().isoformat()),
                )
                user_id = cursor.lastrowid
        except sqlite3.IntegrityError as exc:
            raise DuplicateEmailError(email) from exc
        return User(id=int(user_id), name=name.strip(), email=email)

    def authenticate(self, email: str, password: str) -> User | None:
        """The user if email and password match, else None (same work either way)."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, name, email, password_hash FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()
        if row is None:
            verify_password(password, DUMMY_HASH)  # keep timing similar for unknown emails
            return None
        return User(row[0], row[1], row[2]) if verify_password(password, row[3]) else None

    # --- Sessions -------------------------------------------------------------------

    def create_session(self, user: User, days: int) -> str:
        """Start a session and return the raw token (only its hash is stored)."""
        token = secrets.token_urlsafe(32)
        now = _now()
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))
            db.execute(
                "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    _token_hash(token),
                    user.id,
                    now.isoformat(),
                    (now + timedelta(days=days)).isoformat(),
                ),
            )
        return token

    def user_for_session(self, token: str) -> User | None:
        """The logged-in user for a valid, unexpired token, else None."""
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT u.id, u.name, u.email FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ? AND s.expires_at > ?",
                (_token_hash(token), _now().isoformat()),
            ).fetchone()
        return User(*row) if row else None

    def delete_session(self, token: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
