"""Password hashing with scrypt (Python standard library, no extra package).

scrypt is deliberately slow and memory-hungry, so guessing passwords from a stolen
database is expensive. Parameters follow the OWASP Password Storage Cheat Sheet
minimum (N=2^17, r=8, p=1): about 0.26 s per hash on the M1. Each password gets
its own random salt, and the parameters are stored with the hash, so they can be
raised later without breaking existing accounts.

Stored format:  scrypt$<n>$<r>$<p>$<salt, base64>$<hash, base64>
"""

import base64
import hashlib
import hmac
import os
import threading

N, R, P = 2**17, 8, 1
SALT_BYTES = 16
KEY_BYTES = 32
_MAXMEM = 256 * 1024 * 1024  # scrypt needs ~128 MB at N=2^17, r=8
# Each hash holds ~128 MB, so a burst of logins could exhaust an 8 GB machine. Others wait.
_SLOTS = threading.BoundedSemaphore(2)


def _derive(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    with _SLOTS:
        return hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=_MAXMEM, dklen=KEY_BYTES
        )


def hash_password(password: str) -> str:
    salt = os.urandom(SALT_BYTES)
    key = _derive(password, salt, N, R, P)
    b64 = base64.b64encode
    return f"scrypt${N}${R}${P}${b64(salt).decode()}${b64(key).decode()}"


def verify_password(password: str, stored: str) -> bool:
    """True if `password` matches the stored hash. Constant-time comparison."""
    try:
        scheme, n, r, p, salt_b64, key_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(key_b64)
        actual = _derive(password, salt, int(n), int(r), int(p))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Used when an email is unknown, so a failed login takes as long either way
# (otherwise response time would reveal which emails have accounts).
DUMMY_HASH = hash_password(base64.b64encode(os.urandom(12)).decode())
