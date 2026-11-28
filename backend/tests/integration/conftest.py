"""Integration-test setup for the login requirement added in M4.5.

The M1-M3 API tests check validation, models and analysis, not login, so they
run as an already signed-in test user (FastAPI dependency override). Tests that
exercise the real login check use the `real_auth` marker to opt out.
"""

import pytest

from satquery.auth.dependencies import require_user
from satquery.auth.store import User
from satquery.main import app

TEST_USER = User(id=0, name="Test User", email="test@example.com")


@pytest.fixture(autouse=True)
def signed_in_user(request):
    if request.node.get_closest_marker("real_auth"):
        yield None
        return
    app.dependency_overrides[require_user] = lambda: TEST_USER
    yield TEST_USER
    app.dependency_overrides.pop(require_user, None)
