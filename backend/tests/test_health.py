"""Tests for the health endpoint.

TestClient calls the app in-process, so no server needs to be running.
"""

from datetime import datetime

from fastapi.testclient import TestClient

from satquery import __version__
from satquery.main import app

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "satquery-backend"
    assert body["version"] == __version__
    # time_utc must be a real ISO-8601 timestamp, not just any string
    datetime.fromisoformat(body["time_utc"])


def test_unknown_route_is_404():
    response = client.get("/api/does-not-exist")

    assert response.status_code == 404
