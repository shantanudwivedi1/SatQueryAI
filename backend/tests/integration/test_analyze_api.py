"""POST /api/analyze over HTTP: form handling, statuses, mocks, and concurrency.

The registry is replaced through FastAPI's dependency override with one whose
real card is served by a FakeVLM test double (or, where stated, a mock that is
explicitly allowed). Mocks are never enabled by default.
"""

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from satquery.main import app
from satquery.registry import get_registry

from ..agent_fakes import make_registry

client = TestClient(app)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def use(registry):
    app.dependency_overrides[get_registry] = lambda: registry


def teardown_function():
    app.dependency_overrides.clear()


def upload(*paths):
    return [("files", (p.name, p.read_bytes(), "application/octet-stream")) for p in paths]


def test_ok_over_http(make_raster):
    registry, _ = make_registry(answer="Yes")
    use(registry)
    response = client.post(
        "/api/analyze", data={"query": "Is there water?"}, files=upload(make_raster("rgb.tif"))
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["answer"] == "Yes"
    assert body["task_type"] == "vqa_single" and body["model"]["id"] == "fake-real-vlm"
    assert [s["name"] for s in body["trace"]["steps"]][:3] == ["interpret", "validate", "route"]
    assert body["preview_png_base64"] is None


def test_include_preview_and_explicit_task(make_raster):
    registry, _ = make_registry()
    use(registry)
    body = client.post(
        "/api/analyze",
        data={"task": "caption", "include_preview": "true"},
        files=upload(make_raster("rgb.tif")),
    ).json()
    assert body["status"] == "ok" and body["task_type"] == "caption"
    assert body["preview_png_base64"]


def test_understood_failures_are_http_200_with_status(make_raster, make_file):
    registry, _ = make_registry()
    use(registry)
    cases = [
        ({"query": "Where is the lake?"}, [make_raster("a.tif")], "unsupported_task"),
        ({"query": "roads"}, [make_raster("b.tif")], "needs_clarification"),
        ({"query": "Is it ok?"}, [make_file("x.tif", b"junk")], "invalid_input"),
        (
            {"query": "Describe"},
            [make_raster("c.tif"), make_raster("d.tif")],
            "needs_clarification",
        ),
    ]
    for data, paths, expected in cases:
        response = client.post("/api/analyze", data=data, files=upload(*paths))
        assert response.status_code == 200, data
        assert response.json()["status"] == expected, data
        assert response.json()["answer"] is None


@pytest.mark.parametrize(
    "data, n_files",
    [
        ({"query": "x", "task": "translate"}, 1),  # unknown task value
        ({"query": "x" * 2001}, 1),  # query too long
        ({"query": "x"}, 3),  # too many files
        ({"query": "x"}, 0),  # no file
    ],
)
def test_malformed_requests_are_422(make_raster, data, n_files):
    registry, _ = make_registry()
    use(registry)
    paths = [make_raster(f"f{i}.tif") for i in range(n_files)]
    response = client.post("/api/analyze", data=data, files=upload(*paths) or None)
    assert response.status_code == 422


def test_mock_only_when_explicitly_allowed(make_raster):
    use(make_registry(allow_mocks=True, include_real=False)[0])
    body = client.post(
        "/api/analyze", data={"query": "Is there water?"}, files=upload(make_raster("rgb.tif"))
    ).json()
    assert body["status"] == "ok" and body["model"]["is_mock"] is True

    use(make_registry(allow_mocks=False, include_real=False)[0])
    body = client.post(
        "/api/analyze", data={"query": "Is there water?"}, files=upload(make_raster("rgb.tif"))
    ).json()
    assert body["status"] == "unsupported_task" and body["answer"] is None


# --- Concurrency ---------------------------------------------------------------------


@pytest.mark.anyio
async def test_event_loop_stays_free_while_model_is_busy(make_raster):
    registry, _ = make_registry(delay_s=1.0)  # a slow "model"
    use(registry)
    files = upload(make_raster("rgb.tif"))
    transport = httpx.ASGITransport(app=app)
    done: dict[str, float] = {}

    async def timed(name, coro):
        response = await coro
        done[name] = time.perf_counter() - t0
        return response

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        t0 = time.perf_counter()
        analysis = asyncio.create_task(
            timed(
                "analyze", ac.post("/api/analyze", data={"query": "Is there water?"}, files=files)
            )
        )
        await asyncio.sleep(0.2)  # analysis is now inside the slow model call
        health = await timed("health", ac.get("/api/health"))
        result = await analysis
    # Compare finish times (a timer started after the sleep would itself be delayed
    # by a blocked loop and hide the problem). Free loop: health ~0.2 s, analysis ~1 s.
    assert health.status_code == 200 and result.json()["status"] == "ok"
    assert done["health"] < done["analyze"], f"event loop was blocked: {done}"
    assert done["health"] < 0.6, f"health finished late: {done}"


@pytest.mark.anyio
async def test_concurrent_requests_never_overlap_in_the_model(make_raster):
    registry, fake = make_registry(delay_s=0.3)
    use(registry)
    files = upload(make_raster("rgb.tif"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        replies = await asyncio.gather(
            *[
                ac.post("/api/analyze", data={"query": "Is there water?"}, files=files)
                for _ in range(3)
            ]
        )
    statuses = [r.json()["status"] for r in replies]
    assert statuses == ["ok", "ok", "ok"]  # 1 running + 2 waiting fits the default queue (2)
    assert fake.max_active == 1  # never two model calls at once
    waits = sorted(r.json()["trace"]["inference"]["waited_for_model_s"] for r in replies)
    assert waits[0] < 0.1 and waits[-1] >= 0.4  # later requests really queued


@pytest.mark.anyio
async def test_full_queue_returns_model_busy(make_raster, monkeypatch):
    monkeypatch.setenv("SATQUERY_MAX_WAITING", "0")
    registry, fake = make_registry(delay_s=0.5)
    use(registry)
    files = upload(make_raster("rgb.tif"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        first = asyncio.create_task(
            ac.post("/api/analyze", data={"query": "Is there water?"}, files=files)
        )
        await asyncio.sleep(0.2)
        second = await ac.post("/api/analyze", data={"query": "Is there water?"}, files=files)
        first = await first
    assert first.json()["status"] == "ok"
    assert second.json()["status"] == "model_busy" and second.json()["answer"] is None
    assert len(fake.requests) == 1  # the rejected request never reached the model


def test_two_image_change_question_over_http(make_raster):
    from ..unit.test_change import painted, scene
    from ..unit.test_orchestrator_pair import registry_with

    registry, fake = registry_with()
    use(registry)
    size = {"width": 256, "height": 256, "dtype": "uint16"}
    base = scene()
    files = upload(
        make_raster("a_20251201.tif", data=base, **size),
        make_raster("b_20251228.tif", data=painted(base), **size),
    )
    body = client.post("/api/analyze", data={"query": "Has anything changed?"}, files=files).json()
    assert body["status"] == "ok" and body["task_type"] == "change_detect"
    assert body["answer"].startswith("Yes: about 3.7%")
    assert body["evidence"]["change_map_png_base64"] and body["evidence"]["region_count"] == 1
    assert fake.requests == []


def test_optical_radar_question_over_http(tmp_path):
    from satquery.core.config import REPO_ROOT
    from satquery.evaluation.m7_cases import build_case
    from satquery.registry.registry import ModelRegistry

    use(ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml"))
    optical, radar = build_case({"id": "a", "optical": {}, "sar": {}}, tmp_path)
    data = {"query": "Is there water?"}
    body = client.post("/api/analyze", data=data, files=upload(optical, radar)).json()
    assert body["status"] == "ok" and body["task_type"] == "cross_modal"
    assert body["answer"].startswith("Yes")
    assert body["optical_sar"]["topics"][0]["map_png_base64"]

    # The second image's sensor can be set by hand: two "optical" images make the question unclear.
    data["modality_2"] = "multispectral"
    body = client.post("/api/analyze", data=data, files=upload(optical, radar)).json()
    assert body["status"] == "needs_clarification"
