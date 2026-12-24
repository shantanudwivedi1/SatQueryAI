"""POST /api/validate through the real FastAPI app (in-process)."""

from fastapi.testclient import TestClient

from satquery.main import app

client = TestClient(app)


def upload(*paths):
    return [("files", (p.name, p.read_bytes(), "image/tiff")) for p in paths]


def test_single_geotiff(make_raster):
    response = client.post("/api/validate", files=upload(make_raster("rgb.tif")))
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["images"][0]["info"]["modality"] == "optical_rgb"
    assert body["images"][0]["preview_png_base64"]  # a preview was rendered


def test_bitemporal_pair(make_raster):
    files = upload(make_raster("a_20190101.tif"), make_raster("b_20251213.tif"))
    response = client.post("/api/validate", data={"mode": "bitemporal"}, files=files)
    body = response.json()
    assert body["valid"] is True
    assert body["pair"]["overlap_iou"] == 1.0


def test_bad_file_gives_report_not_crash(make_file):
    response = client.post("/api/validate", files=upload(make_file("x.tif", b"not an image")))
    assert response.status_code == 200
    assert response.json()["valid"] is False


def test_modality_override_via_form(make_raster):
    files = upload(make_raster("pan.tif", count=1))
    response = client.post("/api/validate", data={"modality_1": "sar"}, files=files)
    info = response.json()["images"][0]["info"]
    assert info["modality"] == "sar" and info["modality_overridden"] is True


def test_too_many_files(make_raster):
    files = upload(make_raster("a.tif"), make_raster("b.tif"), make_raster("c.tif"))
    assert client.post("/api/validate", files=files).status_code == 422


def test_invalid_mode_rejected(make_raster):
    response = client.post(
        "/api/validate", data={"mode": "nonsense"}, files=upload(make_raster("a.tif"))
    )
    assert response.status_code == 422


def test_the_client_filename_is_only_a_label(make_raster):
    data = make_raster("rgb.tif").read_bytes()
    for name in ("a" * 300 + ".tif", "../../etc/x.tif", "a\x00b.tif"):
        response = client.post("/api/validate", files=[("files", (name, data, "image/tiff"))])
        assert response.status_code == 200, name
        body = response.json()
        assert body["valid"] is True
        assert "/" not in body["images"][0]["info"]["filename"]
