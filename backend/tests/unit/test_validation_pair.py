"""Pair validation: two dates, or optical + SAR."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform

from satquery.core.schemas import Level, PairMode
from satquery.geo.align import AlignmentError, align_pair
from satquery.validation.service import validate_inputs

from ..conftest import ORIGIN_X, ORIGIN_Y


def run(mode, *paths, benchmark_mode=False):
    files = [(str(p), p.name) for p in paths]
    return validate_inputs(mode, files, benchmark_mode, with_previews=False)


def pair_level(response, check_name):
    levels = [c.level for c in response.pair.checks if c.name == check_name]
    assert levels, f"no '{check_name}' in {[c.name for c in response.pair.checks]}"
    return levels[0]


def test_good_bitemporal_pair(make_raster):
    a = make_raster("site_20190110.tif")
    b = make_raster("site_20251213.tif")
    r = run(PairMode.BITEMPORAL, a, b)
    assert r.valid
    assert r.pair.overlap_iou == 1.0
    assert pair_level(r, "dates") == Level.OK


def test_wrong_file_count(make_raster):
    r = run(PairMode.BITEMPORAL, make_raster("only.tif"))
    assert not r.valid
    assert r.images[0].checks[0].name == "file_count"


def test_no_overlap_is_rejected(make_raster):
    a = make_raster("a_20190101.tif")
    b = make_raster("b_20250101.tif", origin=(ORIGIN_X + 5_000, ORIGIN_Y))  # 5 km east
    r = run(PairMode.BITEMPORAL, a, b)
    assert not r.valid
    assert pair_level(r, "overlap") == Level.ERROR


def test_partial_overlap_warns(make_raster):
    a = make_raster("a_20190101.tif")
    b = make_raster("b_20250101.tif", origin=(ORIGIN_X + 320, ORIGIN_Y))  # half a 640 m tile
    r = run(PairMode.BITEMPORAL, a, b)
    assert r.valid
    assert pair_level(r, "overlap") == Level.WARNING
    assert abs(r.pair.overlap_iou - 1 / 3) < 0.01  # overlap 1/2 of each -> IoU = 1/3


def test_same_date_warns(make_raster):
    r = run(PairMode.BITEMPORAL, make_raster("a_20250101.tif"), make_raster("b_20250101.tif"))
    assert pair_level(r, "dates") == Level.WARNING


def test_unknown_dates_warn(make_raster):
    r = run(PairMode.BITEMPORAL, make_raster("a.tif"), make_raster("b.tif"))
    assert pair_level(r, "dates") == Level.WARNING


def test_bitemporal_across_sensor_types_is_rejected(make_raster):
    optical = make_raster("opt_20250101.tif")
    sar = make_raster("sar_20250201.tif", count=2, dtype="float32")
    r = run(PairMode.BITEMPORAL, optical, sar)
    assert pair_level(r, "modalities") == Level.ERROR


def test_optical_sar_pair_ok(make_raster):
    optical = make_raster(
        "s2_20251213.tif", count=4, dtype="uint16", descriptions=["B02", "B03", "B04", "B08"]
    )
    sar = make_raster("s1_20251210.tif", count=2, dtype="float32", descriptions=["VV", "VH"])
    r = run(PairMode.OPTICAL_SAR, optical, sar)
    assert r.valid
    assert pair_level(r, "modalities") == Level.OK
    assert pair_level(r, "dates") == Level.OK


def test_optical_sar_with_two_optical_is_rejected(make_raster):
    r = run(PairMode.OPTICAL_SAR, make_raster("a.tif"), make_raster("b.tif"))
    assert pair_level(r, "modalities") == Level.ERROR


def test_optical_sar_far_apart_in_time_warns(make_raster):
    optical = make_raster("s2_20250101.tif")
    sar = make_raster("s1_20250601.tif", count=2, dtype="float32")
    r = run(PairMode.OPTICAL_SAR, optical, sar)
    assert pair_level(r, "dates") == Level.WARNING


def test_one_georeferenced_one_not_is_rejected(make_raster):
    r = run(PairMode.BITEMPORAL, make_raster("a.tif"), make_raster("b.tif", crs=None))
    assert pair_level(r, "overlap") == Level.ERROR


def test_benchmark_pngs_same_size_assumed_aligned(make_raster):
    a = make_raster("a.png", driver="PNG", crs=None)
    b = make_raster("b.png", driver="PNG", crs=None)
    r = run(PairMode.BITEMPORAL, a, b, benchmark_mode=True)
    assert pair_level(r, "overlap") == Level.WARNING


def test_benchmark_pngs_different_size_rejected(make_raster):
    a = make_raster("a.png", driver="PNG", crs=None)
    b = make_raster("b.png", driver="PNG", crs=None, width=80)
    r = run(PairMode.BITEMPORAL, a, b, benchmark_mode=True)
    assert pair_level(r, "overlap") == Level.ERROR


def test_pair_in_different_utm_zones_still_overlaps(make_raster):
    # Hyderabad sits on the UTM 43/44 boundary: real pairs can come in different CRSs.
    xs, ys = transform("EPSG:32644", "EPSG:32643", [ORIGIN_X], [ORIGIN_Y])
    a = make_raster("a_20190101.tif")
    b = make_raster("b_20250101.tif", crs="EPSG:32643", origin=(xs[0], ys[0]))
    r = run(PairMode.BITEMPORAL, a, b)
    assert r.valid
    assert pair_level(r, "crs") == Level.OK
    assert r.pair.overlap_iou > 0.8  # not exactly 1: the grids are rotated relative to each other


def test_pair_blocked_when_an_image_has_errors(make_raster, make_file):
    r = run(PairMode.BITEMPORAL, make_raster("a.tif"), make_file("b.tif", b"junk"))
    assert pair_level(r, "pair") == Level.ERROR


def test_realignment_note_names_the_image_that_is_moved(make_raster):
    """The radar image is moved onto the optical one, whichever was uploaded first."""
    optical = make_raster("o_20250101.tif", count=4, dtype="uint16")
    radar = make_raster(
        "s_20250102.tif", count=2, dtype="float32", descriptions=["VV", "VH"], crs="EPSG:32643",
        origin=(858_000.0, 1_932_000.0), width=300, height=300, pixel=30.0,
    )  # fmt: skip
    for pair in ((optical, radar), (radar, optical)):
        text = " ".join(c.message for c in run(PairMode.OPTICAL_SAR, *pair).pair.checks)
        assert "the radar image will be reprojected onto the optical one" in text
        assert "the radar image will be resampled" in text
        assert "second image" not in text


def test_rotated_or_flipped_images_are_refused(tmp_path):
    """Before this check, two identical rotated images were reported as about half changed."""
    grid = from_origin(ORIGIN_X, ORIGIN_Y, 10, 10)
    for name, transform_ in (
        ("rotated", grid @ Affine.rotation(20)),
        ("flipped", grid @ Affine.scale(1, -1)),
    ):
        paths = [tmp_path / f"{name}_{day}.tif" for day in ("20250101", "20250201")]
        for path in paths:
            with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=3,
                               dtype="uint8", crs="EPSG:32644", transform=transform_) as dst:  # fmt: skip
                dst.write(np.random.default_rng(0).integers(1, 255, (3, 64, 64), "uint8"))
        r = run(PairMode.BITEMPORAL, *paths)
        assert pair_level(r, "overlap") == Level.ERROR
        assert "north-up" in " ".join(c.message for c in r.pair.checks)
        with (
            rasterio.open(paths[0]) as a,
            rasterio.open(paths[1]) as b,
            pytest.raises(AlignmentError, match="north-up"),
        ):
            align_pair(a, b)
