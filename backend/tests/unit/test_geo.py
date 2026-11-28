"""Geo helpers: SAR dB, percentile stretch, box overlap, alignment, preview rendering."""

import numpy as np
import pytest
import rasterio

from satquery.core.schemas import Modality
from satquery.geo.align import AlignmentError, align_pair
from satquery.geo.raster import box_iou
from satquery.geo.render import percentile_stretch, render_preview
from satquery.geo.sar import looks_like_db, to_db

from ..conftest import ORIGIN_X, ORIGIN_Y


def test_to_db_known_values():
    np.testing.assert_allclose(to_db(np.array([1.0, 0.1, 0.01])), [0.0, -10.0, -20.0], atol=1e-5)
    assert to_db(np.array([0.0]))[0] == pytest.approx(-60.0)  # zero is clipped, not -inf


def test_looks_like_db():
    assert looks_like_db(np.array([-18.0, -12.0, -3.0, 1.0]))
    assert not looks_like_db(np.array([0.02, 0.1, 0.5]))


def test_percentile_stretch_range_and_mask():
    band = np.ma.masked_array(np.arange(100, dtype=float).reshape(10, 10))
    band[0, 0] = np.ma.masked
    out = percentile_stretch(band)
    assert out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255
    assert out[0, 0] == 0  # masked pixel is black


def test_percentile_stretch_constant_band_is_grey():
    out = percentile_stretch(np.ma.masked_array(np.full((4, 4), 5.0)))
    assert (out == 128).all()


def test_box_iou():
    assert box_iou((0, 0, 2, 2), (0, 0, 2, 2)) == (1.0, (0, 0, 2, 2))
    assert box_iou((0, 0, 2, 2), (1, 0, 3, 2))[0] == pytest.approx(1 / 3)
    assert box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == (0.0, None)


def _easting_ramp(origin_x: float, width: int = 64, height: int = 64, pixel: float = 10.0):
    """Pixel value = easting (metres) of the pixel centre: lets us check alignment exactly."""
    cols = origin_x + (np.arange(width) + 0.5) * pixel
    return np.tile(cols, (1, height, 1)).astype("float32")


def test_align_pair_crops_to_overlap_and_matches_ground(make_raster):
    a = make_raster("a.tif", count=1, dtype="float32", data=_easting_ramp(ORIGIN_X))
    shifted = ORIGIN_X + 200  # 20 px east
    b = make_raster(
        "b.tif", count=1, dtype="float32", data=_easting_ramp(shifted), origin=(shifted, ORIGIN_Y)
    )
    with rasterio.open(a) as ra, rasterio.open(b) as rb:
        pair = align_pair(ra, rb)
    assert pair.reference.shape == pair.other.shape == (1, 64, 44)  # 64 - 20 columns overlap
    # Same ground spot -> same easting value in both images (ignore the 1-px edge).
    np.testing.assert_allclose(pair.other[0, :, 1:-1], pair.reference[0, :, 1:-1], atol=1e-3)


def test_align_pair_without_overlap_raises(make_raster):
    a = make_raster("a.tif")
    b = make_raster("b.tif", origin=(ORIGIN_X + 10_000, ORIGIN_Y))
    with rasterio.open(a) as ra, rasterio.open(b) as rb, pytest.raises(AlignmentError):
        align_pair(ra, rb)


def test_render_preview_returns_png(make_raster):
    with rasterio.open(make_raster("rgb.tif", width=1000, height=500)) as src:
        png = render_preview(src, Modality.OPTICAL_RGB, max_side=200)
    assert png.startswith(b"\x89PNG")
    with rasterio.MemoryFile(png) as mem, mem.open() as img:
        assert (img.width, img.height, img.count) == (200, 100, 3)


def test_render_preview_sar(make_raster):
    with rasterio.open(make_raster("s1.tif", count=2, dtype="float32")) as src:
        assert render_preview(src, Modality.SAR).startswith(b"\x89PNG")
