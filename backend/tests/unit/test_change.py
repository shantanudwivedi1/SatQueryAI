"""Classical change detector (M5.1) on synthetic scenes with a known answer.

The synthetic "landscape" is smooth (gradients + gentle waves + mild texture),
like a low-contrast area seen from orbit; a painted rectangle is the known change.
"""

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from satquery.tools.change import (
    ChangeConfig,
    ChangeInputError,
    detect_changes,
    match_histograms,
    otsu_threshold,
    polygon_area,
    render_change_overlay,
)

H = W = 256
BOX = (slice(100, 140), slice(60, 120))  # 40 x 60 px painted change (3.7 % of the image)


def scene(seed: int = 0, bands: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    layers = []
    for b in range(bands):
        smooth = 800 + 3 * x + 2 * y + 250 * np.sin(x / 23 + b) * np.cos(y / 31 - b)
        layers.append(smooth + rng.normal(0, 15, (H, W)))  # mild texture
    return np.stack(layers).astype(np.float32)


def painted(img: np.ndarray, value: float = 2600.0) -> np.ndarray:
    out = img.copy()
    out[:, BOX[0], BOX[1]] = value + np.random.default_rng(9).normal(
        0, 15, out[:, BOX[0], BOX[1]].shape
    )
    return out


def truth() -> np.ndarray:
    m = np.zeros((H, W), bool)
    m[BOX] = True
    return m


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


def false_change(result) -> float:
    """Share of pixels OUTSIDE the painted box wrongly marked as changed."""
    outside = ~truth()
    return float((result.mask & outside).sum() / outside.sum())


# --- Required behaviour ------------------------------------------------------------


def test_identical_images_show_no_change():
    a = scene()
    r = detect_changes(a, a.copy())
    assert r.changed_fraction == 0.0 and r.region_count == 0
    assert r.threshold_source == "noise_floor"


def test_painted_change_is_found():
    a = scene()
    r = detect_changes(a, painted(a))
    assert iou(r.mask, truth()) >= 0.8
    assert r.regions[0].pixels == pytest.approx(truth().sum(), rel=0.15)


def test_brightness_only_change_is_ignored():
    a = scene()
    brighter = a * 1.35 + 220  # e.g. different season / sun angle / processing
    r = detect_changes(a, brighter)
    assert r.changed_fraction < 0.01


def test_brightness_change_does_not_hide_real_change():
    a = scene()
    r = detect_changes(a, painted(a) * 0.8 + 150)
    assert iou(r.mask, truth()) >= 0.8


def test_noise_is_stable():
    a = scene()
    noisy = painted(a) + np.random.default_rng(3).normal(0, 30, a.shape).astype(np.float32)
    r = detect_changes(a, noisy)
    assert iou(r.mask, truth()) >= 0.8
    assert false_change(r) < 0.01


def test_one_pixel_misregistration_is_stable():
    a = scene()
    shifted = np.roll(painted(a), shift=1, axis=2)  # after-image offset by 1 px (10 m on S2)
    r = detect_changes(a, shifted)
    assert iou(r.mask, truth()) >= 0.8
    assert false_change(r) < 0.01


def test_isolated_pixels_are_removed_by_the_sieve():
    a = scene()
    speckled = a.copy()
    rng = np.random.default_rng(5)
    rows, cols = rng.integers(0, H, 40), rng.integers(0, W, 40)
    speckled[:, rows, cols] += 3000  # 40 single-pixel spikes
    r = detect_changes(a, speckled)
    assert r.changed_pixels == 0


# --- Inputs and safeguards -----------------------------------------------------------


def test_shape_mismatch_rejected():
    with pytest.raises(ChangeInputError, match="same shape"):
        detect_changes(scene(), scene()[:, :100])


def test_oversized_input_rejected():
    with pytest.raises(ChangeInputError, match="limit"):
        detect_changes(scene(), scene(), config=ChangeConfig(max_pixels=100 * 100))


def test_many_bands_rejected_even_within_pixel_limit():
    many = np.zeros((20, 64, 64), np.float32)  # 20 bands: 5x the memory of the measured case
    with pytest.raises(ChangeInputError, match="value limit"):
        detect_changes(many, many, config=ChangeConfig(max_values=4 * 64 * 64))


def test_too_little_valid_data_rejected():
    a = scene()
    a[:, :, :] = np.nan
    a[:, :10, :10] = 1.0
    with pytest.raises(ChangeInputError, match="pixels have data"):
        detect_changes(a, scene())


def test_nodata_pixels_are_excluded():
    a = scene()
    b = painted(a)
    b[:, :, :64] = np.nan  # left quarter missing in the after-image (e.g. scene edge)
    r = detect_changes(a, b)
    assert r.valid_pixels == H * (W - 64)
    assert not r.mask[:, :64].any()
    assert iou(r.mask, truth()) >= 0.8


def test_single_band_input():
    a = scene(bands=1)
    r = detect_changes(a[0], painted(a)[0])
    assert iou(r.mask, truth()) >= 0.8


def test_regions_in_map_units():
    a = scene()
    transform = from_origin(220_000, 1_930_000, 10, 10)  # 10 m pixels, UTM 44N
    r = detect_changes(a, painted(a), transform=transform, crs=CRS.from_epsg(32644))
    region = r.regions[0]
    assert region.area_m2 == pytest.approx(truth().sum() * 100, rel=0.15)  # 100 m² per pixel
    min_x, _, max_x, _ = region.bbox
    assert 220_000 + 60 * 10 <= min_x + 20 and max_x <= 220_000 + 120 * 10 + 20
    assert region.geometry["type"] == "Polygon"


def test_no_m2_for_grids_in_feet():
    a = scene()
    transform = from_origin(6_000_000, 2_100_000, 30, 30)  # 30 ft pixels
    r = detect_changes(a, painted(a), transform=transform, crs=CRS.from_epsg(2227))  # US ft
    assert r.regions[0].area_m2 is None


def test_regions_without_georeference_use_pixels():
    a = scene()
    r = detect_changes(a, painted(a))
    assert r.regions[0].area_m2 is None


# --- Building blocks ----------------------------------------------------------------------


def test_histogram_match_recovers_a_monotone_transform():
    a = scene()
    valid = np.ones((H, W), bool)
    matched = match_histograms(a * 2 + 500, a, valid)
    np.testing.assert_allclose(matched, a, rtol=1e-4, atol=1e-2)


def test_otsu_separates_two_groups():
    values = np.concatenate([np.full(900, 0.05), np.full(100, 0.9)])
    assert 0.05 < otsu_threshold(values) < 0.9
    assert otsu_threshold(np.zeros(100)) is None


def test_polygon_area_with_hole():
    square = {
        "type": "Polygon",
        "coordinates": [
            [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)],
            [(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)],
        ],
    }
    assert polygon_area(square) == 96


def test_overlay_png_marks_changes_in_red():
    a = scene()
    r = detect_changes(a, painted(a))
    png = render_change_overlay(painted(a), r.mask)
    with rasterio.MemoryFile(png) as mem, mem.open() as img:
        rgb = img.read()
    assert rgb.shape == (3, H, W)
    inside, outside = rgb[:, 120, 90], rgb[:, 20, 20]
    assert inside[0] > inside[1] + 50  # red tint on changed pixels
    assert outside[0] == outside[1] == outside[2]  # grey elsewhere


# --- Documented limitation ----------------------------------------------------------------


def test_known_limitation_cloud_is_reported_as_change():
    """A cloud is a real pixel change, so the method flags it. This test documents
    that behaviour: the detector cannot tell clouds from land-cover change."""
    a = scene()
    cloudy = a.copy()
    y, x = np.mgrid[0:H, 0:W]
    cloud = (y - 60) ** 2 + (x - 190) ** 2 < 25**2
    cloudy[:, cloud] = 3800
    r = detect_changes(a, cloudy)
    assert iou(r.mask, cloud) >= 0.8
