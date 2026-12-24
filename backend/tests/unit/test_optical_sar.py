"""M7.1 optical + radar comparison, on synthetic arrays with known answers."""

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from satquery.geo.align import align_pair
from satquery.geo.raster import open_raster
from satquery.tools import optical_sar as osar
from satquery.tools.optical_sar import (
    Agreement,
    OpticalSarConfig,
    OpticalSarInputError,
    caveats,
    compare_maps,
    compare_optical_sar,
    lee_filter,
    normalised_difference,
    render_agreement,
    time_gap_caveat,
)

SIZE = 80
LAKE = (slice(20, 60), slice(20, 60))  # 1,600 pixels
UTM = {"transform": from_origin(220_000, 1_930_000, 10, 10), "crs": CRS.from_epsg(32644)}


def scene(lake=LAKE, looks: float | None = None) -> dict[str, np.ndarray]:
    """Vegetated land (NDVI 0.6, VV -8 dB) with a lake (NDWI 0.5, VV -20 dB)."""
    water = np.zeros((SIZE, SIZE), bool)
    if lake:
        water[lake] = True
    out = {
        "green": np.where(water, 900.0, 800.0),
        "red": np.where(water, 500.0, 750.0),
        "nir": np.where(water, 300.0, 3000.0),
        "vv": np.where(water, 0.01, 10**-0.8),
        "vh": np.where(water, 0.002, 0.04),
    }
    if looks:
        rng = np.random.default_rng(0)
        for band in ("vv", "vh"):
            out[band] = out[band] * rng.gamma(looks, 1 / looks, water.shape)
    return {k: v.astype(np.float32) for k, v in out.items()}


# --- Indices ----------------------------------------------------------------------------------


def test_normalised_difference_known_values():
    out = normalised_difference(np.array([3.0, 1.0, 2.0]), np.array([1.0, 3.0, 2.0]))
    np.testing.assert_allclose(out, [0.5, -0.5, 0.0])


def test_normalised_difference_is_nan_without_a_usable_value():
    out = normalised_difference(np.array([np.nan, 0.0, -5.0]), np.array([1.0, 0.0, 2.0]))
    assert np.isnan(out).all()


# --- Lee filter ---------------------------------------------------------------------------------


def test_lee_keeps_a_constant_image():
    np.testing.assert_allclose(lee_filter(np.full((20, 20), 0.05)), 0.05, rtol=1e-6)


def test_lee_hand_computed():
    # 3x3 window, eight 1s and a centre of 10: mean 2, variance (8 + 100)/9 - 4 = 8.
    # looks = 4 -> signal variance (8 - 4/4) / 1.25 = 5.6, weight 0.7 -> 2 + 0.7 * 8 = 7.6.
    image = np.ones((3, 3))
    image[1, 1] = 10
    assert lee_filter(image, window=3, looks=4)[1, 1] == pytest.approx(7.6)


def test_lee_reduces_speckle_and_keeps_the_mean():
    noisy = np.random.default_rng(0).gamma(4.4, 0.1 / 4.4, (200, 200))
    out = lee_filter(noisy)
    assert out.std() < noisy.std() / 3
    assert out.mean() == pytest.approx(noisy.mean(), rel=0.02)


def test_lee_keeps_an_edge():
    image = np.full((40, 40), 0.01)
    image[:, 20:] = 1.0
    out = lee_filter(image)
    assert out[20, 19] < 0.3
    assert out[20, 20] > 0.7


def test_lee_ignores_missing_pixels_and_keeps_them_missing():
    image = np.full((20, 20), 0.05)
    image[5:8, 5:8] = np.nan
    out = lee_filter(image)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(image))
    np.testing.assert_allclose(out[np.isfinite(out)], 0.05, rtol=1e-6)


def test_lee_is_exact_for_dark_water_next_to_very_bright_buildings():
    image = np.full((60, 200), 0.005)
    image[:, 150:] = 1e5
    np.testing.assert_allclose(lee_filter(image)[:, :140], 0.005, rtol=1e-6)


@pytest.mark.parametrize("bad", [{"window": 4}, {"window": 1}, {"looks": 0}])
def test_lee_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        lee_filter(np.ones((9, 9)), **bad)


# --- Comparison --------------------------------------------------------------------------------------


def test_both_sensors_find_the_lake_under_speckle():
    r = compare_optical_sar(**scene(looks=4.4), **UTM)
    assert r.water.iou > 0.9
    assert r.water.agreement[40, 40] == Agreement.BOTH
    assert r.water.agreement[5, 5] == Agreement.NEITHER
    assert r.optical_vegetation[5, 5]
    assert not r.optical_vegetation[40, 40]
    assert r.pixel_area_m2 == 100


def test_counts_cover_every_pixel_once():
    s = scene()
    s["vv"][:10] = np.nan
    r = compare_optical_sar(**s)
    assert sum(r.water.counts.values()) == SIZE * SIZE
    assert r.common_pixels == SIZE * SIZE - 10 * SIZE


def test_db_and_linear_radar_give_the_same_maps():
    s = scene(looks=4.4)
    in_db = s | {b: 10 * np.log10(s[b]) for b in ("vv", "vh")}
    a, b = compare_optical_sar(**s), compare_optical_sar(**in_db)
    np.testing.assert_array_equal(a.water.agreement, b.water.agreement)
    np.testing.assert_allclose(a.vv_minus_vh_db, b.vv_minus_vh_db, atol=1e-3)


def test_water_seen_by_one_sensor_only():
    wet = scene()
    dry = scene(lake=None)
    optical_only = compare_optical_sar(**(wet | {"vv": dry["vv"], "vh": dry["vh"]}))
    assert optical_only.water.agreement[40, 40] == Agreement.OPTICAL_ONLY
    sar_only = compare_optical_sar(**(dry | {"vv": wet["vv"], "vh": wet["vh"]}))
    assert sar_only.water.agreement[40, 40] == Agreement.SAR_ONLY
    assert optical_only.water.iou == sar_only.water.iou == 0


def test_radar_still_reports_water_under_a_cloud():
    cloud = np.zeros((SIZE, SIZE), bool)
    cloud[:, :40] = True
    r = compare_optical_sar(**scene(), cloud_mask=cloud)
    assert r.water.agreement[40, 30] == Agreement.SAR_WITHOUT_OPTICAL
    assert r.water.agreement[40, 50] == Agreement.BOTH
    assert r.water.agreement[5, 5] == Agreement.NOT_COMPARED
    assert np.isnan(r.ndwi[40, 30])
    assert r.water.iou > 0.9  # the cloudy half does not count against either sensor


def test_optical_water_where_radar_is_missing():
    s = scene()
    s["vv"][:, :40] = 0  # border fill, not a real measurement
    r = compare_optical_sar(**s)
    assert r.water.agreement[40, 30] == Agreement.OPTICAL_WITHOUT_SAR
    assert not r.sar_water[:, :40].any()


def test_no_water_is_not_invented():
    r = compare_optical_sar(**scene(lake=None, looks=4.4))
    assert r.sar_threshold_source == "fixed"
    assert r.water.counts["both"] == r.water.counts["sar_only"] == 0
    assert r.water.iou is None


def test_otsu_is_used_only_inside_the_plausible_range():
    s = scene(looks=4.4)
    r = compare_optical_sar(**s)
    assert r.sar_threshold_source == "otsu"
    narrow = compare_optical_sar(**s, config=OpticalSarConfig(sar_otsu_range_db=(-50, -40)))
    assert (narrow.sar_threshold_source, narrow.sar_threshold_db) == ("fixed", -15)
    assert narrow.sar_otsu_db == r.sar_otsu_db


def test_small_specks_are_removed():
    s = scene()
    s["nir"][5:7, 5:7] = 100  # 4 water-like pixels, below the 16-pixel minimum
    assert not compare_optical_sar(**s).optical_water[5:7, 5:7].any()


def test_vh_is_optional():
    s = scene()
    del s["vh"]
    r = compare_optical_sar(**s)
    assert r.vv_minus_vh_db is None
    assert r.radar_vegetation_index is None
    assert r.sar_vegetation is None
    assert r.vegetation is None
    assert r.water.iou > 0.9


def test_radar_vegetation_map():
    """Plants are found; bare soil, buildings and water are not."""
    s = scene()
    soil, buildings = (slice(0, 15), slice(0, 80)), (slice(65, 80), slice(0, 80))
    s["vv"][soil], s["vh"][soil] = 0.063, 0.0063  # -12 dB, 10 dB above VH: index 0.36
    s["vv"][buildings], s["vh"][buildings] = 1.0, 0.25  # 0 dB, index 0.8 but far too bright
    r = compare_optical_sar(**s)
    assert r.sar_vegetation[40, 5]
    assert not r.sar_vegetation[5, 40]
    assert not r.sar_vegetation[75, 40]
    assert not r.sar_vegetation[40, 40]
    assert not (r.sar_vegetation & r.sar_water).any()
    assert r.vegetation.agreement[40, 5] == Agreement.BOTH
    assert r.vegetation.agreement[5, 40] == Agreement.OPTICAL_ONLY


def test_vegetation_is_not_compared_where_vh_is_missing():
    s = scene()
    s["vh"][:, :10] = np.nan
    r = compare_optical_sar(**s)
    assert r.vegetation.agreement[40, 5] == Agreement.OPTICAL_WITHOUT_SAR
    assert r.water.agreement[40, 5] == Agreement.NEITHER
    assert sum(r.vegetation.counts.values()) == SIZE * SIZE


def test_radar_vegetation_under_a_cloud():
    cloud = np.zeros((SIZE, SIZE), bool)
    cloud[:10] = True
    r = compare_optical_sar(**scene(), cloud_mask=cloud)
    assert r.vegetation.agreement[5, 5] == Agreement.SAR_WITHOUT_OPTICAL


def test_comparison_numbers_hand_computed():
    # 10 pixels: both 4, optical only 1, radar only 2, neither 3.
    optical = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], bool)
    sar = np.array([[1, 1, 1, 1, 0, 1, 1, 0, 0, 0]], bool)
    c = compare_maps(optical, sar, np.ones((1, 10), bool), np.ones((1, 10), bool))
    assert c.iou == pytest.approx(4 / 7)
    assert c.agreement_fraction == pytest.approx(0.7)
    # Chance: 0.5 * 0.6 + 0.5 * 0.4 = 0.5, so kappa = (0.7 - 0.5) / 0.5.
    assert c.kappa == pytest.approx(0.4)


def test_no_area_on_a_grid_in_degrees():
    r = compare_optical_sar(**scene(), transform=UTM["transform"], crs=CRS.from_epsg(4326))
    assert r.pixel_area_m2 is None


def test_inputs_are_not_modified():
    s = scene()
    before = {k: v.copy() for k, v in s.items()}
    compare_optical_sar(**s, cloud_mask=np.ones((SIZE, SIZE), bool) & (np.arange(SIZE) < 5))
    for k, v in s.items():
        np.testing.assert_array_equal(v, before[k])


def test_unusable_inputs_are_refused():
    s = scene()
    with pytest.raises(OpticalSarInputError, match="same grid"):
        compare_optical_sar(**(s | {"vv": s["vv"][:-1]}))
    with pytest.raises(OpticalSarInputError, match="limit"):
        compare_optical_sar(**s, config=OpticalSarConfig(max_pixels=100))
    with pytest.raises(OpticalSarInputError, match="usable data in both"):
        compare_optical_sar(**s, cloud_mask=np.ones((SIZE, SIZE), bool))
    with pytest.raises(OpticalSarInputError, match="not plausible"):
        compare_optical_sar(**(s | {"vv": s["vv"] * 1e5}))  # raw, uncalibrated values


def test_an_empty_vh_band_is_refused_with_a_message():
    s = scene()
    with pytest.raises(OpticalSarInputError, match="VH band"):
        compare_optical_sar(**(s | {"vh": np.zeros_like(s["vh"])}))


def test_aligned_files_in_different_map_zones(make_raster):
    """Through real files and align_pair, including pixels the radar does not cover."""
    s = scene()
    optical = make_raster(
        "o.tif", width=SIZE, height=SIZE, dtype="float32",
        data=np.stack([s["green"], s["red"], s["nir"]]),
    )  # fmt: skip
    radar = make_raster(
        "s.tif", width=SIZE, height=SIZE, count=2, dtype="float32",
        data=np.stack([s["vv"], s["vh"]]), nodata=-32768,
    )  # fmt: skip
    from rasterio.warp import calculate_default_transform, reproject

    with open_raster(str(optical)) as o, open_raster(str(radar)) as src, MemoryFile() as mem:
        crs = CRS.from_epsg(32643)
        grid, w, h = calculate_default_transform(src.crs, crs, SIZE, SIZE, *src.bounds)
        with mem.open(driver="GTiff", width=w, height=h, count=2, dtype="float32", crs=crs,
                      transform=grid, nodata=-32768) as other:  # fmt: skip
            for b in (1, 2):
                out = np.full((h, w), -32768, np.float32)
                reproject(src.read(b), out, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=grid, dst_crs=crs, dst_nodata=-32768)  # fmt: skip
                other.write(out, b)
        with mem.open() as other:
            pair = align_pair(o, other)
    r = compare_optical_sar(*pair.reference, *pair.other, transform=pair.transform, crs=pair.crs)
    assert r.water.iou > 0.85
    assert r.pixel_area_m2 == pytest.approx(100)


# --- Caveats and picture --------------------------------------------------------------------------------


def test_time_gap_caveat():
    assert time_gap_caveat("2026-01-01", "2026-01-01") is None
    assert "1 day apart" in time_gap_caveat("2026-01-01", "2026-01-02")
    # Below the validator's 30-day warning, but it must still be said.
    assert "29 days apart" in time_gap_caveat("2025-12-13", "2026-01-11")
    assert "29 days apart" in time_gap_caveat("2026-01-11", "2025-12-13")
    assert "unknown" in time_gap_caveat(None, "2026-01-11")


def test_caveats_follow_the_result():
    clean = compare_optical_sar(**scene(looks=4.4), cloud_mask=np.zeros((SIZE, SIZE), bool))
    text = " ".join(caveats(clean, "2026-01-01", "2026-01-01"))
    assert "smooth surface" in text
    assert "experimental" in text
    for absent in ("cloud mask", "fixed limit", "offset", "left out", "apart"):
        assert absent not in text

    s = scene(lake=None)
    for band in ("green", "red", "nir"):
        s[band] = s[band] + 1000  # the offset of newer Sentinel-2 products
    s["vv"][:10] = np.nan
    r = compare_optical_sar(**s)
    text = " ".join(caveats(r, "2025-12-13", "2026-01-11"))
    for present in ("cloud mask", "fixed limit", "offset", "left out", "29 days apart"):
        assert present in text


def test_render_agreement_colours():
    r = compare_optical_sar(**scene())
    with MemoryFile(render_agreement(scene()["nir"], r.water.agreement)) as mem, mem.open() as png:
        image = png.read()
    assert image.shape == (3, SIZE, SIZE)
    assert tuple(image[:, 40, 40]) == osar.AGREEMENT_COLOURS[Agreement.BOTH]
    assert len(set(image[:, 5, 5])) == 1  # land stays grey
