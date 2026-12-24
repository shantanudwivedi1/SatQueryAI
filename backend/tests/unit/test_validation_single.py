"""Single-image validation: bad inputs give the right error or warning."""

import numpy as np
import rasterio

from satquery.core.schemas import Level, Modality
from satquery.validation.single import validate_image


def run(path, benchmark_mode=False, override=None):
    report, src = validate_image(str(path), path.name, benchmark_mode, override)
    if src is not None:
        src.close()
    return report


def level_of(report, check_name):
    levels = [c.level for c in report.checks if c.name == check_name]
    assert levels, f"no '{check_name}' check in {[c.name for c in report.checks]}"
    return levels[0]


# --- Good input -------------------------------------------------------------


def test_valid_rgb_geotiff_has_no_errors(make_raster):
    report = run(make_raster("rgb.tif"))
    assert not report.has_errors
    assert report.info.modality == Modality.OPTICAL_RGB
    assert report.info.crs == "EPSG:32644"
    assert report.info.pixel_size == (10.0, 10.0)
    lon_min, lat_min, lon_max, lat_max = report.info.bounds_wgs84
    assert 78 < lon_min < lon_max < 79 and 17 < lat_min < lat_max < 18  # near Hyderabad


def test_sentinel2_style_multispectral(make_raster):
    path = make_raster("s2.tif", count=4, dtype="uint16", descriptions=["B02", "B03", "B04", "B08"])
    report = run(path)
    assert report.info.modality == Modality.MULTISPECTRAL
    assert level_of(report, "value_scale") == Level.OK
    assert not any(c.name == "band_order" for c in report.checks)  # names were found


# --- Bad inputs ---------------------------------------------------------------


def test_unsupported_extension_is_rejected(make_file):
    report = run(make_file("notes.txt", b"hello"))
    assert level_of(report, "format") == Level.ERROR
    assert report.info is None


def test_empty_file_is_rejected(make_file):
    report = run(make_file("empty.tif", b""))
    assert level_of(report, "file_size") == Level.ERROR


def test_corrupt_tif_is_rejected(make_file):
    report = run(make_file("broken.tif", b"II*\x00" + b"\x13" * 500))
    assert level_of(report, "readable") == Level.ERROR


def test_png_rejected_outside_benchmark_mode(make_raster):
    path = make_raster("scene.png", driver="PNG", crs=None)
    report = run(path, benchmark_mode=False)
    assert level_of(report, "format") == Level.ERROR
    assert report.info is not None  # still described, so the user sees what it is


def test_png_accepted_with_warning_in_benchmark_mode(make_raster):
    path = make_raster("scene.png", driver="PNG", crs=None)
    report = run(path, benchmark_mode=True)
    assert not report.has_errors
    assert level_of(report, "format") == Level.WARNING
    assert report.info.crs is None


def test_tiny_image_is_rejected(make_raster):
    report = run(make_raster("tiny.tif", width=10, height=10))
    assert level_of(report, "dimensions") == Level.ERROR


def test_all_nodata_is_rejected(make_raster):
    data = np.zeros((3, 64, 64))
    report = run(make_raster("blank.tif", data=data, nodata=0))
    assert level_of(report, "nodata") == Level.ERROR


def test_mostly_nodata_warns(make_raster):
    data = np.full((3, 64, 64), 100)
    data[:, :, :40] = 0  # 62.5 % empty
    report = run(make_raster("edge.tif", data=data, nodata=0))
    assert level_of(report, "nodata") == Level.WARNING
    assert 0.6 < report.info.nodata_fraction < 0.65


def test_constant_band_warns(make_raster):
    data = np.random.default_rng(1).integers(1, 255, (3, 64, 64))
    data[2] = 7
    report = run(make_raster("flat.tif", data=data))
    assert level_of(report, "band_values") == Level.WARNING


def test_tiff_without_coordinates_warns(make_raster):
    report = run(make_raster("plain.tif", crs=None))
    assert level_of(report, "georeference") == Level.WARNING
    assert not report.has_errors


def test_single_band_uint8_is_unknown_modality(make_raster):
    report = run(make_raster("pan.tif", count=1))
    assert report.info.modality == Modality.UNKNOWN
    assert level_of(report, "modality") == Level.WARNING


def test_missing_band_names_on_4_band_image_warns_about_order(make_raster):
    report = run(make_raster("noname.tif", count=4, dtype="uint16"))
    assert level_of(report, "band_order") == Level.WARNING


# --- Modality detection and override ----------------------------------------


def test_two_float_bands_detected_as_sar(make_raster):
    report = run(make_raster("s1.tif", count=2, dtype="float32"))
    assert report.info.modality == Modality.SAR


def test_vv_vh_band_names_detected_as_sar(make_raster):
    report = run(make_raster("s1_named.tif", count=2, dtype="uint16", descriptions=["VV", "VH"]))
    assert report.info.modality == Modality.SAR
    assert "VH, VV" in report.info.modality_reason


def test_user_override_is_recorded(make_raster):
    report = run(make_raster("pan.tif", count=1), override=Modality.SAR)
    assert report.info.modality == Modality.SAR
    assert report.info.modality_overridden
    assert "unknown" in report.info.modality_reason  # the automatic guess is kept for the record


# --- Dates --------------------------------------------------------------------


def test_date_from_tag(make_raster):
    report = run(make_raster("a.tif", tags={"ACQUISITION_DATE": "2025-12-13"}))
    assert (report.info.acquired, report.info.acquired_source) == ("2025-12-13", "tag")


def test_date_from_filename(make_raster):
    report = run(make_raster("S2B_43QHV_20251213_L2A.tif"))
    assert (report.info.acquired, report.info.acquired_source) == ("2025-12-13", "filename")


def test_impossible_date_in_filename_is_ignored(make_raster):
    report = run(make_raster("scene_20259999.tif"))
    assert report.info.acquired is None


# --- Files that must be refused with a message, never a crash (release review) ---------------


def test_a_file_that_points_to_another_file_is_refused(make_raster, make_file):
    """A VRT is text naming other files. Named .tif, it must not make the server read them."""
    server_file = make_raster("server_only.tif", count=1)
    vrt = (
        '<VRTDataset rasterXSize="64" rasterYSize="64"><VRTRasterBand dataType="Byte" band="1">'
        f'<SimpleSource><SourceFilename relativeToVRT="0">{server_file}</SourceFilename>'
        "<SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>"
    )
    with rasterio.open(make_file("plain.vrt", vrt.encode())) as src:
        assert src.read().any()  # the attack file itself works; only our check stops it
    report = run(make_file("innocent.tif", vrt.encode()))
    assert level_of(report, "readable") == Level.ERROR
    assert report.info is None


def test_cut_off_tiff_is_reported(make_raster, make_file):
    whole = make_raster("whole.tif", width=512, height=512).read_bytes()
    report = run(make_file("half.tif", whole[: len(whole) // 2]))
    assert level_of(report, "readable") == Level.ERROR


def test_complex_radar_is_refused(make_raster):
    data = np.full((1, 64, 64), 1 + 1j)
    report = run(make_raster("slc.tif", count=1, dtype="complex64", data=data))
    assert any("SLC" in c.message and c.level == Level.ERROR for c in report.checks)


def test_too_many_bands_are_refused(make_raster):
    report = run(make_raster("many.tif", count=21))
    assert level_of(report, "bands") == Level.ERROR


def test_projection_without_a_place_on_earth_is_refused(make_raster):
    report = run(make_raster("local.tif", crs='LOCAL_CS["site grid",UNIT["metre",1]]'))
    assert level_of(report, "georeference") == Level.ERROR


def test_nan_counts_as_missing_even_when_not_declared(make_raster):
    data = np.full((3, 64, 64), np.nan)
    assert (
        level_of(run(make_raster("nan.tif", dtype="float32", data=data)), "nodata") == Level.ERROR
    )
    data[:, :, 32:] = 0.2
    report = run(make_raster("half_nan.tif", dtype="float32", data=data))
    assert report.info.nodata_fraction == 0.5
