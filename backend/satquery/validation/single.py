"""Validate one image file and describe it.

Each check adds an ok / warning / error entry with a message a user can act on.
Errors mean "cannot be used"; warnings mean "usable, but read this".
"""

import os
from pathlib import Path

import numpy as np
from rasterio.errors import RasterioError, RasterioIOError
from rasterio.io import DatasetReader
from rasterio.warp import transform_bounds

from satquery.core.schemas import Check, ImageInfo, ImageReport, Level, Modality
from satquery.geo.raster import (
    acquisition_date,
    is_georeferenced,
    nodata_fraction,
    open_raster,
    pixel_size,
    read_sample,
    rgb_band_indexes,
)
from satquery.validation.modality import detect_modality

# Limits (kept here so they are easy to find and change).
GEOTIFF_EXTENSIONS = {".tif", ".tiff"}
BENCHMARK_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_FILE_MB = 500
MAX_SIDE_PX = 20_000
LARGE_SIDE_PX = 4_096
MIN_SIDE_PX = 32
MAX_BANDS = 20
NODATA_WARN = 0.20
NODATA_ERROR = 0.99


def _check(name: str, level: Level, message: str) -> Check:
    return Check(name=name, level=level, message=message)


def check_file(path: str, filename: str, benchmark_mode: bool) -> list[Check]:
    """Checks that need no image decoding: extension and file size."""
    checks = []
    ext = Path(filename).suffix.lower()
    if ext in GEOTIFF_EXTENSIONS:
        checks.append(_check("format", Level.OK, "GeoTIFF/TIFF file."))
    elif ext in BENCHMARK_EXTENSIONS:
        if benchmark_mode:
            checks.append(
                _check(
                    "format",
                    Level.WARNING,
                    "PNG/JPEG accepted in benchmark mode. It has no map coordinates, "
                    "so there is no map view and no area in km².",
                )
            )
        else:
            checks.append(
                _check(
                    "format",
                    Level.ERROR,
                    "PNG/JPEG is only accepted in benchmark mode. Please upload a GeoTIFF.",
                )
            )
    else:
        checks.append(
            _check(
                "format",
                Level.ERROR,
                f"'{ext or 'no extension'}' is not supported. Use GeoTIFF (.tif) "
                "or, in benchmark mode, PNG/JPEG.",
            )
        )

    size_mb = os.path.getsize(path) / 1e6
    if size_mb == 0:
        checks.append(_check("file_size", Level.ERROR, "The file is empty."))
    elif size_mb > MAX_FILE_MB:
        checks.append(
            _check(
                "file_size",
                Level.ERROR,
                f"File is {size_mb:.0f} MB; the limit is {MAX_FILE_MB} MB.",
            )
        )
    return checks


class UnknownProjectionError(ValueError):
    """The file has a projection that cannot be placed on Earth."""


def _lonlat_bounds(src: DatasetReader) -> tuple[float, float, float, float]:
    try:
        return tuple(transform_bounds(src.crs, "EPSG:4326", *src.bounds))
    except Exception as exc:  # GDAL's own error classes are private to rasterio
        raise UnknownProjectionError(str(src.crs)) from exc


def describe(src: DatasetReader, filename: str) -> tuple[ImageInfo, list[Check], np.ma.MaskedArray]:
    """Read facts about an open raster and run the content checks."""
    checks: list[Check] = []
    georef = is_georeferenced(src)
    sample = read_sample(src)
    nd_fraction = nodata_fraction(sample)
    values = sample.compressed()
    values = values[np.isfinite(values)] if values.size else values
    acquired, acquired_source = acquisition_date(src, filename)

    info = ImageInfo(
        filename=filename,
        driver=src.driver,
        width=src.width,
        height=src.height,
        band_count=src.count,
        dtype=src.dtypes[0],
        band_descriptions=list(src.descriptions),
        crs=src.crs.to_string() if georef else None,
        pixel_size=pixel_size(src) if georef else None,
        bounds_wgs84=_lonlat_bounds(src) if georef else None,
        nodata=src.nodata,
        nodata_fraction=round(nd_fraction, 4),
        value_min=float(values.min()) if values.size else None,
        value_max=float(values.max()) if values.size else None,
        acquired=acquired,
        acquired_source=acquired_source,
    )

    # Size
    longest, shortest = max(src.width, src.height), min(src.width, src.height)
    if longest > MAX_SIDE_PX:
        checks.append(
            _check(
                "dimensions",
                Level.ERROR,
                f"{src.width}×{src.height} px is larger than the {MAX_SIDE_PX} px limit.",
            )
        )
    elif shortest < MIN_SIDE_PX:
        checks.append(
            _check(
                "dimensions",
                Level.ERROR,
                f"{src.width}×{src.height} px is too small to analyse (minimum {MIN_SIDE_PX} px).",
            )
        )
    elif longest > LARGE_SIDE_PX:
        checks.append(
            _check(
                "dimensions",
                Level.WARNING,
                f"{src.width}×{src.height} px is large; analysis will be slower.",
            )
        )
    else:
        checks.append(_check("dimensions", Level.OK, f"{src.width}×{src.height} px."))

    checks.append(_check("bands", Level.OK, f"{src.count} band(s) of {src.dtypes[0]}."))

    # Georeferencing
    if georef:
        px, py = info.pixel_size  # type: ignore[misc]
        unit = "m" if src.crs.is_projected else "°"
        checks.append(
            _check(
                "georeference",
                Level.OK,
                f"Map coordinates present ({info.crs}, pixel size {px:g}×{py:g} {unit}).",
            )
        )
    elif src.driver == "GTiff":
        checks.append(
            _check(
                "georeference",
                Level.WARNING,
                "This TIFF has no map coordinates. Pairs must then match exactly in size, "
                "and areas cannot be given in km².",
            )
        )

    # Nodata
    if nd_fraction >= NODATA_ERROR:
        checks.append(_check("nodata", Level.ERROR, "The image contains no valid pixels."))
    elif nd_fraction >= NODATA_WARN:
        checks.append(
            _check("nodata", Level.WARNING, f"{nd_fraction:.0%} of the image is empty (nodata).")
        )
    else:
        checks.append(_check("nodata", Level.OK, f"{nd_fraction:.1%} nodata."))

    # Empty or constant bands
    flat = []
    for i in range(src.count):
        band = sample[i].compressed()
        if band.size and float(band.min()) == float(band.max()):
            flat.append(f"{i + 1} (all {float(band.min()):g})")
    if flat:
        checks.append(
            _check(
                "band_values",
                Level.WARNING,
                f"Band(s) {', '.join(flat)} have a single constant value and carry no information.",
            )
        )

    return info, checks, sample


def _refused_before_reading(src: DatasetReader) -> Check | None:
    """Files whose pixels must not be read: too many bands would exhaust memory, and complex
    numbers (unprocessed radar) fit none of the later steps."""
    if src.count > MAX_BANDS:
        return _check(
            "bands", Level.ERROR, f"{src.count} bands; at most {MAX_BANDS} are supported."
        )
    if any("complex" in dtype for dtype in src.dtypes):
        return _check(
            "bands",
            Level.ERROR,
            "Complex-valued (SLC) radar data is not supported. Use a detected, calibrated "
            "product, e.g. Sentinel-1 GRD or RTC.",
        )
    return None


def _value_scale_message(info: ImageInfo) -> str | None:
    """Explain the numeric scale of optical data, which matters for models later."""
    if info.value_max is None:
        return None
    if info.dtype == "uint8":
        return "8-bit values (0–255), display-ready."
    if info.dtype == "uint16" and info.value_max > 255:
        return (
            f"Values up to {info.value_max:g}: looks like reflectance stored ×10000 "
            "(typical of Sentinel-2)."
        )
    if info.dtype.startswith("float") and info.value_max <= 1.5:
        return "Floating-point values 0–1: looks like reflectance."
    return None


def validate_image(
    path: str,
    filename: str,
    benchmark_mode: bool = False,
    modality_override: Modality | None = None,
) -> tuple[ImageReport, DatasetReader | None]:
    """Validate one file. Returns the report and the open dataset (caller closes it).

    The dataset is None when the file could not be opened.
    """
    checks = check_file(path, filename, benchmark_mode)
    # Stop early for unsupported file types and empty/oversized files. A PNG outside
    # benchmark mode is still opened, so the user also sees what is in it.
    ext = Path(filename).suffix.lower()
    unsupported = ext not in GEOTIFF_EXTENSIONS | BENCHMARK_EXTENSIONS
    bad_size = any(c.name == "file_size" and c.level == Level.ERROR for c in checks)
    if unsupported or bad_size:
        return ImageReport(checks=checks), None

    try:
        src = open_raster(path)
    except RasterioIOError:
        checks.append(
            _check(
                "readable",
                Level.ERROR,
                "The file could not be read. It may be corrupt or not an image.",
            )
        )
        return ImageReport(checks=checks), None

    if refused := _refused_before_reading(src):
        src.close()
        return ImageReport(checks=[*checks, refused]), None
    try:
        info, content_checks, sample = describe(src, filename)
    except RasterioError:  # the header is fine but the pixels are not (e.g. a cut-off upload)
        src.close()
        checks.append(
            _check(
                "readable",
                Level.ERROR,
                "The file opens, but its pixels could not be read. It may be incomplete or corrupt.",
            )
        )
        return ImageReport(checks=checks), None
    except UnknownProjectionError:
        src.close()
        checks.append(
            _check(
                "georeference",
                Level.ERROR,
                "The map projection could not be converted to longitude/latitude. Save the image "
                "in a standard (EPSG) projection.",
            )
        )
        return ImageReport(checks=checks), None
    checks.extend(content_checks)

    detected, reason = detect_modality(src, sample)
    if modality_override is not None:
        info.modality = modality_override
        info.modality_overridden = True
        info.modality_reason = f"set by user (automatic guess was {detected.value}: {reason})"
        checks.append(
            _check("modality", Level.OK, f"Modality: {modality_override.value} (set by user).")
        )
    else:
        info.modality, info.modality_reason = detected, reason
        if detected == Modality.UNKNOWN:
            checks.append(
                _check(
                    "modality",
                    Level.WARNING,
                    f"Could not tell what sensor this is ({reason}). Please specify the modality.",
                )
            )
        else:
            checks.append(_check("modality", Level.OK, f"Detected {detected.value}: {reason}."))

    if info.modality in (Modality.OPTICAL_RGB, Modality.MULTISPECTRAL):
        if message := _value_scale_message(info):
            checks.append(_check("value_scale", Level.OK, message))
        (r, g, b), guessed = rgb_band_indexes(src)
        if guessed and src.count > 3:
            checks.append(
                _check(
                    "band_order",
                    Level.WARNING,
                    f"Band names are missing, so bands {r}-{g}-{b} are assumed to be red-green-blue.",
                )
            )

    if info.acquired:
        checks.append(
            _check(
                "date",
                Level.OK,
                f"Acquired {info.acquired} (from the file's {info.acquired_source}).",
            )
        )

    return ImageReport(info=info, checks=checks), src
