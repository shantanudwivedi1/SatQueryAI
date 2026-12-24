"""Reading facts and quick statistics from a raster file.

A "raster" is a grid of pixels with one or more bands. A GeoTIFF also stores
where on Earth the grid sits: a CRS (coordinate reference system, e.g. UTM
zone 44N) and a transform (pixel row/col -> map x/y). PNG/JPEG have neither.
"""

import re
import warnings
from datetime import date

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning, RasterioIOError
from rasterio.io import DatasetReader
from rasterio.warp import transform_bounds

Box = tuple[float, float, float, float]  # (left, bottom, right, top)


def is_georeferenced(src: DatasetReader) -> bool:
    """True if the file says where it is on Earth (has a CRS and a real transform)."""
    return src.crs is not None and not src.transform.is_identity


def read_sample(src: DatasetReader, max_side: int = 1024) -> np.ma.MaskedArray:
    """Read all bands, downsampled so the longest side is <= max_side.

    Used for statistics (value range, nodata fraction) so huge files stay fast.
    Pixels marked as nodata (or outside the file's mask) come back masked, and so do
    NaN and infinite values, which many files use for "no data" without declaring it.
    """
    scale = max(src.width, src.height) / max_side
    if scale > 1:
        shape = (src.count, max(1, round(src.height / scale)), max(1, round(src.width / scale)))
        sample = src.read(masked=True, out_shape=shape)
    else:
        sample = src.read(masked=True)
    return np.ma.masked_invalid(sample, copy=False) if sample.dtype.kind == "f" else sample


def nodata_fraction(sample: np.ma.MaskedArray) -> float:
    """Share of pixels that are nodata in every band (0.0 to 1.0)."""
    mask = np.ma.getmaskarray(sample)
    return float(mask.all(axis=0).mean())


def pixel_size(src: DatasetReader) -> tuple[float, float]:
    return (abs(src.transform.a), abs(src.transform.e))


def bounds_in(src: DatasetReader, crs: CRS) -> Box:
    """The file's footprint box expressed in another CRS."""
    return tuple(transform_bounds(src.crs, crs, *src.bounds))  # type: ignore[return-value]


def box_iou(a: Box, b: Box) -> tuple[float, Box | None]:
    """Intersection-over-union of two boxes, plus the intersection box (None if disjoint)."""
    left, bottom = max(a[0], b[0]), max(a[1], b[1])
    right, top = min(a[2], b[2]), min(a[3], b[3])
    if right <= left or top <= bottom:
        return 0.0, None
    inter = (right - left) * (top - bottom)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter), (left, bottom, right, top)


def is_north_up(src: DatasetReader) -> bool:
    """True if rows run north to south and columns west to east (no rotation, no flip)."""
    t = src.transform
    return t.b == 0 and t.d == 0 and t.a > 0 and t.e < 0


_DATE_PATTERNS = [
    re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)"),  # 2025-12-13
    re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)"),  # 20251213
]
_DATE_TAGS = ("ACQUISITION_DATE", "DATETIME", "TIFFTAG_DATETIME", "datetime")


def _parse_date(text: str) -> str | None:
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            try:
                return date(int(match[1]), int(match[2]), int(match[3])).isoformat()
            except ValueError:
                continue  # e.g. "20259999" is not a date
    return None


def acquisition_date(src: DatasetReader, filename: str) -> tuple[str | None, str | None]:
    """Find the acquisition date: first in the file's tags, then in its filename.

    Returns (iso_date, source) where source is "tag", "filename" or None.
    """
    tags = src.tags()
    for key in _DATE_TAGS:
        if key in tags and (found := _parse_date(tags[key].replace(":", "-", 2))):
            return found, "tag"
    if found := _parse_date(filename):
        return found, "filename"
    return None, None


# Names used for red/green/blue bands in Sentinel-2 and common GeoTIFF exports.
_RGB_NAMES = {
    "red": {"b04", "b4", "red"},
    "green": {"b03", "b3", "green"},
    "blue": {"b02", "b2", "blue"},
}


def rgb_band_indexes(src: DatasetReader) -> tuple[tuple[int, int, int], bool]:
    """Which bands to show as red, green, blue (1-based), and whether that was a guess.

    Order of evidence: band descriptions (e.g. "B04"), then colour
    interpretation stored in the file, then simply bands 1-2-3 (a guess).
    """
    descriptions = [(d or "").strip().lower() for d in src.descriptions]
    found = {}
    for colour, names in _RGB_NAMES.items():
        for i, d in enumerate(descriptions, start=1):
            if d in names:
                found[colour] = i
    if len(found) == 3:
        return (found["red"], found["green"], found["blue"]), False

    interp = list(src.colorinterp)
    wanted = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
    if all(c in interp for c in wanted):
        return tuple(interp.index(c) + 1 for c in wanted), False  # type: ignore[return-value]

    if src.count >= 3:
        return (1, 2, 3), True
    return (1, 1, 1), True


# How each accepted format starts. GDAL recognises files by content, not by name, and also knows
# formats that only POINT to other files or web addresses (e.g. VRT). So the format is decided
# here: otherwise an uploaded "image.tif" could make the server read its own files.
_SIGNATURES = {
    b"II*\x00": "GTiff",
    b"MM\x00*": "GTiff",
    b"II+\x00": "GTiff",  # BigTIFF
    b"MM\x00+": "GTiff",
    b"\x89PNG": "PNG",
    b"\xff\xd8\xff": "JPEG",
}


def open_raster(path: str) -> DatasetReader:
    """Open a TIFF, PNG or JPEG read-only. Raises rasterio.errors.RasterioIOError for anything
    else, and for files that cannot be read.

    rasterio warns when a file has no map coordinates; we silence that because the
    validator reports it to the user as a proper check instead.
    """
    with open(path, "rb") as f:
        start = f.read(4)
    driver = next((d for sig, d in _SIGNATURES.items() if start.startswith(sig)), None)
    if driver is None:
        raise RasterioIOError("Not a TIFF, PNG or JPEG file.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(path, driver=driver)
