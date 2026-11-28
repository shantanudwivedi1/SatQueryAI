"""Classical change detection for two aligned optical images (M5.1). No AI model.

Pipeline (input: two arrays on the SAME grid, e.g. from geo.align.align_pair):
  1. valid mask      pixels finite (not nodata) in both images
  2. histogram match each band of the "after" image is mapped onto the "before"
                     image's value distribution, so global brightness/contrast
                     differences (season, sun angle, processing) are not "change"
  3. magnitude       change vector analysis: per band, |after - before| divided by
                     the band's robust range (2nd-98th percentile), then the
                     Euclidean length across bands -> one change value per pixel
  4. threshold       Otsu's method on the magnitudes, but never below a noise floor
                     (Otsu always splits values into two groups, even pure noise)
  5. clean up        rasterio.features.sieve removes changed (and unchanged) blobs
                     smaller than `min_region_px`
  6. regions         rasterio.features.shapes turns changed pixels into polygons;
                     area by the shoelace formula (no shapely needed)

Limits (documented, tested): anything that alters pixel values locally is
"change" to this method: clouds, shadows, crop cycles, misregistration at
sharp edges. It says WHERE pixels changed, not WHAT changed.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.features import shapes, sieve
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from satquery.geo.render import percentile_stretch


class ChangeInputError(ValueError):
    """The two inputs cannot be compared (shape mismatch, too large, too little valid data)."""


@dataclass(frozen=True)
class ChangeConfig:
    # Limits on the work done here (the caller has already loaded the arrays, so it
    # must crop/downsample large rasters BEFORE reading them; these checks only stop
    # this function from multiplying that memory).
    # Measured on the M1: a 4-band 2048 x 2048 pair peaks at ~0.9 GB process memory
    # and takes ~3.6 s (histogram matching dominates); memory grows with the band
    # count, hence the second limit on bands x pixels.
    max_pixels: int = 2048 * 2048
    max_values: int = 4 * 2048 * 2048  # bands x pixels per image (= the measured case)
    min_valid_pixels: int = 1024
    noise_floor: float = 0.10  # minimum magnitude (fraction of a band's range) counted as change
    min_region_px: int = 16  # blobs smaller than this are removed by the sieve
    otsu_bins: int = 256
    max_regions: int = 50  # regions returned (largest first); the total count is always reported


@dataclass
class ChangeRegion:
    pixels: int
    fraction_of_valid: float
    area_m2: float | None  # only when the grid is in a projected CRS (metres)
    bbox: tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y) in grid coordinates
    geometry: dict[str, Any]  # GeoJSON polygon in map coordinates (or pixel coordinates)


@dataclass
class ChangeResult:
    magnitude: np.ndarray  # (H, W) float32, NaN where invalid
    mask: np.ndarray  # (H, W) bool, final changed pixels
    valid: np.ndarray  # (H, W) bool
    threshold: float
    threshold_source: str  # "otsu" or "noise_floor"
    otsu_threshold: float | None
    changed_pixels: int
    valid_pixels: int
    changed_fraction: float
    region_count: int
    regions: list[ChangeRegion] = field(default_factory=list)


# --- Building blocks --------------------------------------------------------------


def match_histograms(source: np.ndarray, reference: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Map each band of `source` onto the value distribution of `reference` (valid pixels only)."""
    out = np.full(source.shape, np.nan, dtype=np.float32)
    for b in range(source.shape[0]):
        src = source[b][valid].astype(np.float64)
        ref = np.sort(reference[b][valid].astype(np.float64))
        _, inverse, counts = np.unique(src, return_inverse=True, return_counts=True)
        src_quantiles = np.cumsum(counts) / src.size
        ref_quantiles = np.arange(1, ref.size + 1) / ref.size
        out[b][valid] = np.interp(src_quantiles, ref_quantiles, ref)[inverse]
    return out


def change_magnitude(before: np.ndarray, after: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-pixel change: Euclidean length of range-normalised band differences."""
    total = np.zeros(before.shape[1:], dtype=np.float32)
    for b in range(before.shape[0]):
        ref = before[b][valid]
        lo, hi = np.percentile(ref, [2, 98])
        scale = float(hi - lo) or 1.0  # flat band: avoid division by zero
        diff = (after[b] - before[b]) / scale
        total += np.nan_to_num(diff, nan=0.0).astype(np.float32) ** 2
    magnitude = np.sqrt(total)
    magnitude[~valid] = np.nan
    return magnitude


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float | None:
    """Otsu's threshold: the cut that maximises the variance between the two groups."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    hi = float(np.percentile(values, 99.9))  # ignore extreme outliers when choosing bins
    if hi <= float(values.min()):
        return None  # all (nearly) equal: nothing to split
    hist, edges = np.histogram(np.clip(values, None, hi), bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    weight0 = np.cumsum(hist)
    weight1 = weight0[-1] - weight0
    sum0 = np.cumsum(hist * centers)
    mean0 = sum0 / np.maximum(weight0, 1)
    mean1 = (sum0[-1] - sum0) / np.maximum(weight1, 1)
    between = weight0 * weight1 * (mean0 - mean1) ** 2
    return float(edges[int(np.argmax(between)) + 1])


def _ring_area(ring: list) -> float:
    xs = np.array([p[0] for p in ring])
    ys = np.array([p[1] for p in ring])
    return 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def polygon_area(geometry: dict[str, Any]) -> float:
    """Area of a GeoJSON Polygon (exterior minus holes), shoelace formula."""
    rings = geometry["coordinates"]
    return _ring_area(rings[0]) - sum(_ring_area(r) for r in rings[1:])


# --- Main entry point -------------------------------------------------------------------


def _as_bands(array: np.ndarray) -> np.ndarray:
    return array[np.newaxis] if array.ndim == 2 else array


def detect_changes(
    before: np.ndarray,
    after: np.ndarray,
    transform: Affine | None = None,
    crs: CRS | None = None,
    config: ChangeConfig = ChangeConfig(),
) -> ChangeResult:
    """Find changed pixels and regions between two co-registered images.

    `before`/`after`: (bands, H, W) or (H, W) arrays on the same grid; NaN = no data.
    `transform`/`crs`: the grid's georeferencing (optional), used for region
    coordinates and areas in m².
    """
    before, after = _as_bands(np.asarray(before)), _as_bands(np.asarray(after))
    if before.shape != after.shape:
        raise ChangeInputError(
            f"Images must have the same shape; got {before.shape} and {after.shape}."
        )
    bands, height, width = before.shape
    if height * width > config.max_pixels:
        raise ChangeInputError(
            f"{width}×{height} px is above the {config.max_pixels:,}-pixel limit for change "
            "detection on this machine. Crop or downsample the images first."
        )
    if bands * height * width > config.max_values:
        raise ChangeInputError(
            f"{bands} bands × {width}×{height} px is above the {config.max_values:,}-value limit "
            "for change detection on this machine. Use fewer bands or a smaller area."
        )

    before = before.astype(np.float32, copy=False)
    after = after.astype(np.float32, copy=False)
    valid = np.isfinite(before).all(axis=0) & np.isfinite(after).all(axis=0)
    valid_pixels = int(valid.sum())
    if valid_pixels < config.min_valid_pixels:
        raise ChangeInputError(
            f"Only {valid_pixels} pixels have data in both images; at least "
            f"{config.min_valid_pixels} are needed."
        )

    matched = match_histograms(after, before, valid)
    magnitude = change_magnitude(before, matched, valid)

    otsu = otsu_threshold(magnitude[valid], config.otsu_bins)
    if otsu is not None and otsu >= config.noise_floor:
        threshold, source = otsu, "otsu"
    else:
        threshold, source = config.noise_floor, "noise_floor"

    raw = (magnitude > threshold) & valid
    grid = transform or Affine.identity()
    cleaned = sieve(raw.astype(np.uint8), size=config.min_region_px, connectivity=8)
    mask = cleaned.astype(bool) & valid
    changed_pixels = int(mask.sum())

    pixel_area = abs(grid.a * grid.e - grid.b * grid.d)
    # Areas are reported in m² only for projected grids in metres (not feet, not degrees).
    metres = crs is not None and crs.is_projected and crs.linear_units == "metre"
    regions: list[ChangeRegion] = []
    for geometry, value in shapes(mask.astype(np.uint8), mask=mask, connectivity=8, transform=grid):
        if value != 1:
            continue
        area = polygon_area(geometry)
        coords = np.array(geometry["coordinates"][0])
        pixels = round(area / pixel_area) if pixel_area else 0
        regions.append(
            ChangeRegion(
                pixels=pixels,
                fraction_of_valid=pixels / valid_pixels,
                area_m2=round(area, 1) if metres else None,
                bbox=(
                    float(coords[:, 0].min()),
                    float(coords[:, 1].min()),
                    float(coords[:, 0].max()),
                    float(coords[:, 1].max()),
                ),
                geometry=geometry,
            )
        )
    regions.sort(key=lambda r: r.pixels, reverse=True)

    return ChangeResult(
        magnitude=magnitude,
        mask=mask,
        valid=valid,
        threshold=float(threshold),
        threshold_source=source,
        otsu_threshold=otsu,
        changed_pixels=changed_pixels,
        valid_pixels=valid_pixels,
        changed_fraction=changed_pixels / valid_pixels,
        region_count=len(regions),
        regions=regions[: config.max_regions],
    )


# --- Visual evidence ------------------------------------------------------------------


def render_change_overlay(
    base: np.ndarray,
    mask: np.ndarray,
    rgb: tuple[int, int, int] = (1, 2, 3),
    alpha: float = 0.6,
) -> bytes:
    """PNG: the base image in grey, changed pixels tinted red. `rgb` = 1-based bands of `base`."""
    base = _as_bands(np.asarray(base, dtype=np.float32))
    bands = [min(i, base.shape[0]) - 1 for i in rgb]
    channels = [percentile_stretch(np.ma.masked_invalid(base[i])).astype(np.float32) for i in bands]
    grey = np.mean(channels, axis=0)
    out = np.stack([grey, grey, grey])
    red = np.array([255.0, 0.0, 0.0])[:, None]
    out[:, mask] = (1 - alpha) * out[:, mask] + alpha * red
    out = out.round().astype(np.uint8)
    with warnings.catch_warnings(), MemoryFile() as memfile:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # a PNG has no map coordinates
        with memfile.open(
            driver="PNG", width=out.shape[2], height=out.shape[1], count=3, dtype="uint8"
        ) as dst:
            dst.write(out)
        return memfile.read()
