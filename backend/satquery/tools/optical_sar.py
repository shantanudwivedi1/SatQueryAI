"""Optical + radar comparison for one place (M7.1). No AI model, no training.

Input: bands already on the SAME grid (geo.align.align_pair), NaN = no data.

  optical   NDWI = (green - nir) / (green + nir)   > 0    -> water (McFeeters 1996)
            NDVI = (nir - red) / (nir + red)       > 0.3  -> vegetation (not where water)
  radar     Lee filter on linear power -> dB -> low VV    -> smooth surface, "water"
            radar vegetation index RVI = 4 VH / (VV + VH) > 0.5, not water and not very
            bright in VV                                  -> "vegetation" (EXPERIMENTAL)
  compare   water and vegetation separately, per pixel: both / only optical / only radar /
            neither, counted only where BOTH sensors have usable data; what one sensor sees
            where the other has no data is kept apart (e.g. radar under clouds)

The water and NDVI thresholds are common textbook values. The radar vegetation rule is our
own, reasoned from how radar scatters, not taken from a published product: plants scatter
inside the canopy (relatively strong VH), bare soil does not, and buildings reflect VV very
strongly. None of the thresholds is fitted to a scene or label.

Limits: radar "water" means "smooth surface": calm water, but also runways, wide roads, dry
flat soil and radar shadow. Wind-roughened or plant-covered water looks like land. NDWI > 0
can also flag some buildings and shadows. Radar "vegetation" also picks up rough or built-up
surfaces with strong VH. Agreement between the sensors is not accuracy.
"""

import warnings
from dataclasses import dataclass
from datetime import date
from enum import IntEnum

import numpy as np
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.features import sieve
from rasterio.io import MemoryFile
from rasterio.transform import Affine

from satquery.geo.render import percentile_stretch
from satquery.geo.sar import looks_like_db, to_db
from satquery.tools.change import otsu_threshold


class OpticalSarInputError(ValueError):
    """The inputs cannot be compared (shape, size, too little data, uncalibrated radar)."""


@dataclass(frozen=True)
class OpticalSarConfig:
    max_pixels: int = 2048 * 2048  # same limit as change detection on the 8 GB M1
    min_valid_pixels: int = 1024  # usable in both sensors
    ndwi_water: float = 0.0
    ndvi_vegetation: float = 0.3
    lee_window: int = 7
    looks: float = 4.4  # equivalent number of looks assumed for Sentinel-1 IW GRDH
    # Otsu always finds a split, even with no water in view, so it is trusted only when it
    # falls where open water usually ends in VV. Otherwise the fixed value is used.
    sar_otsu_range_db: tuple[float, float] = (-20.0, -13.0)
    sar_water_fallback_db: float = -15.0
    rvi_vegetation: float = 0.5  # middle of the index's nominal 0 (bare) to 1 (dense) range
    sar_building_db: float = -5.0  # VV above this is taken as buildings, not plants
    min_region_px: int = 16  # smaller blobs (and holes) are removed from both water maps


class Agreement(IntEnum):
    """What the two sensors say about one class (water, or vegetation) at a pixel."""

    NOT_COMPARED = 0  # at least one sensor has no data, and the other does not see the class
    BOTH = 1
    OPTICAL_ONLY = 2
    SAR_ONLY = 3
    NEITHER = 4
    SAR_WITHOUT_OPTICAL = 5  # radar sees it where the optical image has no usable data
    OPTICAL_WITHOUT_SAR = 6


@dataclass
class Comparison:
    agreement: np.ndarray  # (H, W) uint8, values of Agreement
    counts: dict[str, int]  # pixels per Agreement name
    iou: float | None  # both / (both + either one alone); None if neither sees the class
    agreement_fraction: float  # (both + neither) / compared pixels
    kappa: float | None  # agreement beyond chance: 0 = chance, 1 = perfect; None if undefined


@dataclass
class OpticalSarResult:
    # Maps, all (H, W). Float maps are NaN where that sensor has no usable data.
    ndwi: np.ndarray
    ndvi: np.ndarray
    vv_db: np.ndarray  # after the Lee filter
    vv_minus_vh_db: np.ndarray | None  # None without VH
    radar_vegetation_index: np.ndarray | None  # 4 VH / (VV + VH), linear power
    optical_valid: np.ndarray
    sar_valid: np.ndarray
    optical_water: np.ndarray
    optical_vegetation: np.ndarray
    sar_water: np.ndarray
    sar_vegetation: np.ndarray | None  # experimental; None without VH
    water: Comparison
    vegetation: Comparison | None  # None without VH
    # Numbers
    sar_threshold_db: float
    sar_threshold_source: str  # "otsu" or "fixed"
    sar_otsu_db: float | None  # what Otsu proposed, even when it was not used
    common_pixels: int
    pixel_area_m2: float | None  # only on a grid in metres
    optical_offset_suspected: bool
    cloud_mask_used: bool


# --- Building blocks ---------------------------------------------------------------------------


def normalised_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b); NaN where a or b is missing or their sum is not positive."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    total = a + b
    out = np.full(a.shape, np.nan, np.float32)
    ok = np.isfinite(total) & (total > 0)
    out[ok] = (a[ok] - b[ok]) / total[ok]
    return out


def _window_sum(values: np.ndarray, size: int) -> np.ndarray:
    """Sum over a size x size window, zeros outside the image.

    Plain shifted additions, not running totals: radar power spans six orders of magnitude,
    and running totals would lose the tiny variance of water next to bright buildings.
    """
    half = size // 2
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (half, half)
        padded, n = np.pad(values, pad), values.shape[axis]
        values = np.zeros_like(values)
        for shift in range(size):
            values += np.take(padded, range(shift, shift + n), axis=axis)
    return values


def lee_filter(power: np.ndarray, window: int = 7, looks: float = 4.4) -> np.ndarray:
    """Lee (1980) speckle filter on LINEAR power. NaN pixels are ignored and stay NaN.

    Speckle multiplies the signal, with relative variance 1 / looks. Where the window varies
    no more than speckle would, the pixel becomes the window mean; where it varies much more
    (an edge, a building), the pixel keeps most of its own value.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError("The window must be an odd number of at least 3.")
    if looks <= 0:
        raise ValueError("The number of looks must be positive.")
    valid = np.isfinite(power)
    x = np.where(valid, power, 0.0).astype(np.float64)
    n = np.maximum(_window_sum(valid.astype(np.float64), window), 1)
    mean = _window_sum(x, window) / n
    variance = np.maximum(_window_sum(x * x, window) / n - mean**2, 0)
    noise = 1.0 / looks
    signal = np.maximum(variance - mean**2 * noise, 0) / (1 + noise)
    weight = np.divide(signal, variance, out=np.zeros_like(signal), where=variance > 0)
    out = (mean + weight * (x - mean)).astype(np.float32)
    out[~valid] = np.nan
    return out


def sar_water_threshold(
    vv_db: np.ndarray, config: OpticalSarConfig
) -> tuple[float, str, float | None]:
    """(threshold in dB, "otsu" or "fixed", Otsu's own proposal)."""
    otsu = otsu_threshold(vv_db[np.isfinite(vv_db)])
    low, high = config.sar_otsu_range_db
    if otsu is not None and low <= otsu <= high:
        return otsu, "otsu", otsu
    return config.sar_water_fallback_db, "fixed", otsu


def _clean(mask: np.ndarray, valid: np.ndarray, min_px: int) -> np.ndarray:
    return sieve(mask.astype(np.uint8), size=min_px, connectivity=8).astype(bool) & valid


def compare_maps(
    optical: np.ndarray, sar: np.ndarray, optical_valid: np.ndarray, sar_valid: np.ndarray
) -> Comparison:
    """Compare one class as mapped by each sensor. The maps are False where not valid."""
    common = optical_valid & sar_valid
    agreement = np.zeros(optical.shape, np.uint8)
    for code, where in {
        Agreement.BOTH: common & optical & sar,
        Agreement.OPTICAL_ONLY: common & optical & ~sar,
        Agreement.SAR_ONLY: common & ~optical & sar,
        Agreement.NEITHER: common & ~optical & ~sar,
        Agreement.SAR_WITHOUT_OPTICAL: ~optical_valid & sar,
        Agreement.OPTICAL_WITHOUT_SAR: ~sar_valid & optical,
    }.items():
        agreement[where] = code
    counts = {a.name.lower(): int((agreement == a).sum()) for a in Agreement}
    both, neither = counts["both"], counts["neither"]
    n = int(common.sum())
    observed = (both + neither) / n
    p, q = (both + counts["optical_only"]) / n, (both + counts["sar_only"]) / n
    chance = p * q + (1 - p) * (1 - q)
    return Comparison(
        agreement=agreement,
        counts=counts,
        iou=both / (n - neither) if n > neither else None,
        agreement_fraction=observed,
        kappa=(observed - chance) / (1 - chance) if chance < 1 else None,
    )


def _to_power(band: np.ndarray, is_db: bool) -> np.ndarray:
    """Linear power, NaN where missing. Zero or negative power is border fill, not signal."""
    band = band.astype(np.float32)
    power = 10 ** (band / 10) if is_db else band
    return np.where(np.isfinite(power) & (power > 0), power, np.nan).astype(np.float32)


# --- Main entry point ----------------------------------------------------------------------------


def compare_optical_sar(
    green: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    vv: np.ndarray,
    vh: np.ndarray | None = None,
    *,
    cloud_mask: np.ndarray | None = None,
    transform: Affine | None = None,
    crs: CRS | None = None,
    config: OpticalSarConfig = OpticalSarConfig(),
) -> OpticalSarResult:
    """Map water and vegetation per sensor and compare the maps pixel by pixel.

    green/red/nir: reflectance in any common scale (the ratios cancel it), WITHOUT an additive
    offset. vv/vh: calibrated backscatter, linear or dB. cloud_mask: True = optical unusable.
    """
    bands = {"green": green, "red": red, "nir": nir, "VV": vv, "VH": vh, "cloud mask": cloud_mask}
    shapes = {k: np.asarray(v).shape for k, v in bands.items() if v is not None}
    if len(set(shapes.values())) > 1 or len(shapes["green"]) != 2:
        raise OpticalSarInputError(f"All bands must be 2-D and on the same grid; got {shapes}.")
    if np.asarray(green).size > config.max_pixels:
        raise OpticalSarInputError(
            f"The images are above the {config.max_pixels:,}-pixel limit on this machine. "
            "Crop or downsample them first."
        )

    # Optical
    ndwi, ndvi = normalised_difference(green, nir), normalised_difference(nir, red)
    optical_valid = np.isfinite(ndwi) & np.isfinite(ndvi)
    if cloud_mask is not None:
        optical_valid &= ~np.asarray(cloud_mask, dtype=bool)
    ndwi[~optical_valid] = np.nan
    ndvi[~optical_valid] = np.nan

    # Radar. One unit decision for both bands: VH is always the darker one.
    is_db = looks_like_db(np.asarray(vv, dtype=np.float32))
    vv_power = _to_power(np.asarray(vv), is_db)
    vh_power = _to_power(np.asarray(vh), is_db) if vh is not None else None
    sar_valid = np.isfinite(vv_power)

    common = optical_valid & sar_valid
    common_pixels = int(common.sum())
    if common_pixels < config.min_valid_pixels:
        raise OpticalSarInputError(
            f"Only {common_pixels} pixels have usable data in both images; at least "
            f"{config.min_valid_pixels} are needed."
        )
    if vh_power is not None:
        usable_vh = int((common & np.isfinite(vh_power)).sum())
        if usable_vh < config.min_valid_pixels:
            raise OpticalSarInputError(
                f"The radar image's VH band has only {usable_vh} usable pixels in the compared area; "
                f"at least {config.min_valid_pixels} are needed. Remove the band or use another file."
            )
    middle = float(np.median(to_db(vv_power[sar_valid])))
    if not -35 <= middle <= 10:
        raise OpticalSarInputError(
            f"The radar image has a median VV of {middle:.0f} dB, which is not plausible for "
            "calibrated backscatter (sigma0 or gamma0). Raw pixel values cannot be used."
        )

    vv_smooth = lee_filter(vv_power, config.lee_window, config.looks)
    vv_db = np.where(sar_valid, to_db(vv_smooth), np.nan).astype(np.float32)
    ratio = rvi = None
    if vh_power is not None:
        vh_smooth = lee_filter(vh_power, config.lee_window, config.looks)
        vh_db = np.where(np.isfinite(vh_smooth), to_db(vh_smooth), np.nan)
        ratio = (vv_db - vh_db).astype(np.float32)
        rvi = (4 * vh_smooth / (vv_smooth + vh_smooth)).astype(np.float32)

    threshold, source, otsu = sar_water_threshold(vv_db, config)
    size = config.min_region_px
    # Comparisons with NaN are False, so pixels without data are never "water".
    optical_water = _clean(ndwi > config.ndwi_water, optical_valid, size)
    sar_water = _clean(vv_db < threshold, sar_valid, size)
    vegetation = (ndvi > config.ndvi_vegetation) & ~optical_water

    sar_vegetation = None
    if rvi is not None:
        sar_vegetation = (
            (rvi > config.rvi_vegetation) & (vv_db < config.sar_building_db) & ~sar_water
        )

    grid = transform or Affine.identity()
    metres = crs is not None and crs.is_projected and crs.linear_units == "metre"
    # Sentinel-2 products since 2022 store reflectance + 1000. If that was not removed,
    # (almost) every value is at least 1000 and both indices are pulled towards zero.
    low = [np.percentile(np.asarray(b)[optical_valid], 1) for b in (green, red, nir)]

    return OpticalSarResult(
        ndwi=ndwi,
        ndvi=ndvi,
        vv_db=vv_db,
        vv_minus_vh_db=ratio,
        radar_vegetation_index=rvi,
        optical_valid=optical_valid,
        sar_valid=sar_valid,
        optical_water=optical_water,
        optical_vegetation=vegetation,
        sar_water=sar_water,
        sar_vegetation=sar_vegetation,
        water=compare_maps(optical_water, sar_water, optical_valid, sar_valid),
        vegetation=None
        if sar_vegetation is None
        else compare_maps(vegetation, sar_vegetation, optical_valid, sar_valid & np.isfinite(rvi)),
        sar_threshold_db=float(threshold),
        sar_threshold_source=source,
        sar_otsu_db=otsu,
        common_pixels=common_pixels,
        pixel_area_m2=abs(grid.a * grid.e - grid.b * grid.d) if metres else None,
        optical_offset_suspected=min(low) >= 1000,
        cloud_mask_used=cloud_mask is not None,
    )


# --- Caveats -------------------------------------------------------------------------------------


def time_gap_caveat(optical_date: str | None, sar_date: str | None) -> str | None:
    """Plain-language warning about the dates (ISO strings). None only for the same day."""
    if not optical_date or not sar_date:
        return (
            "At least one acquisition date is unknown, so differences between the two maps may "
            "be real changes on the ground."
        )
    days = abs((date.fromisoformat(sar_date) - date.fromisoformat(optical_date)).days)
    if days == 0:
        return None
    return (
        f"The optical image ({optical_date}) and the radar image ({sar_date}) are {days} "
        f"day{'s' if days > 1 else ''} apart. Water level, plants and fields can change in that "
        "time, so a disagreement does not show that one sensor is wrong."
    )


def caveat_items(
    result: OpticalSarResult, optical_date: str | None, sar_date: str | None
) -> list[tuple[str, str]]:
    """(name, text) of every caveat that applies to this result."""
    gap = time_gap_caveat(optical_date, sar_date)
    missing = 1 - result.common_pixels / result.ndwi.size
    items = [
        ("date_gap" if optical_date and sar_date else "dates_unknown", gap, gap is not None),
        (
            "smooth_surface",
            (
                "Radar 'water' means a smooth surface: runways, wide roads, flat bare soil and radar "
                "shadow can look the same. Rough or plant-covered water can be missed."
            ),
            True,
        ),
        (
            "radar_vegetation_experimental",
            (
                "The radar vegetation map is experimental: its limits are not calibrated on labelled "
                "data, and it can confuse plants with built-up or rough ground. Prefer the optical "
                "vegetation map where the optical image is clear."
            ),
            result.sar_vegetation is not None,
        ),
        (
            "no_cloud_mask",
            (
                "No cloud mask was given, so clouds and their shadows in the optical image are not "
                "excluded."
            ),
            not result.cloud_mask_used,
        ),
        (
            "fixed_threshold",
            (
                f"The radar values did not split clearly into water and land, so a fixed limit of "
                f"{result.sar_threshold_db:g} dB was used."
            ),
            result.sar_threshold_source == "fixed",
        ),
        (
            "offset_suspected",
            (
                "The optical values may still contain Sentinel-2's +1000 offset, which would make the "
                "water and vegetation maps wrong. Remove the offset first."
            ),
            result.optical_offset_suspected,
        ),
        (
            "missing_data",
            (
                f"{missing:.1%} of the area has no usable data in at least one image and is left out "
                "of the comparison."
            ),
            missing > 0.001,
        ),
    ]
    return [(name, text) for name, text, applies in items if applies]


def caveats(result: OpticalSarResult, optical_date: str | None, sar_date: str | None) -> list[str]:
    return [text for _, text in caveat_items(result, optical_date, sar_date)]


# --- Visual evidence --------------------------------------------------------------------------------

# Colour-blind-safe colours (Okabe-Ito).
AGREEMENT_COLOURS = {
    Agreement.BOTH: (0, 114, 178),  # blue
    Agreement.OPTICAL_ONLY: (230, 159, 0),  # orange
    Agreement.SAR_ONLY: (204, 121, 167),  # pink
    Agreement.SAR_WITHOUT_OPTICAL: (86, 180, 233),  # light blue
    Agreement.OPTICAL_WITHOUT_SAR: (240, 228, 66),  # yellow
}


def render_agreement(base: np.ndarray, agreement: np.ndarray) -> bytes:
    """PNG: `base` (one band) in grey, pixels of the class coloured by which sensor saw it."""
    grey = percentile_stretch(np.ma.masked_invalid(base))
    out = np.stack([grey, grey, grey])
    for code, colour in AGREEMENT_COLOURS.items():
        out[:, agreement == code] = np.array(colour, np.uint8)[:, None]
    with warnings.catch_warnings(), MemoryFile() as memfile:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # a PNG has no map coordinates
        with memfile.open(
            driver="PNG", width=out.shape[2], height=out.shape[1], count=3, dtype="uint8"
        ) as dst:
            dst.write(out)
        return memfile.read()
