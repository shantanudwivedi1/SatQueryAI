"""Turn any raster into a viewable 8-bit PNG preview.

Satellite data is rarely 0-255: Sentinel-2 reflectance is 0-10000, radar is
tiny floats or negative dB. A "percentile stretch" maps the 2nd percentile of
each band to 0 and the 98th to 255, so a few very bright or dark pixels do not
wash out the picture. The preview is for people to look at, not for models.
"""

import warnings

import numpy as np
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import DatasetReader, MemoryFile

from satquery.core.schemas import Modality
from satquery.geo.raster import read_sample, rgb_band_indexes
from satquery.geo.sar import looks_like_db, to_db


def percentile_stretch(band: np.ma.MaskedArray, low: float = 2, high: float = 98) -> np.ndarray:
    """Scale one band to 0-255 using its own percentiles. Masked pixels become 0."""
    values = band.compressed()
    values = values[np.isfinite(values)]
    out = np.zeros(band.shape, dtype=np.uint8)
    if values.size == 0:
        return out
    lo, hi = np.percentile(values, [low, high])
    if hi <= lo:  # constant band: show mid-grey instead of dividing by zero
        out[~np.ma.getmaskarray(band)] = 128
        return out
    scaled = (band.filled(lo).astype(np.float32) - lo) / (hi - lo)
    out[:] = (np.clip(scaled, 0, 1) * 255).round().astype(np.uint8)
    out[np.ma.getmaskarray(band)] = 0
    return out


def _sar_composite(sample: np.ma.MaskedArray) -> list[np.ndarray]:
    """1 band -> grey. 2 bands (VV, VH) -> R=VV, G=VH, B=VV-VH (a common radar colour scheme)."""
    data = sample.astype(np.float32)
    if not looks_like_db(data.compressed()):
        data = np.ma.masked_array(to_db(data.filled(0)), mask=np.ma.getmaskarray(sample))
    if data.shape[0] == 1:
        grey = percentile_stretch(data[0])
        return [grey, grey, grey]
    vv, vh = data[0], data[1]
    return [percentile_stretch(vv), percentile_stretch(vh), percentile_stretch(vv - vh)]


def render_preview(src: DatasetReader, modality: Modality, max_side: int = 768) -> bytes:
    """Return PNG bytes of a stretched RGB preview, longest side <= max_side."""
    sample = read_sample(src, max_side=max_side)
    if modality == Modality.SAR:
        channels = _sar_composite(sample)
    else:
        (r, g, b), _guessed = rgb_band_indexes(src)
        channels = [percentile_stretch(sample[i - 1]) for i in (r, g, b)]

    rgb = np.stack(channels)
    with warnings.catch_warnings(), MemoryFile() as memfile:
        # A preview PNG has no map coordinates by design; skip rasterio's warning.
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with memfile.open(
            driver="PNG", width=rgb.shape[2], height=rgb.shape[1], count=3, dtype="uint8"
        ) as dst:
            dst.write(rgb)
        return memfile.read()
