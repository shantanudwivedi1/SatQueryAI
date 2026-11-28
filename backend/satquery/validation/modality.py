"""Guess what kind of sensor produced an image (optical, multispectral, SAR).

These are rules of thumb, not certainty. The reason is always reported, and
the user can override the guess.
"""

import numpy as np
from rasterio.enums import ColorInterp
from rasterio.io import DatasetReader

from satquery.core.schemas import Modality
from satquery.geo.sar import looks_like_db

_SAR_BAND_NAMES = {"vv", "vh", "hh", "hv"}


def detect_modality(src: DatasetReader, sample: np.ma.MaskedArray) -> tuple[Modality, str]:
    descriptions = {(d or "").strip().lower() for d in src.descriptions}
    if descriptions & _SAR_BAND_NAMES:
        names = ", ".join(sorted(descriptions & _SAR_BAND_NAMES)).upper()
        return Modality.SAR, f"band names include radar polarisations ({names})"

    is_float = np.issubdtype(np.dtype(src.dtypes[0]), np.floating)
    values = sample.compressed()

    if is_float and src.count <= 2:
        return Modality.SAR, f"{src.count} floating-point band(s), typical of radar backscatter"
    if is_float and src.count == 3 and looks_like_db(values):
        return Modality.SAR, "3 floating-point bands with many negative (dB) values"

    if src.count >= 4:
        has_alpha = ColorInterp.alpha in src.colorinterp
        if src.dtypes[0] == "uint8" and has_alpha and src.count == 4:
            return Modality.OPTICAL_RGB, "8-bit red/green/blue plus a transparency band"
        return Modality.MULTISPECTRAL, f"{src.count} bands of {src.dtypes[0]}"
    if src.count == 3:
        return Modality.OPTICAL_RGB, "3 bands, treated as red/green/blue"

    return Modality.UNKNOWN, (
        f"{src.count} band(s) of {src.dtypes[0]}: could be panchromatic optical or radar"
    )
