"""Turn a validated input file into the image bytes the VLM receives.

- 8-bit 3-band PNG/JPEG (benchmark images) are sent unchanged: a contrast
  stretch would alter the very pixels a benchmark is scored on.
- Everything else (GeoTIFFs, 16-bit, multispectral) is rendered to an 8-bit
  true-colour PNG with geo.render (the same path the M2 smoke test used).
"""

from pathlib import Path

from satquery.core.schemas import ImageInfo
from satquery.geo.raster import open_raster
from satquery.geo.render import render_preview


def prepare_vlm_image(path: str, info: ImageInfo, max_side: int) -> tuple[bytes, str]:
    """Return (image bytes, how they were made) for the trace."""
    if info.driver in {"PNG", "JPEG"} and info.dtype == "uint8" and info.band_count == 3:
        return Path(path).read_bytes(), "original file (8-bit RGB)"
    with open_raster(path) as src:
        return (
            render_preview(src, info.modality, max_side=max_side),
            f"rendered to 8-bit true colour, longest side <= {max_side} px",
        )
