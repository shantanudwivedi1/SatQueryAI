"""Put two rasters on the same pixel grid so pixel (row, col) means the same ground spot.

Change detection (M5) and optical-SAR fusion (M7) compare images pixel by pixel.
That only makes sense if both are on one grid: same CRS, same pixel size,
same extent. This module crops both to their overlap and resamples the second
image onto the first image's grid.
"""

from dataclasses import dataclass

import numpy as np
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import DatasetReader
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.windows import from_bounds

from satquery.geo.raster import bounds_in, box_iou, is_georeferenced, is_north_up


@dataclass
class AlignedPair:
    reference: np.ndarray  # (bands, H, W) float32, NaN where there is no data
    other: np.ndarray  # (bands, H, W) float32, resampled onto the reference grid
    transform: Affine  # pixel -> map coordinates of the shared grid
    crs: CRS | None


class AlignmentError(ValueError):
    pass


def _as_float_with_nan(data: np.ma.MaskedArray) -> np.ndarray:
    return data.astype(np.float32).filled(np.nan)


def align_pair(
    reference: DatasetReader,
    other: DatasetReader,
    resampling: Resampling = Resampling.bilinear,
) -> AlignedPair:
    """Crop to the overlap and resample `other` onto `reference`'s grid.

    Bilinear resampling suits continuous values (reflectance, backscatter).
    Non-georeferenced pairs (benchmark PNGs) are returned as-is if their shapes match.
    """
    if not is_georeferenced(reference) and not is_georeferenced(other):
        if (reference.height, reference.width) != (other.height, other.width):
            raise AlignmentError("Images have no map coordinates and different sizes.")
        return AlignedPair(
            _as_float_with_nan(reference.read(masked=True)),
            _as_float_with_nan(other.read(masked=True)),
            reference.transform,
            None,
        )
    if not (is_georeferenced(reference) and is_georeferenced(other)):
        raise AlignmentError("Only one of the two images has map coordinates.")

    if not (is_north_up(reference) and is_north_up(other)):
        raise AlignmentError("Rotated or flipped images cannot be aligned; export them north-up.")

    _, overlap = box_iou(tuple(reference.bounds), bounds_in(other, reference.crs))
    if overlap is None:
        raise AlignmentError("The images do not overlap.")

    window = from_bounds(*overlap, transform=reference.transform).round_offsets().round_lengths()
    if window.width < 1 or window.height < 1:
        raise AlignmentError("The overlap is smaller than one pixel.")

    ref_data = _as_float_with_nan(reference.read(window=window, masked=True))
    grid = reference.window_transform(window)

    other_data = np.full((other.count, ref_data.shape[1], ref_data.shape[2]), np.nan, np.float32)
    for band in range(other.count):
        reproject(
            source=_as_float_with_nan(other.read(band + 1, masked=True)),
            destination=other_data[band],
            src_transform=other.transform,
            src_crs=other.crs,
            src_nodata=np.nan,
            dst_transform=grid,
            dst_crs=reference.crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return AlignedPair(ref_data, other_data, grid, reference.crs)
