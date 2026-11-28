"""Shared test helpers.

`make_raster` writes small synthetic rasters with exactly the properties a test
needs. These are test fixtures, not data: they only exercise our code paths.
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

# A spot near Hyderabad in UTM zone 44N (metres).
UTM44 = "EPSG:32644"
ORIGIN_X, ORIGIN_Y = 220_000.0, 1_930_000.0


def _write(
    path: Path,
    *,
    width: int = 64,
    height: int = 64,
    count: int = 3,
    dtype: str = "uint8",
    data: np.ndarray | None = None,
    crs: str | None = UTM44,
    origin: tuple[float, float] = (ORIGIN_X, ORIGIN_Y),
    pixel: float = 10.0,
    nodata: float | None = None,
    descriptions: list[str] | None = None,
    tags: dict[str, str] | None = None,
    driver: str = "GTiff",
) -> Path:
    if data is None:
        rng = np.random.default_rng(0)
        if np.issubdtype(np.dtype(dtype), np.floating):
            data = rng.uniform(0.001, 0.5, (count, height, width))
        else:
            hi = 255 if dtype == "uint8" else 4000
            data = rng.integers(1, hi, (count, height, width))
    data = data.astype(dtype)
    profile = {"driver": driver, "width": width, "height": height, "count": count, "dtype": dtype}
    if crs is not None:
        profile.update(crs=crs, transform=from_origin(origin[0], origin[1], pixel, pixel))
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if descriptions:
            for i, d in enumerate(descriptions, start=1):
                dst.set_band_description(i, d)
        if tags:
            dst.update_tags(**tags)
    return path


@pytest.fixture
def make_raster(tmp_path):
    """Call make_raster("name.tif", **options) to create a raster in a temp folder."""

    def factory(name: str, **kwargs) -> Path:
        return _write(tmp_path / name, **kwargs)

    return factory


@pytest.fixture
def make_file(tmp_path):
    """Call make_file("name.ext", b"bytes") to create an arbitrary file."""

    def factory(name: str, content: bytes) -> Path:
        path = tmp_path / name
        path.write_bytes(content)
        return path

    return factory
