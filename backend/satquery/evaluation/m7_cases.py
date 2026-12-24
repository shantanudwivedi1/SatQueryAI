"""Build the synthetic files described by backend/tests/data/m7_input_cases.jsonl (M7.2).

The recipe (defaults, lake position, values) is documented in backend/tests/data/README.md.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

ORIGIN = (220_000.0, 1_930_000.0)
UTM44 = "EPSG:32644"
LAKE = (30, 70)  # rows and columns, in 10 m pixels from the origin
# band -> (value on the lake, value on land)
OPTICAL = {"B02": (700, 600), "B03": (900, 800), "B04": (500, 750), "B08": (300, 3000)}
RADAR = {"VV": (0.01, 10**-0.8), "VH": (0.002, 0.04)}
RADAR |= {"HH": RADAR["VV"], "HV": RADAR["VH"]}


def _build(kind: str, o: dict, path: Path) -> Path:
    optical = kind == "optical"
    pixel, shift = o.get("pixel_m", 10), o.get("shift_px", 0)
    n = o.get("size", 100) * 10 // pixel
    k = pixel // 10
    lake = np.zeros((n, n), bool)
    if o.get("lake", True):
        lake[LAKE[0] // k : LAKE[1] // k,
             max(0, LAKE[0] - shift) // k : max(0, LAKE[1] - shift) // k] = True  # fmt: skip

    table = OPTICAL if optical else RADAR
    names = o.get("bands", ["B02", "B03", "B04", "B08"] if optical else ["VV", "VH"])
    dtype = o.get("dtype", "uint16" if optical else "float32")
    nodata = 0 if dtype != "float32" else -32768
    rng = np.random.default_rng(0 if optical else 1)
    bands = [np.where(lake, *table[name or list(table)[i]]) for i, name in enumerate(names)]
    if optical:
        data = np.stack([b * rng.normal(1, 0.05, lake.shape) for b in bands]) + o.get("offset", 0)
        if dtype == "uint8":
            data = data / 3000 * 200 + 1
    else:
        data = np.stack([b * rng.gamma(4.4, 1 / 4.4, lake.shape) for b in bands])
        data = data * o.get("scale", 1)
        if o.get("units") == "db":
            data = 10 * np.log10(data)
        if dtype == "uint16":
            data = data * 10_000 + 1
    if o.get("no_data") == "lake":
        data[:, 25:75, 25:75] = nodata
    elif o.get("no_data") == "almost all":
        data[:, 20:] = nodata
        data[:, :, 50:] = nodata

    profile = {"driver": "GTiff", "width": n, "height": n, "count": len(names), "dtype": dtype,
               "nodata": nodata}  # fmt: skip
    crs, x, y = o.get("crs", UTM44), ORIGIN[0] + 10 * shift, ORIGIN[1]
    if crs == "EPSG:4326":
        profile |= {"crs": crs, "transform": from_origin(78.4, 17.4, 1e-4, 1e-4)}
    elif crs:
        if crs != UTM44:
            (x,), (y,) = transform(CRS.from_string(UTM44), CRS.from_string(crs), [x], [y])
        profile |= {"crs": crs, "transform": from_origin(x, y, pixel, pixel)}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(dtype))
        for i, name in enumerate(names, 1):
            if name:
                dst.set_band_description(i, name)
        if day := o.get("date", "2026-01-01" if optical else "2026-01-05"):
            dst.update_tags(ACQUISITION_DATE=day)
    if o.get("damaged"):
        path.write_bytes(path.read_bytes()[:200])
    return path


def build_case(case: dict, folder: Path) -> list[Path]:
    """Write the case's two files; returns them in upload order. Names carry no date."""
    order = case.get("upload_order", ["optical", "sar"])
    return [_build(kind, case[kind], folder / f"{case['id']}_{kind}.tif") for kind in order]
