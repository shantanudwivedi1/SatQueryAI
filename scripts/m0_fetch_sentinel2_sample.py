"""M0 helper: fetch real Sentinel-2 crops to test the VLM on.

Not part of the application. It runs with a temporary rasterio install:

    uv run --python 3.12 --with rasterio --with pillow --with numpy --with requests \
        python scripts/m0_fetch_sentinel2_sample.py

What it does:
1. Asks the public Earth Search STAC API (Element84, AWS Open Data) for a
   low-cloud Sentinel-2 L2A scene over Hyderabad.
2. Reads small windows of the scene's true-colour (TCI) Cloud-Optimised GeoTIFF
   over HTTP, without downloading the whole ~100 MB file.
3. Saves each crop as PNG (for the VLM) plus a JSON file recording where it came from.

Data: Copernicus Sentinel-2 data, free and open (Copernicus data policy).
"""

import json
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
OUT_DIR = Path("data/samples/m0")

# Crop centres (lon, lat). 1024 px at 10 m = ~10 km across.
CROPS = {
    "hyderabad_city_lake": (78.4740, 17.4239),  # Hussain Sagar lake + dense city
    "hyderabad_periurban": (78.3000, 17.2400),  # urban edge / farmland, south-west
}
SIZE_PX = 1024


def find_scene(lon: float, lat: float) -> dict:
    # Search per crop: Hyderabad sits on the UTM zone 43/44 boundary, so
    # different crops can fall in different Sentinel-2 tiles.
    query = {
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "datetime": "2025-11-01T00:00:00Z/2026-03-31T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 2}},
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        "limit": 5,
    }
    r = requests.post(STAC_SEARCH, json=query, timeout=60)
    r.raise_for_status()
    features = r.json()["features"]
    if not features:
        raise SystemExit("No low-cloud scene found; widen the date range.")
    return features[0]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (lon, lat) in CROPS.items():
        if (OUT_DIR / f"{name}.png").exists():
            print("already have", name)
            continue
        scene = find_scene(lon, lat)
        href = scene["assets"]["visual"]["href"]  # TCI: 8-bit RGB, 10 m
        print(name, "scene:", scene["id"], "cloud%:", scene["properties"]["eo:cloud_cover"])
        with rasterio.open(href) as src:
            xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
            row, col = src.index(xs[0], ys[0])
            window = Window(col - SIZE_PX // 2, row - SIZE_PX // 2, SIZE_PX, SIZE_PX)
            rgb = src.read([1, 2, 3], window=window)  # shape (3, H, W), uint8
            if rgb.shape[1:] != (SIZE_PX, SIZE_PX) or (rgb == 0).all(axis=0).mean() > 0.05:
                print(f"skip {name}: crop falls outside the scene")
                continue
            png_path = OUT_DIR / f"{name}.png"
            Image.fromarray(np.moveaxis(rgb, 0, -1)).save(png_path)
            meta = {
                "file": png_path.name,
                "source": "Copernicus Sentinel-2 L2A, TCI (true colour) band, via AWS Earth Search",
                "scene_id": scene["id"],
                "datetime": scene["properties"]["datetime"],
                "cloud_cover_pct": scene["properties"]["eo:cloud_cover"],
                "asset_href": href,
                "crs": str(src.crs),
                "center_lonlat": [lon, lat],
                "window_px": [int(window.col_off), int(window.row_off), SIZE_PX, SIZE_PX],
                "gsd_m": 10,
                "license": "Copernicus Sentinel data, free and open",
            }
            (OUT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2))
            print("saved", png_path)


if __name__ == "__main__":
    main()
