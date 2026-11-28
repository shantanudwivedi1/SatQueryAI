"""M1 helper: fetch small, real Sentinel-2 and Sentinel-1 GeoTIFFs for validation tests.

Not part of the application. Run from the repository root with the backend env:

    uv run --project backend python scripts/m1_fetch_real_samples.py

Each output is a 512x512-ish crop (10 m pixels, ~5 km) cut from a lon/lat box,
so crops of the same place from different scenes cover the same ground.
Only the needed window is read over HTTP (Cloud-Optimised GeoTIFFs).

Sources (both free, no account):
- Sentinel-2 L2A: AWS Earth Search STAC (Element84), bands blue/green/red/nir.
- Sentinel-1 RTC (VV/VH, linear gamma0): Microsoft Planetary Computer STAC,
  with a free anonymous SAS token.
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

OUT = Path("data/samples/m1")
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"

# ~5 km boxes (lon_min, lat_min, lon_max, lat_max)
HYD_LAKE = (78.4505, 17.4010, 78.4975, 17.4460)  # Hussain Sagar + city
PERIURBAN = (78.2765, 17.2185, 78.3235, 17.2635)  # urban edge / farmland, SW Hyderabad


def http_json(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def search(url: str, collection: str, box, datetime: str, extra: dict | None = None) -> list:
    lon0, lat0, lon1, lat1 = box
    centre = {"type": "Point", "coordinates": [(lon0 + lon1) / 2, (lat0 + lat1) / 2]}
    body = {"collections": [collection], "intersects": centre, "datetime": datetime, "limit": 20}
    body.update(extra or {})
    return http_json(url, body)["features"]


def crop(hrefs: list[str], box) -> tuple[np.ndarray, dict]:
    """Read the lon/lat box from each single-band COG; stack them into one array."""
    bands, profile = [], None
    for href in hrefs:
        with rasterio.open(href) as src:
            window = from_bounds(*transform_bounds("EPSG:4326", src.crs, *box), src.transform)
            window = window.round_offsets().round_lengths()
            bands.append(src.read(1, window=window))
            if profile is None:
                profile = {
                    "driver": "GTiff",
                    "crs": src.crs,
                    "transform": src.window_transform(window),
                    "width": int(window.width),
                    "height": int(window.height),
                    "dtype": src.dtypes[0],
                    "nodata": src.nodata,
                    "compress": "deflate",
                }
    return np.stack(bands), profile  # type: ignore[return-value]


def save(path: Path, data: np.ndarray, profile: dict, descriptions: list[str], tags: dict) -> None:
    profile = {**profile, "count": data.shape[0]}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        for i, d in enumerate(descriptions, start=1):
            dst.set_band_description(i, d)
        dst.update_tags(**tags)
    print(f"saved {path} {data.shape} {data.dtype}")


def fetch_s2(name: str, box, datetime: str) -> str:
    """Least-cloudy Sentinel-2 L2A scene in the date range that fully covers the box."""
    scenes = search(
        EARTH_SEARCH,
        "sentinel-2-l2a",
        box,
        datetime,
        {
            "query": {"eo:cloud_cover": {"lt": 5}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        },
    )
    for scene in scenes:
        hrefs = [scene["assets"][k]["href"] for k in ("blue", "green", "red", "nir")]
        data, profile = crop(hrefs, box)
        nodata = profile["nodata"] if profile["nodata"] is not None else 0
        if (data == nodata).all(axis=0).mean() > 0.01:
            continue  # box falls on the scene edge; try the next scene
        day = scene["properties"]["datetime"][:10]
        props = scene["properties"]
        tags = {
            "ACQUISITION_DATE": day,
            "SOURCE": "Copernicus Sentinel-2 L2A via AWS Earth Search (Element84)",
            "SCENE_ID": scene["id"],
            "CLOUD_COVER_PCT": str(props.get("eo:cloud_cover")),
            "PROCESSING_BASELINE": str(props.get("s2:processing_baseline")),
            "LICENSE": "Copernicus Sentinel data, free and open",
        }
        save(OUT / f"{name}_{day}.tif", data, profile, ["B02", "B03", "B04", "B08"], tags)
        return day
    raise SystemExit(f"No clean Sentinel-2 scene covers {name} in {datetime}")


def fetch_s1(name: str, box, datetime: str) -> str:
    collection = http_json(f"{PC_STAC}/collections/sentinel-1-rtc")
    token = http_json(PC_TOKEN)["token"]
    scenes = search(f"{PC_STAC}/search", "sentinel-1-rtc", box, datetime)
    for scene in scenes:
        hrefs = [f"{scene['assets'][k]['href']}?{token}" for k in ("vv", "vh")]
        data, profile = crop(hrefs, box)
        if (~np.isfinite(data) | (data == 0)).all(axis=0).mean() > 0.01:
            continue
        day = scene["properties"]["datetime"][:10]
        tags = {
            "ACQUISITION_DATE": day,
            "SOURCE": "Sentinel-1 RTC (gamma0, linear power) via Microsoft Planetary Computer",
            "SCENE_ID": scene["id"],
            "ORBIT_STATE": str(scene["properties"].get("sat:orbit_state")),
            "LICENSE": str(collection.get("license")),
        }
        save(OUT / f"{name}_{day}.tif", data, profile, ["VV", "VH"], tags)
        return day
    raise SystemExit(f"No Sentinel-1 RTC scene covers {name} in {datetime}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s2_day = fetch_s2("s2_hyd_lake", HYD_LAKE, "2025-11-15T00:00:00Z/2026-01-31T23:59:59Z")
    # Optical-SAR partner: radar within roughly two weeks of the optical date.
    y, m, d = (int(x) for x in s2_day.split("-"))
    s1_range = f"{s2_day}T00:00:00Z/{y + (m == 12)}-{(m % 12) + 1:02d}-{min(d, 28):02d}T23:59:59Z"
    fetch_s1("s1_hyd_lake", HYD_LAKE, s1_range)
    # Bi-temporal pair, same season (dry winter) six years apart.
    fetch_s2("s2_periurban", PERIURBAN, "2019-01-01T00:00:00Z/2019-03-31T23:59:59Z")
    fetch_s2("s2_periurban", PERIURBAN, "2025-12-01T00:00:00Z/2026-03-31T23:59:59Z")


if __name__ == "__main__":
    main()
