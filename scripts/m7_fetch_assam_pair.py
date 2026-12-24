"""M7.4: fetch the second optical + radar pair (Assam, India, 2016-08-12), about 5 MB.

    PYTHONPATH=backend uv run --project backend python scripts/m7_fetch_assam_pair.py

Place and date come from the first Indian scene in the official Sen1Floods11 test list
(India_900498); nothing of that dataset is downloaded. The images themselves come from
Microsoft Planetary Computer (free, no account):
- Sentinel-2 L2A: Copernicus Sentinel data, free and open
- Sentinel-1 RTC (gamma0): CC-BY-4.0
Writes data/samples/m7/{s2,s1}_assam_2016-08-12.tif and the cloud layer scl_... (not committed).
"""

import rasterio
from m1_fetch_real_samples import PC_STAC, crop, http_json

from satquery.core.config import REPO_ROOT

OUT = REPO_ROOT / "data" / "samples" / "m7"
BOX = (93.73524731, 26.72236442, 93.78124105, 26.76835816)  # lon/lat of India_900498
DAY = "2016-08-12"
S2 = "S2A_MSIL2A_20160812T041552_R090_T46REQ_20210212T132947"
S1 = "S1A_IW_GRDH_1SDV_20160812T234622_20160812T234651_012574_013B43_rtc"


def fetch(collection: str, scene: str, assets: list[str], name: str, tags: dict) -> None:
    token = http_json(PC_STAC.replace("/stac/v1", f"/sas/v1/token/{collection}"))["token"]
    item = http_json(f"{PC_STAC}/collections/{collection}/items/{scene}")
    hrefs = [f"{item['assets'][a]['href']}?{token}" for a in assets]
    data, profile = crop(hrefs, BOX)
    path = OUT / f"{name}_assam_{DAY}.tif"
    with rasterio.open(path, "w", **profile, count=len(assets)) as dst:
        dst.write(data)
        for i, band in enumerate(assets, start=1):
            dst.set_band_description(i, band.upper())
        dst.update_tags(
            ACQUISITION_DATE=item["properties"]["datetime"][:10],
            SCENE_ID=scene,
            SOURCE=f"{collection} via Microsoft Planetary Computer",
            **tags,
        )
    print(f"saved {path} {data.shape} {data.dtype} {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copernicus = {"LICENSE": "Copernicus Sentinel data, free and open"}
    fetch("sentinel-2-l2a", S2, ["B02", "B03", "B04", "B08"], "s2", copernicus)
    fetch("sentinel-2-l2a", S2, ["SCL"], "scl", copernicus)  # 20 m scene classification
    fetch("sentinel-1-rtc", S1, ["vv", "vh"], "s1", {"LICENSE": "CC-BY-4.0"})


if __name__ == "__main__":
    main()
