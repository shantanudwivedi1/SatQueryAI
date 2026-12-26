# Ayodhya: a same-season two-date change detection demo

This is an additional qualitative smoke test of SatQueryAI's existing M5 CVA–Otsu
change detector, not a new benchmark or a trained land-cover classifier.

## Data and provenance

Two public Copernicus Sentinel-2 L2A scenes were selected using AWS Earth Search
(STAC collection `sentinel-2-l2a`). Both were captured in February to reduce
seasonal differences relative to the earlier Hyderabad example.

| Property | Before | After |
| --- | --- | --- |
| Acquisition date (UTC) | 2019-02-28 | 2026-02-21 |
| Scene ID | `S2B_44RPQ_20190228_0_L2A` | `S2B_44RPQ_20260221_0_L2A` |
| Scene cloud cover | 0.191878% | 0.000519% |
| Local SCL flagged pixels* | 0.353% | 0.000% |

*For selecting scenes, classes 0, 1, 3, 8, 9, 10 and 11 in the Scene
Classification Layer (SCL) were counted as flagged (missing, defective,
shadow, cloud, cirrus or snow). These fractions are screening diagnostics, not
a claim that every remaining pixel is perfectly clear. The SCL was not used as a
change detector input.

- Study area: a roughly 5 × 5 km crop around Ayodhya, India.
  Bounding box in EPSG:4326 (longitude, latitude): `[82.175, 26.775, 82.225, 26.820]`.
- Both crops: 502 × 503 pixels, 10 m ground sampling, EPSG:32644,
  four Sentinel-2 bands in order B02, B03, B04, B08.
- SatQueryAI bi-temporal validation: passed, 100% geographic overlap; 2,550 days apart.
- Source: [AWS Earth Search](https://earth-search.aws.element84.com/v1).
  Imagery remains public Copernicus Sentinel data. No raw imagery is committed.

## Measured output

The existing detector was run using the repository's alignment and change
measurement functions, without calling a vision-language model.

| Metric | Result |
| --- | ---: |
| Valid common pixels | 252,506 |
| Pixels classified as changed | 37,154 |
| Changed fraction | 14.7141% |
| Changed area (10 m × 10 m per pixel) | 3.7154 km² |
| Common area | 25.2506 km² |
| Otsu threshold | 0.659101 |
| Connected change regions after filtering | 204 |
| Largest region | 0.8426 km² |

The result describes **spectral change**, not an identified construction event.
Even with matching grids and similar seasons, land use, vegetation, water,
atmosphere, surface moisture and processing differences can change the signal.
There is no independently labelled ground-truth mask for this pair, so no
accuracy claim is made.

## Reproduce the exact pair

Run this from the repository root after `cd backend && uv sync` (then return
to the root). The snippet reads only the needed windows of four public
Cloud-Optimized GeoTIFF assets per scene, using the existing sample helpers.

```python
from pathlib import Path
from scripts.m1_fetch_real_samples import crop, save

box = (82.175, 26.775, 82.225, 26.820)
root = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/44/R/PQ"
out = Path("data/samples/ayodhya")
out.mkdir(parents=True, exist_ok=True)

for date, scene, period in [
    ("2019-02-28", "S2B_44RPQ_20190228_0_L2A", "2019/2"),
    ("2026-02-21", "S2B_44RPQ_20260221_0_L2A", "2026/2"),
]:
    bands = ["B02", "B03", "B04", "B08"]
    data, profile = crop(
        [f"{root}/{period}/{scene}/{band}.tif" for band in bands], box
    )
    save(out / f"Ayodhya_{date}.tif", data, profile, bands, {
        "ACQUISITION_DATE": date,
        "SCENE_ID": scene,
        "SOURCE": "Copernicus Sentinel-2 L2A via AWS Earth Search",
    })
```

Use the environment with Rasterio and NumPy (for example,
`uv run --project backend python`), then upload the earlier and later GeoTIFF
files in bi-temporal mode and ask **"How much has changed between these two
images?"**. The question is answered from the deterministic change map; no
Ollama model call is required. Exact measured numbers may vary if the provider
updates its underlying assets or the algorithm changes.
