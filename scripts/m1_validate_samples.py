"""M1 acceptance demo: send real samples through POST /api/validate.

Needs the backend running on :8000. Run from the repository root:

    uv run --project backend python scripts/m1_validate_samples.py

Needs a login since M4.5: log in once with curl and pass the value of the `satquery_session`
cookie in the environment variable SATQUERY_SESSION (see "API" in the README).

Writes each JSON report (previews stripped) to results/m1/<case>.json and each
preview to results/m1/previews/<case>_<n>.png, and prints a short summary.
"""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

API = "http://127.0.0.1:8000/api/validate"
M1 = Path("data/samples/m1")
OUT = Path("results/m1")

CASES = {
    "A_single_s2": ("single", ["s2_hyd_lake_2025-12-13.tif"], {}),
    "B_single_s1": ("single", ["s1_hyd_lake_2026-01-11.tif"], {}),
    "C_bitemporal": (
        "bitemporal",
        ["s2_periurban_2019-03-30.tif", "s2_periurban_2025-12-28.tif"],
        {},
    ),
    "D_optical_sar": ("optical_sar", ["s2_hyd_lake_2025-12-13.tif", "s1_hyd_lake_2026-01-11.tif"], {}),
    "E_png_benchmark": ("single", ["../m0/hyderabad_city_lake.png"], {"benchmark_mode": "true"}),
    "F_png_not_benchmark": ("single", ["../m0/hyderabad_city_lake.png"], {}),
    "G_no_overlap": (
        "bitemporal",
        ["s2_hyd_lake_2025-12-13.tif", "s2_periurban_2025-12-28.tif"],
        {},
    ),
}


def post(mode: str, files: list[str], fields: dict) -> dict:
    session = os.environ.get("SATQUERY_SESSION") or sys.exit("Set SATQUERY_SESSION (see above).")
    cmd = ["curl", "-sS", "-b", f"satquery_session={session}", "--fail-with-body", "--form-string", f"mode={mode}"]
    for key, value in fields.items():
        cmd += ["--form-string", f"{key}={value}"]
    for f in files:
        cmd += ["-F", f"files=@{M1 / f}"]
    return json.loads(subprocess.run(cmd + [API], capture_output=True, check=True).stdout)


def main() -> None:
    (OUT / "previews").mkdir(parents=True, exist_ok=True)
    for case, (mode, files, fields) in CASES.items():
        report = post(mode, files, fields)
        for i, image in enumerate(report["images"], start=1):
            if png := image.pop("preview_png_base64", None):
                (OUT / "previews" / f"{case}_{i}.png").write_bytes(base64.b64decode(png))
        (OUT / f"{case}.json").write_text(json.dumps(report, indent=2))

        print(f"\n=== {case}: mode={mode} valid={report['valid']}")
        for image in report["images"]:
            info = image.get("info") or {}
            print(f"  [{info.get('filename')}] {info.get('modality')} | {info.get('crs')} | "
                  f"{info.get('width')}x{info.get('height')} {info.get('dtype')} | "
                  f"date {info.get('acquired')}")
            for c in image["checks"]:
                if c["level"] != "ok":
                    print(f"    {c['level'].upper()}: {c['message']}")
        if report.get("pair"):
            for c in report["pair"]["checks"]:
                print(f"  pair {c['level'].upper()}: {c['message']}")

    alignment_check()


def alignment_check() -> None:
    """Does align_pair really line up real optical and radar images?

    Map water independently in each image and compare the masks:
    optical: NDWI = (green - nir) / (green + nir) > 0;  radar: VV < -15 dB.
    Simple thresholds, used only as an alignment sanity check (not a water product).
    If the radar image were shifted by k pixels, the overlap would drop; we test that too.
    """
    import numpy as np
    import rasterio

    from satquery.geo.align import align_pair
    from satquery.geo.sar import to_db

    with (
        rasterio.open(M1 / "s2_hyd_lake_2025-12-13.tif") as s2,
        rasterio.open(M1 / "s1_hyd_lake_2026-01-11.tif") as s1,
    ):
        pair = align_pair(s2, s1)
    green, nir = pair.reference[1], pair.reference[3]
    ndwi = (green - nir) / (green + nir + 1e-6)
    vv_db = to_db(np.nan_to_num(pair.other[0], nan=0.0))
    valid = np.isfinite(pair.other[0]) & np.isfinite(green)

    def iou(a, b):
        return float((a & b & valid).sum() / ((a | b) & valid).sum())

    optical_water, radar_water = ndwi > 0, vv_db < -15
    result = {
        "grid_shape": list(pair.reference.shape[1:]),
        "optical_water_pct": round(float(optical_water[valid].mean()) * 100, 1),
        "radar_water_pct": round(float(radar_water[valid].mean()) * 100, 1),
        "water_iou_aligned": round(iou(optical_water, radar_water), 3),
        "water_iou_if_shifted_px": {
            k: round(iou(optical_water, np.roll(radar_water, k, axis=1)), 3) for k in (3, 10)
        },
    }
    (OUT / "alignment_check.json").write_text(json.dumps(result, indent=2))
    print("\n=== Alignment check (S2 vs S1 water masks):", json.dumps(result))


if __name__ == "__main__":
    main()
