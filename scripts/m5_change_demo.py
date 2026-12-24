"""M5.1: run the classical change detector on the local Sentinel-2 pair (no model, no download).

    PYTHONPATH=backend uv run --project backend python scripts/m5_change_demo.py

(PYTHONPATH makes the import work even where the editable install is not picked up; see M0 report.)

Uses data/samples/m1/s2_periurban_2019-03-30.tif and ..._2025-12-28.tif
(from scripts/m1_fetch_real_samples.py). Writes:
  results/m5/change_s2_periurban.json         summary (fraction, threshold, top regions)
  results/m5/change_s2_periurban_overlay.png  change map on the 2025 image (gitignored)
  results/m5/s2_periurban_{2019,2025}.png     true-colour previews for comparison (gitignored)
"""

import json

from satquery.core.config import REPO_ROOT
from satquery.core.schemas import Modality
from satquery.geo.align import align_pair
from satquery.geo.raster import open_raster
from satquery.geo.render import render_preview
from satquery.tools.change import detect_changes, render_change_overlay

S = REPO_ROOT / "data" / "samples" / "m1"
BEFORE, AFTER = S / "s2_periurban_2019-03-30.tif", S / "s2_periurban_2025-12-28.tif"
OUT = REPO_ROOT / "results" / "m5"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open_raster(str(BEFORE)) as before, open_raster(str(AFTER)) as after:
        pair = align_pair(before, after)
        for src, name in ((before, "2019"), (after, "2025")):
            (OUT / f"s2_periurban_{name}.png").write_bytes(
                render_preview(src, Modality.MULTISPECTRAL)
            )

    result = detect_changes(pair.reference, pair.other, transform=pair.transform, crs=pair.crs)
    # Bands are B02, B03, B04, B08 -> true colour = bands 3, 2, 1.
    overlay = render_change_overlay(pair.other, result.mask, rgb=(3, 2, 1))
    (OUT / "change_s2_periurban_overlay.png").write_bytes(overlay)

    summary = {
        "before": BEFORE.name,
        "after": AFTER.name,
        "grid": list(result.mask.shape),
        "crs": str(pair.crs),
        "valid_pixels": result.valid_pixels,
        "changed_pixels": result.changed_pixels,
        "changed_fraction": round(result.changed_fraction, 4),
        "threshold": round(result.threshold, 4),
        "threshold_source": result.threshold_source,
        "otsu_threshold": round(result.otsu_threshold, 4) if result.otsu_threshold else None,
        "region_count": result.region_count,
        "top_regions": [
            {"pixels": r.pixels, "area_m2": r.area_m2, "bbox": [round(v, 1) for v in r.bbox]}
            for r in result.regions[:10]
        ],
    }
    (OUT / "change_s2_periurban.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "top_regions"}, indent=2))
    print("largest regions (m²):", [r["area_m2"] for r in summary["top_regions"][:5]])


if __name__ == "__main__":
    main()
