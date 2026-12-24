"""M7.4: run the unchanged M7.1 tool and the app on the second real pair (Assam, 2016-08-12).

    PYTHONPATH=backend uv run --project backend python scripts/m7_assam_check.py

Needs scripts/m7_fetch_assam_pair.py first. Writes results/m7/optical_sar_assam.json and
pictures (gitignored). The steps were fixed in the M7.4 report before the images were fetched:
same settings, once without and once with the Sentinel-2 cloud layer as a mask.
"""

import hashlib
import json
from dataclasses import asdict

import numpy as np
from rasterio.enums import Resampling
from rasterio.warp import reproject

from satquery.agent.orchestrator import analyze
from satquery.core.config import REPO_ROOT
from satquery.core.schemas import Modality
from satquery.geo.align import align_pair
from satquery.geo.raster import open_raster
from satquery.geo.render import render_preview
from satquery.registry.registry import ModelRegistry
from satquery.tools.optical_sar import (
    OpticalSarConfig,
    caveats,
    compare_optical_sar,
    render_agreement,
)

IN = REPO_ROOT / "data" / "samples" / "m7"
OUT = REPO_ROOT / "results" / "m7"
FILES = {k: IN / f"{k}_assam_2016-08-12.tif" for k in ("s2", "s1", "scl")}
# Sentinel-2 scene classification: no data, defective, cloud shadow, cloud (medium, high), cirrus.
CLOUD_CLASSES = (0, 1, 3, 8, 9, 10)
NO_LAYER = (0, 1)  # masked, but not because of a cloud
DAY = "2016-08-12"


def block(c, km2: float) -> dict:
    n = c.counts
    return {
        "km2": {k: round(v * km2, 3) for k, v in n.items()},
        "optical_km2": round((n["both"] + n["optical_only"]) * km2, 3),
        "radar_km2": round((n["both"] + n["sar_only"]) * km2, 3),
        "overlap_iou": None if c.iou is None else round(c.iou, 4),
        "agreement_fraction": round(c.agreement_fraction, 4),
        "kappa": None if c.kappa is None else round(c.kappa, 4),
    }


def main() -> None:
    with open_raster(str(FILES["s2"])) as o, open_raster(str(FILES["s1"])) as s:
        info = {
            k: {"file": FILES[k].name, "sha256": hashlib.sha256(FILES[k].read_bytes()).hexdigest(),
                "crs": str(src.crs), "size": [src.width, src.height], "pixel_m": src.res[0],
                "nodata": src.nodata, **src.tags()}
            for k, src in (("s2", o), ("s1", s))
        }  # fmt: skip
        pair = align_pair(o, s)
        (OUT / "assam_optical.png").write_bytes(render_preview(o, Modality.MULTISPECTRAL))
        (OUT / "assam_radar.png").write_bytes(render_preview(s, Modality.SAR))
    scl = np.zeros(pair.reference.shape[1:], np.uint8)
    with open_raster(str(FILES["scl"])) as c:
        info["scl"] = {
            "file": FILES["scl"].name,
            "sha256": hashlib.sha256(FILES["scl"].read_bytes()).hexdigest(),
        }
        reproject(c.read(1), scl, src_transform=c.transform, src_crs=c.crs,
                  dst_transform=pair.transform, dst_crs=pair.crs, resampling=Resampling.nearest)  # fmt: skip
    cloud = np.isin(scl, CLOUD_CLASSES)

    _, green, red, nir = pair.reference
    runs = {}
    for name, mask in (("no_mask", None), ("cloud_mask", cloud)):
        r = compare_optical_sar(green, red, nir, *pair.other, cloud_mask=mask,
                                transform=pair.transform, crs=pair.crs)  # fmt: skip
        km2 = r.pixel_area_m2 / 1e6
        runs[name] = {
            "pixels_compared": r.common_pixels,
            "sar_threshold_db": round(r.sar_threshold_db, 2),
            "sar_threshold_source": r.sar_threshold_source,
            "sar_otsu_db": round(r.sar_otsu_db, 2),
            "offset_suspected": bool(r.optical_offset_suspected),
            "water": block(r.water, km2),
            "vegetation_experimental": block(r.vegetation, km2),
            "caveats": caveats(r, DAY, DAY),
        }
        for topic in ("water", "vegetation"):
            png = render_agreement(nir, getattr(r, topic).agreement)
            (OUT / f"assam_{topic}_{name}.png").write_bytes(png)
        medians = {}
        for key, code in (("both", 1), ("optical_only", 2), ("sar_only", 3), ("neither", 4)):
            m = r.water.agreement == code
            if m.any():
                medians[key] = {"ndwi": round(float(np.nanmedian(r.ndwi[m])), 3),
                                "vv_db": round(float(np.nanmedian(r.vv_db[m])), 2)}  # fmt: skip
        runs[name]["water_medians"] = medians

    # Written after seeing the result, to explain it. Not used to choose any setting.
    r = compare_optical_sar(green, red, nir, *pair.other, transform=pair.transform, crs=pair.crs)
    lost = r.water.agreement == 2  # water in optical, not in radar
    extra = r.vegetation.agreement == 3  # vegetation in radar, not in optical
    under = compare_optical_sar(green, red, nir, *pair.other, cloud_mask=cloud).water.agreement == 5
    diagnosis = {
        "water_only_optical_share_with_vv_-15_to_-13_db": round(
            float((r.vv_db[lost] <= -13).mean()), 3),
        "vegetation_only_radar_share_on_optical_water": round(
            float(r.optical_water[extra].mean()), 3),
        "radar_water_pixels_under_flagged_cloud": int((under & ~np.isin(scl, NO_LAYER)).sum()),
        "radar_water_pixels_where_the_cloud_layer_is_missing": int(
            (under & np.isin(scl, NO_LAYER)).sum()),
        "flagged_cloud_pixels": int((cloud & ~np.isin(scl, NO_LAYER)).sum()),
        "note": "By eye the flagged cloud pixels are mostly edges of bright sandbanks; no cloud is "
        "visible. This pair is not a test of radar under clouds.",
        "water_overlap_with_other_radar_limits": {
            str(t): round(compare_optical_sar(
                green, red, nir, *pair.other,
                config=OpticalSarConfig(sar_otsu_range_db=(0, 0), sar_water_fallback_db=t),
            ).water.iou, 4)
            for t in (-17.0, -13.0, -12.0)
        },
    }  # fmt: skip

    registry = ModelRegistry.from_file(REPO_ROOT / "configs" / "registry.toml")
    files = [(str(FILES[k]), FILES[k].name) for k in ("s2", "s1")]
    app = {}
    for q in ("Is there water?", "Compare the two sensors", "Is the area flooded?"):
        reply = analyze(files, q, registry)
        app[q] = {"status": reply.status.value, "reply": reply.answer or reply.message}

    summary = {
        "inputs": info,
        "config": asdict(OpticalSarConfig()),
        "pixels_total": int(scl.size),
        "cloud_mask_share": round(float(cloud.mean()), 4),
        "scl_classes": {int(k): int(v) for k, v in zip(*np.unique(scl, return_counts=True), strict=True)},
        "runs": runs,
        "diagnosis_after_the_fact": diagnosis,
        "app": app,
    }  # fmt: skip
    out = OUT / "optical_sar_assam.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
