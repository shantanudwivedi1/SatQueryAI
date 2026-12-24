"""M7.1: compare the local Sentinel-2 / Sentinel-1 pair (no model, no download).

    PYTHONPATH=backend uv run --project backend python scripts/m7_optical_sar_demo.py

Uses s2_hyd_lake_2025-12-13.tif and s1_hyd_lake_2026-01-11.tif in data/samples/m1/
(from scripts/m1_fetch_real_samples.py). Writes:
  results/m7/optical_sar_hyd_lake.json   numbers, input hashes, caveats
  results/m7/*.png                       agreement maps and previews (gitignored)

The "sensitivity" block shows how much the result moves with other thresholds. It is
reported for honesty and was not used to choose the thresholds.
"""

import hashlib
import json
import resource
import time
from dataclasses import asdict, replace

import numpy as np

from satquery.core.config import REPO_ROOT
from satquery.core.schemas import Modality
from satquery.geo.align import align_pair
from satquery.geo.raster import acquisition_date, open_raster
from satquery.geo.render import render_preview
from satquery.tools.optical_sar import (
    OpticalSarConfig,
    caveats,
    compare_optical_sar,
    render_agreement,
)

S = REPO_ROOT / "data" / "samples" / "m1"
OPTICAL, SAR = S / "s2_hyd_lake_2025-12-13.tif", S / "s1_hyd_lake_2026-01-11.tif"
OUT = REPO_ROOT / "results" / "m7"


def facts(path, src) -> dict:
    day, source = acquisition_date(src, path.name)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "scene": src.tags().get("SCENE_ID"),
        "date": day,
        "date_source": source,
        "crs": str(src.crs),
        "size": [src.width, src.height],
        "pixel_m": src.res[0],
        "bands": list(src.descriptions),
        "nodata": src.nodata,
        "licence": src.tags().get("LICENSE"),
    }


def near(mask: np.ndarray, steps: int) -> np.ndarray:
    """Pixels within `steps` pixels of the mask (8 directions)."""
    for _ in range(steps):
        p = np.pad(mask, 1)
        mask = np.any(
            [np.roll(p, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0
        )[1:-1, 1:-1]
    return mask


def separation(scores: np.ndarray, positive: np.ndarray) -> float:
    """Chance that a random positive pixel scores above a random negative one (AUC)."""
    neg, pos = np.sort(scores[~positive]), scores[positive]
    wins = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(wins.mean() / 2 / neg.size)


def median(values: np.ndarray) -> float | None:
    return round(float(np.nanmedian(values)), 3) if values.size else None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open_raster(str(OPTICAL)) as o, open_raster(str(SAR)) as s:
        info = {"optical": facts(OPTICAL, o), "radar": facts(SAR, s)}
        pair = align_pair(o, s)
        (OUT / "hyd_lake_optical.png").write_bytes(render_preview(o, Modality.MULTISPECTRAL))
        (OUT / "hyd_lake_radar.png").write_bytes(render_preview(s, Modality.SAR))
    optical = dict(zip(info["optical"]["bands"], pair.reference, strict=True))
    radar = dict(zip(info["radar"]["bands"], pair.other, strict=True))

    def compare(config: OpticalSarConfig, **bands):
        given = {"green": optical["B03"], "red": optical["B04"], "nir": optical["B08"],
                 "vv": radar["VV"], "vh": radar["VH"]}  # fmt: skip
        return compare_optical_sar(
            **(given | bands), transform=pair.transform, crs=pair.crs, config=config
        )

    config = OpticalSarConfig()
    started = time.perf_counter()
    r = compare(config)
    seconds = time.perf_counter() - started
    for name, result in (("water", r.water), ("vegetation", r.vegetation)):
        (OUT / f"hyd_lake_{name}.png").write_bytes(
            render_agreement(optical["B08"], result.agreement)
        )

    km2 = r.pixel_area_m2 / 1e6
    common = r.optical_valid & r.sar_valid
    both = common & r.optical_water & r.sar_water
    classes = {
        "both_water": both,
        "optical_only": common & r.optical_water & ~r.sar_water,
        "sar_only": common & ~r.optical_water & r.sar_water,
        "neither": common & ~r.optical_water & ~r.sar_water,
    }
    land = common & ~r.optical_water
    edge = near(both, 2)

    def variant(name: str, result) -> dict:
        return {
            "variant": name,
            "sar_threshold_db": round(result.sar_threshold_db, 2),
            "threshold_source": result.sar_threshold_source,
            "water_iou": round(result.water.iou, 4),
        }

    def registration(reach: int = 4) -> dict:
        """Water IoU with the radar map moved by whole pixels: is there a leftover offset?"""
        inner = (slice(reach, -reach), slice(reach, -reach))
        scores = {}
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                water, valid = (
                    np.roll(m, (dy, dx), (0, 1))[inner] for m in (r.sar_water, common)
                )
                valid = valid & common[inner]
                optical_water = r.optical_water[inner]
                union = ((water | optical_water) & valid).sum()
                scores[dx, dy] = float((water & optical_water & valid).sum() / union)
        best = max(scores, key=scores.get)
        return {
            "note": "not applied; the image border is left out, so IoU differs slightly",
            "iou_unshifted": round(scores[0, 0], 4),
            "best_shift_px_right_down": list(best),
            "iou_best": round(scores[best], 4),
        }

    def block(result) -> dict:
        c = result.counts
        return {
            "counts": c,
            "area_km2": {k: round(v * km2, 3) for k, v in c.items()},
            "iou": round(result.iou, 4),
            "agreement_fraction": round(result.agreement_fraction, 4),
            "kappa": round(result.kappa, 4),
            "share_of_radar_confirmed_by_optical": round(
                c["both"] / (c["both"] + c["sar_only"]), 4),
            "share_of_optical_found_by_radar": round(
                c["both"] / (c["both"] + c["optical_only"]), 4),
        }  # fmt: skip

    def vegetation_variant(name: str, **changes) -> dict:
        b = block(compare(replace(config, **changes)).vegetation)
        return {"variant": name} | {k: v for k, v in b.items() if k not in ("counts", "area_km2")}

    fixed = replace(config, sar_otsu_range_db=(0.0, 0.0))  # never accepts Otsu
    summary = {
        "inputs": info,
        "grid": {"size": list(r.ndwi.shape[::-1]), "crs": str(pair.crs)},
        "config": asdict(config),
        "pixels_total": int(r.ndwi.size),
        "pixels_compared": r.common_pixels,
        "pixels_without_radar": int((~r.sar_valid).sum()),
        "pixels_without_optical": int((~r.optical_valid).sum()),
        "sar_threshold_db": round(r.sar_threshold_db, 2),
        "sar_threshold_source": r.sar_threshold_source,
        "sar_otsu_db": round(r.sar_otsu_db, 2),
        "water_km2_on_compared_area": {
            "optical": round(int((r.optical_water & common).sum()) * km2, 3),
            "radar": round(int((r.sar_water & common).sum()) * km2, 3),
        },
        "water": block(r.water),
        "vegetation_experimental": block(r.vegetation),
        "vegetation_km2_on_compared_area": {
            "optical": round(int((r.optical_vegetation & common).sum()) * km2, 3),
            "radar": round(int((r.sar_vegetation & common).sum()) * km2, 3),
        },
        "medians_by_class": {
            name: {"pixels": int(m.sum()), "ndwi": median(r.ndwi[m]), "ndvi": median(r.ndvi[m]),
                   "vv_db": median(r.vv_db[m]), "share_within_2px_of_agreed_water":
                   round(float(edge[m].mean()), 3) if m.any() else None}
            for name, m in classes.items()
        },
        "radar_vs_ndvi_vegetation_on_land": {
            "note": "separation: 0.5 = no better than chance, 1.0 = perfect",
            "rvi_median_vegetation": median(r.radar_vegetation_index[land & r.optical_vegetation]),
            "rvi_median_other": median(r.radar_vegetation_index[land & ~r.optical_vegetation]),
            "vv_minus_vh_db_median_vegetation": median(
                r.vv_minus_vh_db[land & r.optical_vegetation]),
            "vv_minus_vh_db_median_other": median(r.vv_minus_vh_db[land & ~r.optical_vegetation]),
            "rvi_separation": round(
                separation(r.radar_vegetation_index[land], r.optical_vegetation[land]), 3),
        },
        "sensitivity": [
            variant("as configured", r),
            *(variant(f"fixed {t:g} dB", compare(replace(fixed, sar_water_fallback_db=t)))
              for t in (-13.0, -15.0, -17.0)),
            *(variant(f"NDWI > {t:g}", compare(replace(config, ndwi_water=t)))
              for t in (-0.1, 0.1)),
        ],
        "vegetation_sensitivity": [
            vegetation_variant("as configured"),
            *(vegetation_variant(f"index > {t:g}", rvi_vegetation=t) for t in (0.4, 0.6, 0.7)),
            *(vegetation_variant(f"VV < {t:g} dB", sar_building_db=t) for t in (-7.0, -3.0)),
            vegetation_variant("no VV limit", sar_building_db=99.0),
        ],
        "registration": registration(),
        "caveats": caveats(r, info["optical"]["date"], info["radar"]["date"]),
    }  # fmt: skip
    (OUT / "optical_sar_hyd_lake.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("inputs", "config")}, indent=1, ensure_ascii=False))  # fmt: skip
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"comparison took {seconds:.2f} s; peak process memory {peak:.0f} MB")


if __name__ == "__main__":
    main()
