"""Validate that two images can be compared (two dates, or optical + SAR)."""

from datetime import date

from rasterio.io import DatasetReader

from satquery.core.schemas import Check, ImageReport, Level, Modality, PairMode, PairReport
from satquery.geo.raster import (
    bounds_in,
    box_iou,
    is_georeferenced,
    is_north_up,
    pixel_size,
)

MIN_IOU = 0.10  # below this the pair is rejected
FULL_IOU = 0.90  # below this we warn that only the overlap is analysed
MAX_PIXEL_RATIO = 1.5  # bigger resolution differences get a warning
MAX_OPTICAL_SAR_GAP_DAYS = 30

_OPTICAL = {Modality.OPTICAL_RGB, Modality.MULTISPECTRAL}


def _check(name: str, level: Level, message: str) -> Check:
    return Check(name=name, level=level, message=message)


def _modality_checks(mode: PairMode, a: Modality, b: Modality) -> list[Check]:
    if mode == PairMode.OPTICAL_SAR:
        if {a, b} & {Modality.SAR} and {a, b} & _OPTICAL:
            return [_check("modalities", Level.OK, "One optical and one radar image.")]
        return [
            _check(
                "modalities",
                Level.ERROR,
                f"Optical–SAR analysis needs one optical and one radar image; got {a.value} and "
                f"{b.value}. If a guess is wrong, set the modality manually.",
            )
        ]

    # Bi-temporal: both dates must come from the same kind of sensor.
    if Modality.UNKNOWN in (a, b):
        return [
            _check(
                "modalities",
                Level.WARNING,
                "The sensor type of at least one image is unknown, so we cannot confirm they match.",
            )
        ]
    if (a == Modality.SAR) != (b == Modality.SAR):
        return [
            _check(
                "modalities",
                Level.ERROR,
                f"Cannot compare dates across sensor types ({a.value} vs {b.value}). "
                "Use optical–SAR mode for that.",
            )
        ]
    if a != b:
        return [
            _check(
                "modalities",
                Level.WARNING,
                f"{a.value} vs {b.value}: only the shared red/green/blue bands will be compared.",
            )
        ]
    return [_check("modalities", Level.OK, f"Both images are {a.value}.")]


def _geometry_checks(
    src_a: DatasetReader, src_b: DatasetReader, mode: PairMode
) -> tuple[list[Check], float | None]:
    geo_a, geo_b = is_georeferenced(src_a), is_georeferenced(src_b)

    if not geo_a and not geo_b:
        if (src_a.width, src_a.height) != (src_b.width, src_b.height):
            return [
                _check(
                    "overlap",
                    Level.ERROR,
                    f"Neither image has map coordinates and their sizes differ "
                    f"({src_a.width}×{src_a.height} vs {src_b.width}×{src_b.height}), "
                    "so we cannot tell which pixels match.",
                )
            ], None
        return [
            _check(
                "overlap",
                Level.WARNING,
                "Neither image has map coordinates. They are the same size, so we assume they are "
                "already aligned pixel for pixel.",
            )
        ], None

    if geo_a != geo_b:
        return [
            _check(
                "overlap",
                Level.ERROR,
                "Only one of the two images has map coordinates, so they cannot be lined up.",
            )
        ], None

    if not (is_north_up(src_a) and is_north_up(src_b)):
        return [
            _check(
                "overlap",
                Level.ERROR,
                "At least one image is rotated or flipped on the map, so the two cannot be lined up "
                "reliably. Export both north-up and try again.",
            )
        ], None

    # Which image is moved: always the radar one, or the later date; never "the second upload".
    moved, kept = (
        ("the radar image", "the optical one")
        if mode == PairMode.OPTICAL_SAR
        else ("one image", "the other")
    )
    checks = []
    iou, _ = box_iou(tuple(src_a.bounds), bounds_in(src_b, src_a.crs))
    if iou == 0:
        checks.append(
            _check("overlap", Level.ERROR, "The two images do not overlap on the ground.")
        )
    elif iou < MIN_IOU:
        checks.append(
            _check(
                "overlap",
                Level.ERROR,
                f"The images share only {iou:.0%} of their combined area; at least "
                f"{MIN_IOU:.0%} is needed.",
            )
        )
    elif iou < FULL_IOU:
        checks.append(
            _check(
                "overlap",
                Level.WARNING,
                f"The images overlap by {iou:.0%}. Only the overlapping part will be analysed.",
            )
        )
    else:
        checks.append(_check("overlap", Level.OK, f"The images overlap by {iou:.0%}."))

    if src_a.crs != src_b.crs:
        checks.append(
            _check(
                "crs",
                Level.OK,
                f"Different map projections ({src_a.crs} vs {src_b.crs}); {moved} will be "
                f"reprojected onto {kept}.",
            )
        )

    if src_a.crs.is_projected and src_b.crs.is_projected:
        pa, pb = pixel_size(src_a)[0], pixel_size(src_b)[0]
        ratio = max(pa, pb) / min(pa, pb)
        if ratio > MAX_PIXEL_RATIO:
            checks.append(
                _check(
                    "resolution",
                    Level.WARNING,
                    f"Pixel sizes differ ({pa:g} m vs {pb:g} m); {moved} will be resampled.",
                )
            )
    return checks, round(iou, 4)


def _date_checks(mode: PairMode, a: str | None, b: str | None) -> list[Check]:
    if not a or not b:
        if mode == PairMode.BITEMPORAL:
            return [
                _check(
                    "dates",
                    Level.WARNING,
                    "Acquisition date unknown for at least one image, so we cannot confirm they "
                    "were taken at different times.",
                )
            ]
        return []
    gap = (date.fromisoformat(b) - date.fromisoformat(a)).days
    if mode == PairMode.BITEMPORAL:
        if gap == 0:
            return [
                _check(
                    "dates",
                    Level.WARNING,
                    f"Both images are dated {a}. Change analysis needs two different dates.",
                )
            ]
        order = "" if gap > 0 else " (the second image is older than the first)"
        return [_check("dates", Level.OK, f"{abs(gap)} days apart{order}.")]
    if abs(gap) > MAX_OPTICAL_SAR_GAP_DAYS:
        return [
            _check(
                "dates",
                Level.WARNING,
                f"The optical and radar images are {abs(gap)} days apart; the ground may have "
                "changed between them.",
            )
        ]
    return [_check("dates", Level.OK, f"Optical and radar images are {abs(gap)} days apart.")]


def validate_pair(
    mode: PairMode,
    report_a: ImageReport,
    src_a: DatasetReader | None,
    report_b: ImageReport,
    src_b: DatasetReader | None,
) -> PairReport:
    if report_a.has_errors or report_b.has_errors or src_a is None or src_b is None:
        return PairReport(
            mode=mode,
            checks=[_check("pair", Level.ERROR, "Fix the errors in the individual images first.")],
        )

    info_a, info_b = report_a.info, report_b.info
    assert info_a is not None and info_b is not None
    checks = _modality_checks(mode, info_a.modality, info_b.modality)
    geometry, iou = _geometry_checks(src_a, src_b, mode)
    checks += geometry
    checks += _date_checks(mode, info_a.acquired, info_b.acquired)
    return PairReport(mode=mode, checks=checks, overlap_iou=iou)
