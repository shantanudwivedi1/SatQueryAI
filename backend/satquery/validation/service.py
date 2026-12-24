"""One entry point that validates 1 or 2 files and renders previews."""

import base64
from contextlib import ExitStack

from rasterio.errors import RasterioError

from satquery.core.schemas import (
    Check,
    ImageReport,
    Level,
    Modality,
    PairMode,
    ValidationResponse,
)
from satquery.geo.render import render_preview
from satquery.validation.pair import validate_pair
from satquery.validation.single import validate_image

EXPECTED_FILES = {PairMode.SINGLE: 1, PairMode.BITEMPORAL: 2, PairMode.OPTICAL_SAR: 2}


def validate_inputs(
    mode: PairMode,
    files: list[tuple[str, str]],  # (path on disk, original filename)
    benchmark_mode: bool = False,
    modality_overrides: list[Modality | None] | None = None,
    with_previews: bool = True,
) -> ValidationResponse:
    """Validate the files for the chosen mode. Never raises for bad input; reports it."""
    overrides = modality_overrides or [None] * len(files)
    expected = EXPECTED_FILES[mode]
    if len(files) != expected:
        error = Check(
            name="file_count",
            level=Level.ERROR,
            message=f"{mode.value} mode needs {expected} file(s); got {len(files)}.",
        )
        return ValidationResponse(mode=mode, valid=False, images=[ImageReport(checks=[error])])

    reports, sources = [], []
    with ExitStack() as stack:  # closes every opened file at the end
        for (path, filename), override in zip(files, overrides, strict=True):
            report, src = validate_image(path, filename, benchmark_mode, override)
            if src is not None:
                stack.enter_context(src)
                if with_previews and report.info is not None:
                    try:
                        png = render_preview(src, report.info.modality)
                        report.preview_png_base64 = base64.b64encode(png).decode()
                    except (RasterioError, ValueError):
                        report.checks.append(
                            Check(
                                name="preview",
                                level=Level.WARNING,
                                message="A preview could not be made from this file.",
                            )
                        )
            reports.append(report)
            sources.append(src)

        pair = None
        if mode != PairMode.SINGLE:
            pair = validate_pair(mode, reports[0], sources[0], reports[1], sources[1])

    valid = not any(r.has_errors for r in reports) and not (pair and pair.has_errors)
    return ValidationResponse(mode=mode, valid=valid, images=reports, pair=pair)
