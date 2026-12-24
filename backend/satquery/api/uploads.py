"""Save uploaded files to a temporary folder for one request (rasterio reads from disk)."""

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import UploadFile


@contextmanager
def saved_uploads(uploads: list[UploadFile]) -> Iterator[list[tuple[str, str]]]:
    """Yield (path on disk, original filename) per file; everything is deleted afterwards.

    The client's filename is only a label: it never becomes part of a path, so a very long or
    odd name cannot break saving or reach another folder.
    """
    with tempfile.TemporaryDirectory(prefix="satquery_") as tmp:
        saved = []
        for i, upload in enumerate(uploads):
            target = Path(tmp) / f"upload_{i}"
            with target.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            saved.append((str(target), Path(upload.filename or target.name).name))
        yield saved
