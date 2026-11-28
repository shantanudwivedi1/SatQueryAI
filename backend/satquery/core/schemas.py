"""Typed data shapes shared by validation, geo and the API.

Every module boundary passes these Pydantic models instead of loose dicts.
That makes each module testable on its own and documents what flows where.
"""

from enum import StrEnum

from pydantic import BaseModel, Field


class Level(StrEnum):
    """Outcome of one check. Any ERROR makes the input unusable."""

    OK = "ok"
    WARNING = "warning"
    ERROR = "error"


class Check(BaseModel):
    """One validation check with a plain-language message for the user."""

    name: str
    level: Level
    message: str


class Modality(StrEnum):
    """What kind of sensor data an image holds."""

    OPTICAL_RGB = "optical_rgb"  # 3 visible bands (true colour), e.g. PNG or Sentinel-2 TCI
    MULTISPECTRAL = "multispectral"  # 4+ optical bands, e.g. Sentinel-2 B2/B3/B4/B8
    SAR = "sar"  # radar backscatter, e.g. Sentinel-1 VV/VH
    UNKNOWN = "unknown"


class PairMode(StrEnum):
    SINGLE = "single"
    BITEMPORAL = "bitemporal"  # same place, two dates
    OPTICAL_SAR = "optical_sar"  # same place, optical + radar


class ImageInfo(BaseModel):
    """Facts read from the file. Filled in as far as the file allows."""

    filename: str
    driver: str  # GDAL format name: "GTiff", "PNG", "JPEG"
    width: int
    height: int
    band_count: int
    dtype: str
    band_descriptions: list[str | None]
    crs: str | None = None  # e.g. "EPSG:32644"; None = not georeferenced
    pixel_size: tuple[float, float] | None = None  # in CRS units (metres for UTM)
    bounds_wgs84: tuple[float, float, float, float] | None = None  # lon/lat box
    nodata: float | None = None
    nodata_fraction: float = 0.0
    value_min: float | None = None
    value_max: float | None = None
    acquired: str | None = None  # ISO date if found in tags or filename
    acquired_source: str | None = None  # "tag" or "filename"
    modality: Modality = Modality.UNKNOWN
    modality_reason: str = ""
    modality_overridden: bool = False


class ImageReport(BaseModel):
    info: ImageInfo | None = None  # None if the file could not be opened at all
    checks: list[Check] = Field(default_factory=list)
    preview_png_base64: str | None = None

    @property
    def has_errors(self) -> bool:
        return any(c.level == Level.ERROR for c in self.checks)


class PairReport(BaseModel):
    mode: PairMode
    checks: list[Check] = Field(default_factory=list)
    overlap_iou: float | None = None  # footprint intersection-over-union (0..1)

    @property
    def has_errors(self) -> bool:
        return any(c.level == Level.ERROR for c in self.checks)


class ValidationResponse(BaseModel):
    """What POST /api/validate returns."""

    mode: PairMode
    valid: bool  # True only if no ERROR anywhere
    images: list[ImageReport]
    pair: PairReport | None = None
