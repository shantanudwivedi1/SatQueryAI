# Input Validation and Geospatial Preprocessing

> **Design document.** Built: formats, single-image and pair checks, sensor detection, alignment, previews.
> **Not built:** tiling, cloud fraction, phase-correlation checks, saturation check. Large images are refused for
> pair analysis (2048 × 2048 px) instead of tiled. Rotated or flipped images are refused for pairs.

**Why this module matters:** most wrong answers in remote sensing come from bad
inputs, not bad models: mismatched CRS, a SAR file treated as RGB, two dates that
don't overlap, 16-bit reflectance fed to a model expecting 0–255. This module
catches those problems before any model runs and tells the user in plain words.

**MVP scope (revision 2):** this design is kept as is. The MVP targets
**Sentinel-1/2-style GeoTIFFs and benchmark PNG/JPEG**. Optional checks
(sub-pixel misregistration estimate, cloud fraction from SCL) are built only if
time allows; they are marked *(optional)* below.

## 1. Accepted formats

| Format | Allowed when | Notes |
|---|---|---|
| GeoTIFF / TIFF (incl. COG) | Always | Read with Rasterio; CRS + transform used when present |
| PNG / JPEG | Benchmark mode (RSVQA-HR, VRSBench, CDVQA ship these), or user accepts a "not georeferenced" warning | No CRS, so no map view and no geographic area stats |
| Anything else | Rejected | Clear error message |

Limits (configurable): max file size, max pixel dimensions (larger images are
tiled), max band count.

## 2. Single-image validation → `ValidationReport`

Checks, each giving `ok | warning | error` with a message:

1. File opens; driver recognised; not corrupt.
2. Dimensions, band count, dtype, nodata value, fraction of nodata pixels.
3. CRS and geotransform present? Ground sample distance (GSD) estimated.
4. **Modality detection** (`optical_rgb | multispectral | sar | unknown`):
   from band count, band descriptions/tags, dtype and value statistics
   (e.g. negative or dB-range float values point to SAR; 10–13 bands to S2).
   The user can override it, and the trace records the override.
5. Value range sanity: reflectance scale (0–1, 0–10000, 0–255), saturation, all-zero bands.
6. *(optional)* Optical only: rough cloud/haze fraction warning (simple brightness/whiteness test; S2 SCL band if present).

## 3. Pair validation

### Bi-temporal pair
- Same modality (or explicitly allowed mixes).
- Both georeferenced → reproject to a common CRS; compute footprint
  intersection-over-union. Below a threshold → error. Partial overlap → crop to
  the intersection and warn.
- Not georeferenced (benchmark PNGs) → must have identical shape; warn that
  alignment is assumed.
- Acquisition dates read from tags/filenames if available; same date → warning.
- *(optional)* Sub-pixel misregistration estimate (phase correlation); large shift → warning.

### Optical + SAR pair
- One input must be optical/MS, the other SAR.
- Same footprint and grid after reprojection/resampling (SAR resampled to the optical grid by default).
- Co-registration check by phase correlation on edge maps; warn above a pixel threshold.
- Date gap reported (for cloud/flood scenarios the gap matters).

## 4. Preprocessing (`geo/`)

| Step | Optical / MS | SAR |
|---|---|---|
| Read | Rasterio, windowed reads for large rasters | Same |
| Align | Reproject / resample to common grid (bilinear for continuous values) | Same |
| Radiometric | Scale to reflectance; per-model normalisation (mean/std from the model card) | Linear → dB; clip to range; optional Lee filter |
| Display render | Band selection (true colour / false colour), 2–98 % percentile stretch → 8-bit PNG | VV / VH / ratio composite → 8-bit PNG |
| Model input | Per adapter: e.g. VLM gets the rendered RGB tile; fusion model gets raw normalised bands | Fusion model gets dB VV/VH |
| Tiling | Sliding window with overlap for images above model input size; results merged back to full extent | Same |

Every step is a small pure function (array in, array out, plus metadata), so
each can be unit-tested with tiny synthetic arrays.

## 5. Test strategy

- **Fixtures:** tiny synthetic GeoTIFFs generated in the tests (e.g. 64×64,
  known CRS, known values). They are clearly test fixtures, not "results".
- Plus a handful of real samples (one S2 patch, one S1 patch, one CDVQA pair) for integration tests.
- Cases: wrong CRS, no overlap, mismatched shapes, SAR mislabelled as optical,
  16-bit data, nodata-heavy image, PNG outside benchmark mode.
