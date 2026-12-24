import { useRef, useState, type DragEvent } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { ImageOptions, Modality, ValidationResponse } from '@/lib/api'

type Props = {
  file: File | null
  options: ImageOptions
  validation: ValidationResponse | null
  validating: boolean
  validationError: string | null
  disabled: boolean
  onFile: (file: File | null) => void
  onOptions: (options: ImageOptions) => void
}

const MODALITY_LABELS: Record<Modality, string> = {
  optical_rgb: 'Optical (RGB)',
  multispectral: 'Multispectral',
  sar: 'Radar (SAR)',
  unknown: 'Unknown',
}

const ACCEPT = '.tif,.tiff,.png,.jpg,.jpeg'

/** File picker / drop zone, image options, the backend's validation result and preview. */
export function ImagePanel(props: Props) {
  const { file, options, validation, validating, validationError, disabled } = props
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const report = validation?.images[0]
  const info = report?.info
  const problems = report?.checks.filter((c) => c.level !== 'ok') ?? []

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (!disabled && event.dataTransfer.files[0]) props.onFile(event.dataTransfer.files[0])
  }

  return (
    <div className="flex flex-col gap-4">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`flex flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed p-6 text-center text-sm ${
          dragging ? 'border-primary bg-muted' : 'border-border'
        }`}
      >
        <p className="text-muted-foreground">
          {file ? file.name : 'Drop a GeoTIFF here, or choose a file'}
        </p>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          className="hidden"
          aria-label="Image file"
          onChange={(e) => props.onFile(e.target.files?.[0] ?? null)}
        />
        <Button variant="outline" size="sm" disabled={disabled} onClick={() => inputRef.current?.click()}>
          {file ? 'Choose another file' : 'Choose file'}
        </Button>
        <p className="text-xs text-muted-foreground">GeoTIFF (.tif). PNG/JPEG only in benchmark mode.</p>
      </div>

      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={options.benchmarkMode}
            disabled={disabled}
            onChange={(e) => props.onOptions({ ...options, benchmarkMode: e.target.checked })}
          />
          Benchmark mode (allow PNG/JPEG)
        </label>
        <label className="flex items-center gap-2">
          Image type
          <select
            className="rounded-md border border-input bg-background px-2 py-1"
            value={options.modality ?? ''}
            disabled={disabled}
            onChange={(e) =>
              props.onOptions({ ...options, modality: (e.target.value || null) as Modality | null })
            }
          >
            <option value="">Detect automatically</option>
            <option value="optical_rgb">{MODALITY_LABELS.optical_rgb}</option>
            <option value="multispectral">{MODALITY_LABELS.multispectral}</option>
            <option value="sar">{MODALITY_LABELS.sar}</option>
          </select>
        </label>
      </div>

      {validating && <p className="text-sm text-muted-foreground">Checking image…</p>}
      {validationError && <p className="text-sm text-destructive">{validationError}</p>}

      {validation && !validating && (
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2 text-sm">
            {validation.valid ? (
              <Badge variant="outline">image ok</Badge>
            ) : (
              <Badge variant="destructive">image not usable</Badge>
            )}
            {info && (
              <>
                <Badge variant="secondary">{MODALITY_LABELS[info.modality]}</Badge>
                <span className="text-muted-foreground">
                  {info.width}×{info.height} px · {info.band_count} band(s) · {info.dtype}
                  {info.pixel_size ? ` · ${info.pixel_size[0]}${info.crs === 'EPSG:4326' ? '°' : ' m'} pixels` : ''}
                  {info.acquired ? ` · ${info.acquired}` : ''}
                </span>
              </>
            )}
          </div>
          {problems.length > 0 && (
            <ul className="flex flex-col gap-1 text-sm">
              {problems.map((c) => (
                <li key={c.name + c.message} className={c.level === 'error' ? 'text-destructive' : 'text-amber-700 dark:text-amber-400'}>
                  {c.level === 'error' ? 'Error: ' : 'Note: '}
                  {c.message}
                </li>
              ))}
            </ul>
          )}
          {report?.preview_png_base64 && (
            <img
              src={`data:image/png;base64,${report.preview_png_base64}`}
              alt="Preview of the uploaded image"
              className="max-h-96 w-full rounded-md border object-contain"
            />
          )}
        </div>
      )}
    </div>
  )
}
