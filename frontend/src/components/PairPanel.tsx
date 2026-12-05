import { useRef, useState, type DragEvent } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { Check, ImageReport, Modality, ValidationResponse } from '@/lib/api'

type Props = {
  files: [File | null, File | null]
  benchmarkMode: boolean
  validation: ValidationResponse | null
  validating: boolean
  validationError: string | null
  disabled: boolean
  onFile: (index: 0 | 1, file: File | null) => void
  onBenchmarkMode: (on: boolean) => void
}

const MODALITY_LABELS: Record<Modality, string> = {
  optical_rgb: 'Optical (RGB)',
  multispectral: 'Multispectral',
  sar: 'Radar (SAR)',
  unknown: 'Unknown',
}
const SLOTS = ['Before (earlier date)', 'After (later date)'] as const
const ACCEPT = '.tif,.tiff,.png,.jpg,.jpeg'

/** Two upload slots and the backend's pair checks (overlap, dates, projection, sensor type). */
export function PairPanel(props: Props) {
  const { files, benchmarkMode, validation, validating, validationError, disabled } = props
  const pairChecks = validation?.pair?.checks ?? []
  const imageProblems = (validation?.images ?? []).flatMap((img, i) =>
    img.checks
      .filter((c) => c.level !== 'ok')
      .map((c) => ({ ...c, message: `${i === 0 ? 'Before' : 'After'}: ${c.message}` })),
  )
  const bothChosen = files[0] !== null && files[1] !== null
  // The M1 validator suggests an "optical–SAR mode", which this page does not offer yet.
  const hasRadar = (validation?.images ?? []).some((img) => img.info?.modality === 'sar')

  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-3 sm:grid-cols-2">
        {SLOTS.map((label, i) => (
          <FileSlot
            key={label}
            label={label}
            file={files[i]}
            report={validation?.images[i] ?? null}
            disabled={disabled}
            onFile={(f) => props.onFile(i as 0 | 1, f)}
          />
        ))}
      </div>

      <label className="flex items-center gap-2 text-sm">
        <input
          type="checkbox"
          checked={benchmarkMode}
          disabled={disabled}
          onChange={(e) => props.onBenchmarkMode(e.target.checked)}
        />
        Benchmark mode (allow PNG/JPEG pairs)
      </label>

      {!bothChosen && (
        <p className="text-sm text-muted-foreground">
          Choose two images of the same area taken on different dates.
        </p>
      )}
      {validating && <p className="text-sm text-muted-foreground">Checking both images…</p>}
      {validationError && <p className="text-sm text-destructive">{validationError}</p>}

      {validation && !validating && (
        <div className="flex flex-col gap-2">
          <div>
            {validation.valid ? (
              <Badge variant="outline">pair ok</Badge>
            ) : (
              <Badge variant="destructive">pair not usable</Badge>
            )}
          </div>
          {hasRadar && (
            <p className="text-sm text-destructive">
              Radar (SAR) images can’t be used for change analysis yet; optical + radar analysis is
              planned for M7. Use two optical images.
            </p>
          )}
          <ul className="flex flex-col gap-1 text-sm">
            {[...pairChecks, ...imageProblems].map((c) => (
              <CheckLine key={c.name + c.message} check={c} />
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

function CheckLine({ check }: { check: Check }) {
  const style =
    check.level === 'error'
      ? 'text-destructive'
      : check.level === 'warning'
        ? 'text-amber-700 dark:text-amber-400'
        : 'text-muted-foreground'
  const prefix = check.level === 'error' ? 'Error: ' : check.level === 'warning' ? 'Note: ' : ''
  return (
    <li className={style}>
      {prefix}
      {check.message}
    </li>
  )
}

function FileSlot({
  label,
  file,
  report,
  disabled,
  onFile,
}: {
  label: string
  file: File | null
  report: ImageReport | null
  disabled: boolean
  onFile: (file: File | null) => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const info = report?.info

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (!disabled && event.dataTransfer.files[0]) onFile(event.dataTransfer.files[0])
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      className={`flex flex-col gap-2 rounded-lg border-2 border-dashed p-3 text-sm ${
        dragging ? 'border-primary bg-muted' : 'border-border'
      }`}
    >
      <span className="font-medium">{label}</span>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT}
        className="hidden"
        aria-label={`${label} image file`}
        onChange={(e) => onFile(e.target.files?.[0] ?? null)}
      />
      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          disabled={disabled}
          onClick={() => inputRef.current?.click()}
        >
          {file ? 'Change' : 'Choose file'}
        </Button>
        <span className="truncate text-muted-foreground" title={file?.name}>
          {file ? file.name : 'or drop it here'}
        </span>
      </div>
      {info && (
        <p className="text-xs text-muted-foreground">
          {MODALITY_LABELS[info.modality]} · {info.width}×{info.height} px
          {info.acquired ? ` · ${info.acquired}` : ' · date unknown'}
        </p>
      )}
      {report?.preview_png_base64 && (
        <img
          src={`data:image/png;base64,${report.preview_png_base64}`}
          alt={`Preview of the ${label.toLowerCase()} image`}
          className="aspect-square w-full rounded-md border object-cover"
        />
      )}
    </div>
  )
}
