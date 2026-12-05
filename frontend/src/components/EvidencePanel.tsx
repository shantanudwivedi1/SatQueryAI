import { useState } from 'react'

import type { ChangeEvidence } from '@/lib/api'

type View = 'before' | 'after' | 'change'
type Props = {
  evidence: ChangeEvidence
  /** Backend-rendered previews of the earlier and later image (from pair validation). */
  previews: { before: string | null; after: string | null }
}

function areaText(area: number | null, pixels: number): string {
  if (area === null) return `${pixels.toLocaleString()} px`
  return area >= 10_000 ? `${(area / 1e6).toFixed(2)} km²` : `${Math.round(area).toLocaleString()} m²`
}

/** The change detector's measurements: numbers, Before / After / Change-map views, regions.
 *  Everything here comes from the classical detector, not from the language model. */
export function EvidencePanel({ evidence, previews }: Props) {
  const [view, setView] = useState<View>('change')
  const pct = (evidence.changed_fraction * 100).toFixed(1)
  const images: Record<View, string | null> = {
    before: previews.before,
    after: previews.after,
    change: evidence.change_map_png_base64,
  }
  const labels: Record<View, string> = { before: 'Before', after: 'After', change: 'Change map' }

  return (
    <section className="flex flex-col gap-4 rounded-lg border p-4" aria-label="Change evidence">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-medium">Change map (measured, no AI model)</h3>
        <span className="text-xs text-muted-foreground">
          {evidence.before ?? 'date unknown'} → {evidence.after ?? 'date unknown'}
          {evidence.order_from === 'upload order' ? ' (order taken from upload)' : ' (ordered by date)'}
        </span>
      </div>

      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        <Stat label="Area changed" value={`${pct}%`} />
        <Stat label="Changed regions" value={evidence.region_count.toLocaleString()} />
        <Stat
          label="Largest region"
          value={
            evidence.largest_regions[0]
              ? areaText(evidence.largest_regions[0].area_m2, evidence.largest_regions[0].pixels)
              : '—'
          }
        />
      </dl>

      <div className="flex flex-col gap-2">
        <div role="tablist" aria-label="Image view" className="flex gap-1 self-start rounded-md bg-muted p-1">
          {(Object.keys(labels) as View[]).map((v) => (
            <button
              key={v}
              type="button"
              role="tab"
              aria-selected={view === v}
              disabled={!images[v]}
              onClick={() => setView(v)}
              className={`rounded px-3 py-1 text-sm ${
                view === v ? 'bg-background font-medium shadow-sm' : 'text-muted-foreground'
              } disabled:opacity-40`}
            >
              {labels[v]}
            </button>
          ))}
        </div>
        {images[view] ? (
          <img
            src={`data:image/png;base64,${images[view]}`}
            alt={
              view === 'change'
                ? 'Later image in grey with changed areas marked in red'
                : `${labels[view]} image`
            }
            className="max-h-[28rem] w-full rounded-md border object-contain"
          />
        ) : (
          <p className="text-sm text-muted-foreground">No image available for this view.</p>
        )}
        {view === 'change' && (
          <p className="text-xs text-muted-foreground">Red = pixels the detector marked as changed.</p>
        )}
      </div>

      {evidence.largest_regions.length > 0 && (
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-muted-foreground">
              <th className="py-1 font-medium">Largest changed regions</th>
              <th className="py-1 font-medium">Area</th>
              <th className="py-1 font-medium">Position</th>
            </tr>
          </thead>
          <tbody>
            {evidence.largest_regions.map((r, i) => (
              <tr key={i} className="border-t">
                <td className="py-1">#{i + 1}</td>
                <td className="py-1">{areaText(r.area_m2, r.pixels)}</td>
                <td className="py-1">{r.position}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md bg-muted px-3 py-2">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="text-lg font-semibold">{value}</dd>
    </div>
  )
}
