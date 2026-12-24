import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import type { OpticalSarEvidence, TopicEvidence } from '@/lib/api'

type Props = {
  evidence: OpticalSarEvidence
  /** Backend-rendered previews (from pair validation), sorted by sensor. */
  previews: { optical: string | null; radar: string | null }
}

const TITLE = { water: 'Water', vegetation: 'Vegetation' } as const

/** The optical + radar tool's measurements: maps with a colour legend and areas per sensor.
 *  Everything here is measured from the images; no language model is involved. */
export function OpticalSarPanel({ evidence, previews }: Props) {
  const [view, setView] = useState<string>(evidence.topics[0].topic)
  const topic = evidence.topics.find((t) => t.topic === view)
  const views = [
    ...evidence.topics.map((t) => ({
      id: t.topic as string,
      label: `${TITLE[t.topic]} map`,
      image: t.map_png_base64 as string | null,
    })),
    { id: 'optical', label: 'Optical image', image: previews.optical },
    { id: 'radar', label: 'Radar image', image: previews.radar },
  ]
  const image = views.find((v) => v.id === view)?.image ?? null

  return (
    <section
      className="flex flex-col gap-4 rounded-lg border p-4"
      aria-label="Optical and radar evidence"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-medium">Optical + radar maps (measured, no AI model)</h3>
        <span className="text-xs text-muted-foreground">
          Optical {evidence.optical_date ?? 'date unknown'} · Radar{' '}
          {evidence.radar_date ?? 'date unknown'}
        </span>
      </div>

      <div className="flex flex-col gap-2">
        <div
          role="tablist"
          aria-label="Map view"
          className="flex flex-wrap gap-1 self-start rounded-md bg-muted p-1"
        >
          {views.map((v) => (
            <button
              key={v.id}
              type="button"
              role="tab"
              aria-selected={view === v.id}
              disabled={!v.image}
              onClick={() => setView(v.id)}
              className={`rounded px-3 py-1 text-sm ${
                view === v.id ? 'bg-background font-medium shadow-sm' : 'text-muted-foreground'
              } disabled:opacity-40`}
            >
              {v.label}
            </button>
          ))}
        </div>
        {image ? (
          <img
            src={`data:image/png;base64,${image}`}
            alt={topic ? mapAlt(topic) : `${view === 'optical' ? 'Optical' : 'Radar'} image`}
            className="max-h-[28rem] w-full rounded-md border object-contain"
          />
        ) : (
          <p className="text-sm text-muted-foreground">No image available for this view.</p>
        )}
        {topic && (
          <Legend topic={topic} partial={evidence.compared_pixels < evidence.total_pixels} />
        )}
        {topic?.experimental_radar && (
          <p className="text-sm text-destructive">
            The radar part of this map is experimental. Rely on the optical map where the sky is clear.
          </p>
        )}
        {!topic && (
          <p className="text-xs text-muted-foreground">
            The whole uploaded image; the maps cover only the optical image’s overlap with the radar.
          </p>
        )}
      </div>

      {/* Under a map only its own numbers; under an image, all of them. */}
      {(topic ? [topic] : evidence.topics).map((t) => (
        <TopicTable key={t.topic} topic={t} pixelArea={evidence.pixel_area_m2} />
      ))}
    </section>
  )
}

function mapAlt(topic: TopicEvidence): string {
  return `${TITLE[topic.topic]} map: ${Object.keys(topic.legend).join(', ') || 'nothing found'}`
}

function Legend({ topic, partial }: { topic: TopicEvidence; partial: boolean }) {
  const entries = Object.entries(topic.legend)
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {entries.map(([label, colour]) => (
        <span key={label} className="flex items-center gap-1.5">
          <span
            aria-hidden
            className="size-3 rounded-sm border border-black/20"
            style={{ backgroundColor: colour }}
          />
          {label}
        </span>
      ))}
      <span>
        {entries.length
          ? `grey = no ${topic.topic} seen${partial ? ', or no data in one image' : ''}`
          : `No ${topic.topic} found.`}
      </span>
    </div>
  )
}

function TopicTable({ topic, pixelArea }: { topic: TopicEvidence; pixelArea: number | null }) {
  const c = topic.counts
  const rows: [string, number | null | undefined][] = [
    ['Optical, total', topic.optical_pixels],
    ['Radar, total', topic.radar_pixels],
    ['Both sensors', c?.both],
    ['Only optical', c?.optical_only],
    ['Only radar', c?.sar_only],
  ]
  // Seen by one sensor where the other has no data: not part of the comparison above.
  const outside: [string, number][] = c
    ? [
        ['Radar, where optical has no data', c.sar_without_optical],
        ['Optical, where radar has no data', c.optical_without_sar],
      ]
    : []
  return (
    <div className="flex flex-col gap-2">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-muted-foreground">
            <th className="py-1 font-medium">
              {TITLE[topic.topic]}{' '}
              {topic.experimental_radar && <Badge variant="destructive">radar: experimental</Badge>}
            </th>
            <th className="py-1 text-right font-medium">Area</th>
            <th className="py-1 text-right font-medium">Share*</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(
            ([label, pixels]) =>
              pixels != null && (
                <tr key={label} className="border-t">
                  <td className="py-1">{label}</td>
                  <td className="py-1 text-right whitespace-nowrap tabular-nums">{areaText(pixels, pixelArea)}</td>
                  <td className="py-1 text-right whitespace-nowrap tabular-nums">
                    {((100 * pixels) / Math.max(1, topic.area_pixels)).toFixed(1)}%
                  </td>
                </tr>
              ),
          )}
          {outside.map(
            ([label, pixels]) =>
              pixels > 0 && (
                <tr key={label} className="border-t text-muted-foreground">
                  <td className="py-1">{label}</td>
                  <td className="py-1 text-right whitespace-nowrap tabular-nums">{areaText(pixels, pixelArea)}</td>
                  <td className="py-1 text-right">not compared</td>
                </tr>
              ),
          )}
        </tbody>
      </table>
      <p className="text-xs text-muted-foreground">
        * of the area {c ? 'where both images have data' : 'where the image has data'}
      </p>
      {topic.overlap != null && (
        <p className="text-sm">
          Overlap of the two {topic.topic} maps:{' '}
          <span className="font-semibold">{topic.overlap.toFixed(2)}</span>{' '}
          <span className="text-muted-foreground">
            (1 = identical, 0 = none). This is agreement, not accuracy.
          </span>
        </p>
      )}
    </div>
  )
}

function areaText(pixels: number, pixelArea: number | null): string {
  if (pixelArea === null) return `${pixels.toLocaleString()} px`
  const m2 = pixels * pixelArea
  return m2 >= 10_000 || m2 === 0
    ? `${(m2 / 1e6).toFixed(2)} km²`
    : `${Math.round(m2).toLocaleString()} m²`
}
