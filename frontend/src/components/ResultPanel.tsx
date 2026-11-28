import { Badge } from '@/components/ui/badge'
import type { AnalyzeResponse, AnalyzeStatus, Trace } from '@/lib/api'

const STATUS: Record<AnalyzeStatus, { label: string; tone: 'ok' | 'notice' | 'error' }> = {
  ok: { label: 'Answer', tone: 'ok' },
  invalid_input: { label: 'Image not usable', tone: 'notice' },
  unsupported_task: { label: 'Not supported yet', tone: 'notice' },
  needs_clarification: { label: 'Please rephrase', tone: 'notice' },
  model_unavailable: { label: 'Model unavailable', tone: 'error' },
  model_busy: { label: 'Model busy', tone: 'error' },
  inference_failed: { label: 'Model gave no usable answer', tone: 'error' },
  internal_error: { label: 'Internal error', tone: 'error' },
}

/** The orchestrator's reply: status, answer or message, model, caveats and the trace. */
export function ResultPanel({ result }: { result: AnalyzeResponse }) {
  // Unknown statuses (a newer backend) are shown as notices instead of crashing.
  const status = STATUS[result.status] ?? { label: result.status, tone: 'notice' as const }
  const toneClass = {
    ok: 'border-emerald-600/40 bg-emerald-50 dark:bg-emerald-950/30',
    notice: 'border-amber-600/40 bg-amber-50 dark:bg-amber-950/30',
    error: 'border-destructive/40 bg-red-50 dark:bg-red-950/30',
  }[status.tone]

  return (
    <div className="flex flex-col gap-4">
      <div className={`rounded-lg border p-4 ${toneClass}`}>
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium">{status.label}</span>
          {result.task_type && (
            <Badge variant="secondary">{result.task_type === 'caption' ? 'description' : 'question'}</Badge>
          )}
          {result.model?.is_mock && <Badge variant="destructive">MOCK</Badge>}
        </div>
        <p className="whitespace-pre-wrap">{result.answer ?? result.message ?? 'No answer.'}</p>
      </div>

      {result.model && (
        <p className="text-sm text-muted-foreground">
          Model: <span className="font-mono">{result.model.id}</span>
          {result.model.version ? ` (${result.model.version})` : ''} ·{' '}
          {result.model.adapted ? 'adapted to remote sensing' : 'general model, zero-shot'}
        </p>
      )}

      {result.caveats.length > 0 && (
        <ul className="list-disc pl-5 text-sm text-muted-foreground">
          {result.caveats.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      )}

      <TraceView trace={result.trace} />
    </div>
  )
}

const STEP_ICON = { ok: '✓', failed: '✗', skipped: '–' } as const

/** User-safe execution trace: steps, decisions and timings. The backend never includes
 *  model reasoning text, image data or server paths in it. */
function TraceView({ trace }: { trace: Trace }) {
  const { interpretation, routing, inference } = trace
  return (
    <details className="rounded-lg border p-4 text-sm" open>
      <summary className="cursor-pointer font-medium">
        Execution trace{trace.total_ms != null ? ` · ${(trace.total_ms / 1000).toFixed(1)} s total` : ''}
      </summary>

      <ol className="mt-3 flex flex-col gap-1">
        {trace.steps.map((s) => (
          <li key={s.name} className="flex gap-2">
            <span
              className={
                s.status === 'ok'
                  ? 'text-emerald-600'
                  : s.status === 'failed'
                    ? 'text-destructive'
                    : 'text-muted-foreground'
              }
            >
              {STEP_ICON[s.status]}
            </span>
            <span className="w-20 font-mono">{s.name}</span>
            <span className="text-muted-foreground">
              {s.status}
              {s.ms != null ? ` · ${s.ms < 1000 ? `${Math.round(s.ms)} ms` : `${(s.ms / 1000).toFixed(1)} s`}` : ''}
              {!s.required ? ' · optional' : ''}
              {s.error ? ` · ${s.error}` : ''}
            </span>
          </li>
        ))}
      </ol>

      <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
        {interpretation && (
          <>
            <dt className="text-muted-foreground">Understood as</dt>
            <dd>
              {interpretation.task_type ?? interpretation.unsupported_reason ?? 'unclear'}{' '}
              <span className="text-muted-foreground">
                ({interpretation.source === 'user' ? 'chosen by you' : `rule "${interpretation.rule}"`}
                {interpretation.matched ? `, matched "${interpretation.matched}"` : ''})
              </span>
            </dd>
          </>
        )}
        {trace.validation && (
          <>
            <dt className="text-muted-foreground">Image check</dt>
            <dd>
              {trace.validation.valid ? 'passed' : 'failed'}
              {trace.validation.modality ? ` · ${trace.validation.modality}` : ''}
              {trace.validation.warnings.length ? ` · ${trace.validation.warnings.length} note(s)` : ''}
            </dd>
          </>
        )}
        {routing && (
          <>
            <dt className="text-muted-foreground">Model choice</dt>
            <dd className="flex flex-col">
              {routing.candidates.map((c) => (
                <span key={c.id}>
                  {c.accepted ? '✓' : '✗'} <span className="font-mono">{c.id}</span>{' '}
                  <span className="text-muted-foreground">{c.reason}</span>
                </span>
              ))}
            </dd>
          </>
        )}
        {inference && (
          <>
            <dt className="text-muted-foreground">Model time</dt>
            <dd>
              {inference.timings.wall_s.toFixed(1)} s
              {inference.waited_for_model_s > 0.05
                ? ` (+ ${inference.waited_for_model_s.toFixed(1)} s waiting for the model)`
                : ''}{' '}
              <span className="text-muted-foreground">
                · {inference.timings.prompt_tokens} input / {inference.timings.output_tokens} output tokens
              </span>
            </dd>
          </>
        )}
      </dl>
    </details>
  )
}
