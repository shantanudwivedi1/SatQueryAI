import { EvidencePanel } from '@/components/EvidencePanel'
import { OpticalSarPanel } from '@/components/OpticalSarPanel'
import { Badge } from '@/components/ui/badge'
import type { AnalyzeResponse, AnalyzeStatus, TaskType, Trace } from '@/lib/api'

const TASK_LABEL: Record<TaskType, string> = {
  vqa_single: 'question',
  caption: 'description',
  change_detect: 'change: measured',
  change_describe: 'change: description',
  cross_modal: 'optical + radar: measured',
}
// The backend appends the change map's numbers to a model's change description.
const MEASURED_MARK = '\n\nMeasured by the change map:'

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

type Previews = {
  before: string | null
  after: string | null
  optical: string | null
  radar: string | null
}
const NO_PREVIEWS: Previews = { before: null, after: null, optical: null, radar: null }
/** Answers that come from a measuring tool, not from a model. */
const TOOL_NOTE: Partial<Record<TaskType, string>> = {
  change_detect: 'classical change detector (no AI model)',
  cross_modal: 'optical and radar measurements (no AI model)',
}

/** The orchestrator's reply: status, answer or message, model, caveats and the trace. */
export function ResultPanel({ result, previews }: { result: AnalyzeResponse; previews?: Previews }) {
  // Unknown statuses (a newer backend) are shown as notices instead of crashing.
  const status = STATUS[result.status] ?? { label: result.status, tone: 'notice' as const }
  const toneClass = {
    ok: 'border-emerald-600/40 bg-emerald-50 dark:bg-emerald-950/30',
    notice: 'border-amber-600/40 bg-amber-50 dark:bg-amber-950/30',
    error: 'border-destructive/40 bg-red-50 dark:bg-red-950/30',
  }[status.tone]
  const text = result.answer ?? result.message ?? 'No answer.'
  const cut = text.indexOf(MEASURED_MARK)
  const modelText = cut >= 0 ? text.slice(0, cut) : text
  const measured = cut >= 0 ? text.slice(cut + 2) : null
  const toolNote = result.task_type ? TOOL_NOTE[result.task_type] : undefined

  return (
    <div className="flex flex-col gap-4">
      <div className={`rounded-lg border p-4 ${toneClass}`}>
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium">{status.label}</span>
          {result.task_type && result.status === 'ok' && (
            <Badge variant="secondary">{TASK_LABEL[result.task_type] ?? result.task_type}</Badge>
          )}
          {result.model?.is_mock && <Badge variant="destructive">MOCK</Badge>}
        </div>
        <p className="whitespace-pre-wrap">{modelText}</p>
        {measured && (
          <p className="mt-3 border-t pt-2 text-sm font-medium">{measured}</p>
        )}
      </div>

      {result.evidence && (
        <EvidencePanel evidence={result.evidence} previews={previews ?? NO_PREVIEWS} />
      )}
      {result.optical_sar && (
        <OpticalSarPanel
          key={result.request_id}
          evidence={result.optical_sar}
          previews={previews ?? NO_PREVIEWS}
        />
      )}

      {result.model && (
        <p className="text-sm text-muted-foreground">
          {toolNote ? 'Tool' : 'Model'}: <span className="font-mono">{result.model.id}</span>
          {result.model.version ? ` (${result.model.version})` : ''} ·{' '}
          {toolNote ??
            (result.model.adapted ? 'adapted to remote sensing' : 'general model, zero-shot')}
        </p>
      )}

      {result.caveats.length > 0 && (
        <div className="flex flex-col gap-1 text-sm text-muted-foreground">
          <h3 className="font-medium">Please note</h3>
          <ul className="list-disc pl-5">
            {result.caveats.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </div>
      )}

      <TraceView trace={result.trace} />
    </div>
  )
}

const STEP_ICON = { ok: '✓', failed: '✗', skipped: '–' } as const

/** User-safe execution trace: steps, decisions and timings. The backend never includes
 *  model reasoning text, image data or server paths in it. */
function TraceView({ trace }: { trace: Trace }) {
  const { interpretation, inference } = trace
  // Since M5.2 a request can need several tools/models; older replies have only `routing`.
  const routes = trace.routes?.length ? trace.routes : trace.routing ? [trace.routing] : []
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
              {interpretation.task_type ?? interpretation.unsupported_reason ?? 'unclear'}
              {interpretation.topic ? ` · ${interpretation.topic}` : ''}{' '}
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
        {routes.map((route) => (
          <div key={route.capability} className="contents">
            <dt className="text-muted-foreground">
              {routes.length > 1 ? `Choice for ${route.capability}` : 'Model choice'}
            </dt>
            <dd className="flex flex-col">
              {route.candidates
                .filter((c) => c.accepted || !c.reason.startsWith('cannot do'))
                .map((c) => (
                  <span key={c.id}>
                    {c.accepted ? '✓' : '✗'} <span className="font-mono">{c.id}</span>{' '}
                    <span className="text-muted-foreground">{c.reason}</span>
                  </span>
                ))}
            </dd>
          </div>
        ))}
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
