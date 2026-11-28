import { useCallback, useEffect, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'

// Same shape as HealthResponse in backend/satquery/main.py
type Health = {
  status: string
  service: string
  version: string
  time_utc: string
}

// What the page knows about the backend at any moment.
type HealthState =
  | { kind: 'checking' }
  | { kind: 'ok'; health: Health; latencyMs: number }
  | { kind: 'error'; message: string }

async function fetchHealth(): Promise<{ health: Health; latencyMs: number }> {
  const started = performance.now()
  // "/api/health" goes to the Vite dev server, which forwards it to FastAPI (see vite.config.ts)
  const response = await fetch('/api/health')
  if (!response.ok) {
    throw new Error(`Backend answered HTTP ${response.status}`)
  }
  const health = (await response.json()) as Health
  return { health, latencyMs: Math.round(performance.now() - started) }
}

export default function App() {
  const [state, setState] = useState<HealthState>({ kind: 'checking' })

  // Calls the backend and stores the outcome (success or the real error).
  const load = useCallback(async () => {
    try {
      const { health, latencyMs } = await fetchHealth()
      setState({ kind: 'ok', health, latencyMs })
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err)
      setState({ kind: 'error', message })
    }
  }, [])

  // Check once when the page opens (state already starts as "checking").
  useEffect(() => {
    void load()
  }, [load])

  // The button shows "checking…" again, then re-runs the same request.
  const check = () => {
    setState({ kind: 'checking' })
    void load()
  }

  return (
    <main className="mx-auto flex min-h-svh max-w-xl flex-col justify-center gap-6 p-6">
      <header>
        <h1 className="text-2xl font-semibold">SatQuery AI</h1>
        <p className="text-sm text-muted-foreground">Milestone M0: system check</p>
      </header>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-3">
            Backend
            <StatusBadge state={state} />
          </CardTitle>
          <CardDescription>Live result of GET /api/health</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-4 text-sm">
          {state.kind === 'ok' && (
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
              <dt className="text-muted-foreground">Service</dt>
              <dd>{state.health.service}</dd>
              <dt className="text-muted-foreground">Version</dt>
              <dd>{state.health.version}</dd>
              <dt className="text-muted-foreground">Server time (UTC)</dt>
              <dd>{state.health.time_utc}</dd>
              <dt className="text-muted-foreground">Round trip</dt>
              <dd>{state.latencyMs} ms</dd>
            </dl>
          )}
          {state.kind === 'error' && (
            <p className="text-destructive">
              Could not reach the backend: {state.message}. Is it running on port 8000?
            </p>
          )}
          <div>
            <Button variant="outline" onClick={() => void check()} disabled={state.kind === 'checking'}>
              Check again
            </Button>
          </div>
        </CardContent>
      </Card>
    </main>
  )
}

function StatusBadge({ state }: { state: HealthState }) {
  if (state.kind === 'checking') return <Badge variant="secondary">checking…</Badge>
  if (state.kind === 'ok') return <Badge>{state.health.status}</Badge>
  return <Badge variant="destructive">unreachable</Badge>
}
