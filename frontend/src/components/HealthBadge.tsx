import { useEffect, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { getHealth } from '@/lib/api'

type State = 'checking' | 'ok' | 'down'

/** Small backend status indicator, checked on load and every 30 s. */
export function HealthBadge() {
  const [state, setState] = useState<State>('checking')

  useEffect(() => {
    let cancelled = false
    const check = () =>
      getHealth()
        .then(() => !cancelled && setState('ok'))
        .catch(() => !cancelled && setState('down'))
    void check()
    const timer = window.setInterval(check, 30_000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [])

  if (state === 'checking') return <Badge variant="secondary">backend: checking…</Badge>
  if (state === 'ok') return <Badge variant="outline">backend: ok</Badge>
  return <Badge variant="destructive">backend: unreachable</Badge>
}
