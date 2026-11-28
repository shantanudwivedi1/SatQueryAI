import { useEffect, useState } from 'react'

import App from '@/App'
import { AuthPage } from '@/components/AuthPage'
import { useAuth } from '@/lib/auth-context'

// Three screens, chosen from the URL path and the login state (no router library):
//   /login, /signup  -> auth pages (signed-in users are sent to /)
//   anything else    -> the analysis dashboard (signed-out users are sent to /login)

type View = 'login' | 'signup' | 'dashboard'
const PATHS: Record<View, string> = { login: '/login', signup: '/signup', dashboard: '/' }

function usePath(): [string, (path: string) => void] {
  const [path, setPath] = useState(window.location.pathname)
  useEffect(() => {
    const onPop = () => setPath(window.location.pathname)
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])
  const navigate = (next: string) => {
    window.history.pushState(null, '', next)
    setPath(next)
  }
  return [path, navigate]
}

export default function Root() {
  const { status, user } = useAuth()
  const [path, navigate] = usePath()

  // Decide what to show from the login state; the URL is then corrected to match.
  const view: View = user ? 'dashboard' : path === '/signup' ? 'signup' : 'login'

  useEffect(() => {
    if (status === 'ready' && window.location.pathname !== PATHS[view]) {
      window.history.replaceState(null, '', PATHS[view])
    }
  }, [status, view])

  if (status === 'loading') {
    return (
      <main className="flex min-h-svh items-center justify-center p-6 text-sm text-muted-foreground">
        Checking your session…
      </main>
    )
  }
  if (view === 'dashboard') return <App />
  return <AuthPage key={view} mode={view} onSwitch={(mode) => navigate(PATHS[mode])} />
}
