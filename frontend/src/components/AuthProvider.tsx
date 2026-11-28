import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'

import * as api from '@/lib/api'
import { AuthContext, type AuthState } from '@/lib/auth-context'

/** Knows who is signed in. On load it asks the backend (GET /api/auth/me), so a page
 *  refresh keeps the user signed in via the HttpOnly session cookie; nothing about the
 *  session is stored in localStorage. */
export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthState['status']>('loading')
  const [user, setUser] = useState<api.User | null>(null)

  useEffect(() => {
    let cancelled = false
    api
      .getMe()
      .then((me) => !cancelled && setUser(me))
      .catch(() => !cancelled && setUser(null)) // backend down: show the login page
      .finally(() => !cancelled && setStatus('ready'))
    // A protected request answering 401 means the session ended: go back to login.
    api.setSessionExpiredHandler(() => setUser(null))
    return () => {
      cancelled = true
      api.setSessionExpiredHandler(null)
    }
  }, [])

  const login = useCallback(async (email: string, password: string) => {
    setUser(await api.login(email, password))
  }, [])

  const register = useCallback(async (name: string, email: string, password: string) => {
    setUser(await api.register(name, email, password))
  }, [])

  const logout = useCallback(async () => {
    try {
      await api.logout()
    } finally {
      setUser(null) // signed out locally even if the backend could not be reached
    }
  }, [])

  const value = useMemo(
    () => ({ status, user, login, register, logout }),
    [status, user, login, register, logout],
  )
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
