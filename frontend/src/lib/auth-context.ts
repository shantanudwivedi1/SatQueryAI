import { createContext, useContext } from 'react'

import type { User } from '@/lib/api'

export type AuthState = {
  /** "loading" until the backend has said whether the session cookie is valid. */
  status: 'loading' | 'ready'
  user: User | null
  login: (email: string, password: string) => Promise<void>
  register: (name: string, email: string, password: string) => Promise<void>
  logout: () => Promise<void>
}

export const AuthContext = createContext<AuthState | null>(null)

export function useAuth(): AuthState {
  const auth = useContext(AuthContext)
  if (!auth) throw new Error('useAuth must be used inside <AuthProvider>')
  return auth
}
