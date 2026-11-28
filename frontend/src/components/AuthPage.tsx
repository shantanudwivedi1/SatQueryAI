import { useState, type FormEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ApiError } from '@/lib/api'
import { useAuth } from '@/lib/auth-context'

type Mode = 'login' | 'signup'
type Fields = { name: string; email: string; password: string; confirm: string }
type Errors = Partial<Record<keyof Fields, string>>

const EMAIL = /^[^@\s]+@[^@\s]+\.[^@\s]+$/
const MIN_PASSWORD = 8

// Same rules as the backend (api/auth.py), checked here first for quick feedback.
function validate(mode: Mode, f: Fields): Errors {
  const errors: Errors = {}
  if (mode === 'signup' && !f.name.trim()) errors.name = 'Enter your name.'
  if (!EMAIL.test(f.email.trim())) errors.email = 'Enter a valid email address.'
  if (mode === 'signup') {
    if (f.password.length < MIN_PASSWORD) errors.password = `Use at least ${MIN_PASSWORD} characters.`
    else if (f.password.length > 128) errors.password = 'Use at most 128 characters.'
    if (f.confirm !== f.password) errors.confirm = 'The passwords do not match.'
  } else if (!f.password) {
    errors.password = 'Enter your password.'
  }
  return errors
}

type Props = { mode: Mode; onSwitch: (mode: Mode) => void }

/** Login and Sign Up, one component with two modes. */
export function AuthPage({ mode, onSwitch }: Props) {
  const auth = useAuth()
  const [fields, setFields] = useState<Fields>({ name: '', email: '', password: '', confirm: '' })
  const [errors, setErrors] = useState<Errors>({})
  const [serverError, setServerError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const signup = mode === 'signup'

  const set = (key: keyof Fields) => (e: React.ChangeEvent<HTMLInputElement>) => {
    setFields((f) => ({ ...f, [key]: e.target.value }))
    setErrors((errs) => ({ ...errs, [key]: undefined }))
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const found = validate(mode, fields)
    setErrors(found)
    setServerError(null)
    if (Object.keys(found).length) return
    setSubmitting(true)
    try {
      if (signup) await auth.register(fields.name.trim(), fields.email.trim(), fields.password)
      else await auth.login(fields.email.trim(), fields.password)
      // On success the provider now has a user, and the app shows the dashboard.
    } catch (err) {
      setServerError(err instanceof ApiError ? err.message : 'Something went wrong. Please try again.')
    } finally {
      setSubmitting(false)
    }
  }

  const switchTo = (next: Mode) => {
    setErrors({})
    setServerError(null)
    setFields((f) => ({ ...f, password: '', confirm: '' }))
    onSwitch(next)
  }

  return (
    <main className="flex min-h-svh flex-col items-center justify-center gap-6 p-6">
      <div className="text-center">
        <h1 className="text-2xl font-semibold">SatQuery AI</h1>
        <p className="text-sm text-muted-foreground">Ask questions about satellite images.</p>
      </div>
      <Card className="w-full max-w-sm">
        <CardHeader>
          <CardTitle>{signup ? 'Create an account' : 'Log in'}</CardTitle>
          <CardDescription>
            {signup ? 'Sign up to analyse satellite images.' : 'Welcome back. Log in to continue.'}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form className="flex flex-col gap-4" onSubmit={submit} noValidate>
            {signup && (
              <Field label="Name" error={errors.name}>
                <input type="text" autoComplete="name" value={fields.name} onChange={set('name')}
                  disabled={submitting} className={inputClass(errors.name)} />
              </Field>
            )}
            <Field label="Email" error={errors.email}>
              <input type="email" autoComplete="email" value={fields.email} onChange={set('email')}
                disabled={submitting} className={inputClass(errors.email)} />
            </Field>
            <Field label="Password" error={errors.password}
              hint={signup ? `At least ${MIN_PASSWORD} characters.` : undefined}>
              <input type="password" autoComplete={signup ? 'new-password' : 'current-password'}
                value={fields.password} onChange={set('password')} disabled={submitting}
                className={inputClass(errors.password)} />
            </Field>
            {signup && (
              <Field label="Confirm password" error={errors.confirm}>
                <input type="password" autoComplete="new-password" value={fields.confirm}
                  onChange={set('confirm')} disabled={submitting} className={inputClass(errors.confirm)} />
              </Field>
            )}

            {serverError && (
              <p role="alert" className="rounded-md border border-destructive/40 bg-red-50 p-2 text-sm text-destructive dark:bg-red-950/30">
                {serverError}
              </p>
            )}

            <Button type="submit" disabled={submitting}>
              {submitting ? (signup ? 'Creating account…' : 'Logging in…') : signup ? 'Sign up' : 'Log in'}
            </Button>
          </form>
          <p className="mt-4 text-center text-sm text-muted-foreground">
            {signup ? 'Already have an account? ' : 'New here? '}
            <button type="button" className="font-medium text-foreground underline underline-offset-4"
              onClick={() => switchTo(signup ? 'login' : 'signup')}>
              {signup ? 'Log in' : 'Create an account'}
            </button>
          </p>
        </CardContent>
      </Card>
    </main>
  )
}

function inputClass(error?: string) {
  return `w-full rounded-md border bg-background px-3 py-2 text-sm ${error ? 'border-destructive' : 'border-input'}`
}

function Field({ label, error, hint, children }: {
  label: string
  error?: string
  hint?: string
  children: React.ReactNode
}) {
  return (
    <label className="flex flex-col gap-1.5 text-sm">
      <span className="font-medium">{label}</span>
      {children}
      {error ? <span className="text-destructive">{error}</span>
        : hint ? <span className="text-xs text-muted-foreground">{hint}</span> : null}
    </label>
  )
}
