import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { useAuth } from '@/lib/auth-context'

/** Signed-in user's name and a Log out button, shown in the dashboard header. */
export function UserMenu() {
  const { user, logout } = useAuth()
  const [busy, setBusy] = useState(false)
  if (!user) return null
  return (
    <div className="flex items-center gap-2 text-sm">
      <span className="text-muted-foreground" title={user.email}>
        {user.name}
      </span>
      <Button
        variant="outline"
        size="sm"
        disabled={busy}
        onClick={() => {
          setBusy(true)
          void logout() // the app returns to the login page when the user is cleared
        }}
      >
        {busy ? 'Logging out…' : 'Log out'}
      </Button>
    </div>
  )
}
