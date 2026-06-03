import { useState } from 'react'
import { supabase } from '../lib/supabase'
import * as db from '../lib/db'
import { useStore } from '../hooks/useStore'
import { Button, Field, inputClass } from './ui'

type Mode = 'choose' | 'create' | 'join'

export function OnboardingScreen() {
  const { session, refreshHousehold } = useStore()
  const [mode, setMode] = useState<Mode>('choose')
  const [displayName, setDisplayName] = useState('')
  const [householdName, setHouseholdName] = useState('')
  const [code, setCode] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const defaultName = session?.user.email?.split('@')[0] ?? ''

  async function handleCreate(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await db.createHousehold(householdName.trim() || 'Our Home', displayName.trim() || defaultName)
      await refreshHousehold()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create household')
      setBusy(false)
    }
  }

  async function handleJoin(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await db.joinHousehold(code, displayName.trim() || defaultName)
      await refreshHousehold()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not join. Check the code.')
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto flex min-h-full max-w-md flex-col justify-center px-6 pb-safe-bottom pt-safe-top">
      <div className="mb-8 text-center">
        <h1 className="text-2xl font-bold tracking-tight">Set up your household</h1>
        <p className="mt-2 text-slate-500">Two taps to be in.</p>
      </div>

      {mode === 'choose' && (
        <div className="flex flex-col gap-3">
          <Button onClick={() => setMode('create')}>Create a household</Button>
          <Button variant="secondary" onClick={() => setMode('join')}>
            Join with an invite code
          </Button>
          <button
            className="mt-6 text-sm font-medium text-slate-400 underline"
            onClick={() => supabase.auth.signOut()}
          >
            Sign out
          </button>
        </div>
      )}

      {mode === 'create' && (
        <form onSubmit={handleCreate} className="flex flex-col gap-4">
          <Field label="Your name">
            <input
              className={inputClass}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder={defaultName}
              autoComplete="name"
            />
          </Field>
          <Field label="Household name">
            <input
              className={inputClass}
              value={householdName}
              onChange={(e) => setHouseholdName(e.target.value)}
              placeholder="Our Home"
            />
          </Field>
          {error && <p className="text-sm text-red-600">{error}</p>}
          <Button type="submit" disabled={busy}>
            {busy ? 'Creating…' : 'Create household'}
          </Button>
          <button type="button" className="text-sm text-slate-400 underline" onClick={() => setMode('choose')}>
            Back
          </button>
        </form>
      )}

      {mode === 'join' && (
        <form onSubmit={handleJoin} className="flex flex-col gap-4">
          <Field label="Your name">
            <input
              className={inputClass}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder={defaultName}
              autoComplete="name"
            />
          </Field>
          <Field label="Invite code">
            <input
              className={`${inputClass} text-center text-2xl font-bold uppercase tracking-[0.3em]`}
              value={code}
              onChange={(e) => setCode(e.target.value.toUpperCase().slice(0, 6))}
              placeholder="ABC123"
              autoCapitalize="characters"
              autoComplete="off"
            />
          </Field>
          {error && <p className="text-sm text-red-600">{error}</p>}
          <Button type="submit" disabled={busy || code.length < 6}>
            {busy ? 'Joining…' : 'Join household'}
          </Button>
          <button type="button" className="text-sm text-slate-400 underline" onClick={() => setMode('choose')}>
            Back
          </button>
        </form>
      )}
    </div>
  )
}
