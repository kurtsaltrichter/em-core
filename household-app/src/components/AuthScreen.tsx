import { useState } from 'react'
import { supabase } from '../lib/supabase'
import { Button, Field, inputClass } from './ui'

export function AuthScreen() {
  const [email, setEmail] = useState('')
  const [sent, setSent] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function sendLink(e: React.FormEvent) {
    e.preventDefault()
    setBusy(true)
    setError(null)
    const { error } = await supabase.auth.signInWithOtp({
      email: email.trim(),
      options: { emailRedirectTo: window.location.origin },
    })
    setBusy(false)
    if (error) setError(error.message)
    else setSent(true)
  }

  return (
    <div className="mx-auto flex min-h-full max-w-md flex-col justify-center px-6 pb-safe-bottom pt-safe-top">
      <div className="mb-10 text-center">
        <h1 className="text-3xl font-bold tracking-tight">Household Inventory</h1>
        <p className="mt-2 text-base text-slate-500">
          Know what you're out of. Buy it once. No double buying.
        </p>
      </div>

      {sent ? (
        <div className="rounded-3xl bg-white p-6 text-center shadow-sm ring-1 ring-slate-200">
          <p className="text-lg font-semibold">Check your email</p>
          <p className="mt-2 text-slate-500">
            We sent a magic link to <span className="font-medium text-slate-700">{email}</span>.
            Tap it on this phone to sign in.
          </p>
          <button
            className="mt-4 text-sm font-medium text-slate-500 underline"
            onClick={() => setSent(false)}
          >
            Use a different email
          </button>
        </div>
      ) : (
        <form onSubmit={sendLink} className="flex flex-col gap-4">
          <Field label="Email">
            <input
              type="email"
              inputMode="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              className={inputClass}
            />
          </Field>
          {error && <p className="text-sm text-red-600">{error}</p>}
          <Button type="submit" disabled={busy || !email.trim()}>
            {busy ? 'Sending…' : 'Send magic link'}
          </Button>
        </form>
      )}
    </div>
  )
}
