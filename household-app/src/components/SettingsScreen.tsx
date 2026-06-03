import { useState } from 'react'
import { supabase } from '../lib/supabase'
import { useStore } from '../hooks/useStore'
import * as db from '../lib/db'
import type { Store } from '../lib/types'
import { Button, inputClass } from './ui'

export function SettingsScreen() {
  const { household, members, stores, refreshStores } = useStore()
  if (!household) return null

  return (
    <div className="px-4 pb-6">
      <div className="py-4">
        <h1 className="text-2xl font-bold tracking-tight">Settings</h1>
        <p className="text-sm text-slate-500">{household.name}</p>
      </div>

      <InviteCard code={household.invite_code} />
      <MembersCard members={members} />
      <StoresCard stores={stores} householdId={household.id} onChange={refreshStores} />

      <button
        className="mt-8 w-full rounded-2xl bg-white py-3.5 font-semibold text-red-600 shadow-sm ring-1 ring-slate-200 active:scale-[0.98]"
        onClick={() => supabase.auth.signOut()}
      >
        Sign out
      </button>
    </div>
  )
}

function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mb-5">
      <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">{title}</h2>
      <div className="overflow-hidden rounded-3xl bg-white shadow-sm ring-1 ring-slate-200">
        {children}
      </div>
    </section>
  )
}

function InviteCard({ code }: { code: string }) {
  const [copied, setCopied] = useState(false)
  async function copy() {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      /* clipboard not available; the code is shown anyway */
    }
  }
  return (
    <Card title="Invite">
      <button onClick={copy} className="flex w-full items-center justify-between px-4 py-4 text-left active:bg-slate-50">
        <span>
          <span className="block text-sm text-slate-500">Share this code to add your partner</span>
          <span className="block text-2xl font-bold tracking-[0.3em]">{code}</span>
        </span>
        <span className="text-sm font-medium text-slate-500">{copied ? 'Copied!' : 'Copy'}</span>
      </button>
    </Card>
  )
}

function MembersCard({ members }: { members: { user_id: string; display_name: string }[] }) {
  return (
    <Card title="Members">
      <ul>
        {members.map((m) => (
          <li key={m.user_id} className="border-b border-slate-100 px-4 py-3.5 last:border-b-0">
            <span className="font-medium">{m.display_name}</span>
          </li>
        ))}
      </ul>
    </Card>
  )
}

function StoresCard({
  stores,
  householdId,
  onChange,
}: {
  stores: Store[]
  householdId: string
  onChange: () => Promise<void>
}) {
  const [newName, setNewName] = useState('')
  const [busy, setBusy] = useState(false)

  async function add() {
    if (!newName.trim()) return
    setBusy(true)
    try {
      const maxOrder = stores.reduce((m, s) => Math.max(m, s.sort_order), 0)
      await db.addStore(householdId, newName.trim(), maxOrder + 1)
      setNewName('')
      await onChange()
    } finally {
      setBusy(false)
    }
  }

  async function rename(store: Store) {
    const name = window.prompt('Rename store', store.name)
    if (name && name.trim() && name.trim() !== store.name) {
      await db.renameStore(store.id, name.trim())
      await onChange()
    }
  }

  async function move(index: number, dir: -1 | 1) {
    const target = stores[index + dir]
    const current = stores[index]
    if (!target) return
    // Swap sort orders.
    await db.setStoreOrder(current.id, target.sort_order)
    await db.setStoreOrder(target.id, current.sort_order)
    await onChange()
  }

  return (
    <Card title="Stores">
      <ul>
        {stores.map((store, i) => (
          <li key={store.id} className="flex items-center gap-2 border-b border-slate-100 px-4 py-3 last:border-b-0">
            <button onClick={() => rename(store)} className="flex-1 text-left font-medium active:text-slate-500">
              {store.name}
            </button>
            <button
              onClick={() => move(i, -1)}
              disabled={i === 0}
              aria-label="Move up"
              className="rounded-lg px-2 py-1 text-slate-400 active:bg-slate-100 disabled:opacity-30"
            >
              ↑
            </button>
            <button
              onClick={() => move(i, 1)}
              disabled={i === stores.length - 1}
              aria-label="Move down"
              className="rounded-lg px-2 py-1 text-slate-400 active:bg-slate-100 disabled:opacity-30"
            >
              ↓
            </button>
          </li>
        ))}
      </ul>
      <div className="flex gap-2 p-3">
        <input
          className={inputClass}
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          placeholder="Add a store"
        />
        <Button variant="secondary" onClick={add} disabled={busy || !newName.trim()} className="px-4">
          Add
        </Button>
      </div>
    </Card>
  )
}
