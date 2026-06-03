import { useMemo, useState } from 'react'
import { useStore } from '../hooks/useStore'
import * as db from '../lib/db'
import { parseBulk, type ParsedLine } from '../lib/parseBulk'
import { Button, Field, Spinner, inputClass } from './ui'

type Tab = 'single' | 'bulk'

export function AddScreen() {
  const { stores, household, dataReady } = useStore()
  const [tab, setTab] = useState<Tab>('single')

  if (!dataReady) return <Spinner />
  if (!household) return null

  return (
    <div className="px-4 pb-6">
      <div className="py-4">
        <h1 className="text-2xl font-bold tracking-tight">Add items</h1>
        <p className="text-sm text-slate-500">Staples rebuy when out. One-offs vanish after buying.</p>
      </div>

      <div className="mb-5 flex gap-2 rounded-2xl bg-slate-100 p-1">
        <TabButton active={tab === 'single'} onClick={() => setTab('single')}>
          Quick add
        </TabButton>
        <TabButton active={tab === 'bulk'} onClick={() => setTab('bulk')}>
          Bulk paste
        </TabButton>
      </div>

      {tab === 'single' ? <SingleAdd /> : <BulkAdd />}
      {stores.length === 0 && (
        <p className="mt-4 text-sm text-amber-600">
          Add a store in Settings first.
        </p>
      )}
    </div>
  )
}

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <button
      onClick={onClick}
      className={`flex-1 rounded-xl py-2.5 text-sm font-semibold transition ${
        active ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-500'
      }`}
    >
      {children}
    </button>
  )
}

function SingleAdd() {
  const { stores, household } = useStore()
  const [name, setName] = useState('')
  const [storeId, setStoreId] = useState('')
  const [qty, setQty] = useState('1')
  const [unit, setUnit] = useState('')
  const [oneOff, setOneOff] = useState(false)
  const [busy, setBusy] = useState(false)
  const [flash, setFlash] = useState<string | null>(null)

  const effectiveStore = storeId || stores[0]?.id || ''

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    if (!household || !effectiveStore || !name.trim()) return
    setBusy(true)
    try {
      await db.addItem(household.id, {
        name: name.trim(),
        store_id: effectiveStore,
        default_qty: Math.max(1, parseInt(qty, 10) || 1),
        unit: unit.trim() || null,
        is_one_off: oneOff,
      })
      setFlash(`Added "${name.trim()}"`)
      setName('')
      setUnit('')
      setQty('1')
      setOneOff(false)
      setTimeout(() => setFlash(null), 2000)
    } finally {
      setBusy(false)
    }
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-4">
      <Field label="Name">
        <input
          className={inputClass}
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Eggs"
          autoFocus
        />
      </Field>

      <Field label="Store">
        <select
          className={inputClass}
          value={effectiveStore}
          onChange={(e) => setStoreId(e.target.value)}
        >
          {stores.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </select>
      </Field>

      <div className="flex gap-3">
        <div className="w-28">
          <Field label="Default qty">
            <input
              className={inputClass}
              type="number"
              inputMode="numeric"
              min={1}
              value={qty}
              onChange={(e) => setQty(e.target.value)}
            />
          </Field>
        </div>
        <div className="flex-1">
          <Field label="Unit (optional)">
            <input
              className={inputClass}
              value={unit}
              onChange={(e) => setUnit(e.target.value)}
              placeholder="cartons"
            />
          </Field>
        </div>
      </div>

      <label className="flex items-center justify-between rounded-2xl bg-white px-4 py-3.5 shadow-sm ring-1 ring-slate-200">
        <span>
          <span className="block font-medium">One-off</span>
          <span className="text-sm text-slate-400">Buy once, then it's gone for good.</span>
        </span>
        <input
          type="checkbox"
          checked={oneOff}
          onChange={(e) => setOneOff(e.target.checked)}
          className="h-7 w-7 rounded-lg accent-slate-900"
        />
      </label>

      {flash && <p className="text-sm font-medium text-green-600">{flash}</p>}
      <Button type="submit" disabled={busy || !name.trim() || !effectiveStore}>
        {busy ? 'Adding…' : 'Add item'}
      </Button>
    </form>
  )
}

function BulkAdd() {
  const { stores, household } = useStore()
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [done, setDone] = useState<number | null>(null)

  const parsed: ParsedLine[] = useMemo(
    () => (text.trim() ? parseBulk(text, stores) : []),
    [text, stores],
  )
  const valid = parsed.filter((p) => p.item)
  const errors = parsed.filter((p) => p.error)

  async function submit() {
    if (!household || valid.length === 0) return
    setBusy(true)
    try {
      await db.addItems(
        household.id,
        valid.map((p) => p.item!),
      )
      setDone(valid.length)
      setText('')
      setTimeout(() => setDone(null), 3000)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm text-slate-500">
        One item per line: <code className="rounded bg-slate-100 px-1">Name, Store, Qty, Unit</code>.
        Only the name is required. Add <code className="rounded bg-slate-100 px-1">(one off)</code> at
        the end of a line to mark it a one-off.
      </p>
      <textarea
        className={`${inputClass} min-h-[180px] font-mono text-sm`}
        placeholder={'Eggs, Costco, 2, cartons\nFeta, Whole Foods\nShampoo, Target, 1, bottle\nBaby jacket, Target (one off)'}
        value={text}
        onChange={(e) => setText(e.target.value)}
        autoCapitalize="none"
        autoCorrect="off"
      />

      {parsed.length > 0 && (
        <div className="rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
          <p className="text-sm font-medium text-slate-600">
            {valid.length} ready{errors.length > 0 && `, ${errors.length} with problems`}
          </p>
          {errors.length > 0 && (
            <ul className="mt-2 space-y-1 text-sm text-red-600">
              {errors.map((e, i) => (
                <li key={i}>
                  {e.error}: <span className="text-slate-500">{e.raw}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {done !== null && (
        <p className="text-sm font-medium text-green-600">Added {done} items.</p>
      )}
      <Button onClick={submit} disabled={busy || valid.length === 0}>
        {busy ? 'Adding…' : `Add ${valid.length} item${valid.length === 1 ? '' : 's'}`}
      </Button>
    </div>
  )
}
