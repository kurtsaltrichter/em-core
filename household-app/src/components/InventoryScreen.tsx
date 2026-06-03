import { useMemo, useState } from 'react'
import { useStore } from '../hooks/useStore'
import * as db from '../lib/db'
import { qtyLabel } from '../lib/format'
import type { Item, Store } from '../lib/types'
import { EmptyState, Spinner, inputClass } from './ui'

export function InventoryScreen() {
  const { stores, items, members, session, dataReady, patchItemLocal } = useStore()
  const [query, setQuery] = useState('')

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return items
    return items.filter((i) => i.name.toLowerCase().includes(q))
  }, [items, query])

  const nameByUser = useMemo(() => {
    const m = new Map<string, string>()
    members.forEach((mem) => m.set(mem.user_id, mem.display_name))
    return m
  }, [members])

  if (!dataReady) return <Spinner label="Loading inventory…" />

  return (
    <div className="px-4 pb-6">
      <div className="py-4">
        <h1 className="text-2xl font-bold tracking-tight">Inventory</h1>
        <p className="text-sm text-slate-500">{items.length} items</p>
      </div>

      <input
        className={`${inputClass} mb-5`}
        placeholder="Search items…"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        autoCapitalize="none"
        autoCorrect="off"
      />

      {stores.map((store) => (
        <StoreGroup
          key={store.id}
          store={store}
          items={filtered.filter((i) => i.store_id === store.id)}
          currentUserId={session?.user.id ?? ''}
          nameByUser={nameByUser}
          onPatch={patchItemLocal}
        />
      ))}

      {filtered.length === 0 && <EmptyState>No items match "{query}".</EmptyState>}
    </div>
  )
}

function StoreGroup({
  store,
  items,
  currentUserId,
  nameByUser,
  onPatch,
}: {
  store: Store
  items: Item[]
  currentUserId: string
  nameByUser: Map<string, string>
  onPatch: (id: string, patch: Partial<Item>) => void
}) {
  if (items.length === 0) return null
  return (
    <section className="mb-6">
      <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-slate-400">
        {store.name}
      </h2>
      <ul className="overflow-hidden rounded-3xl bg-white shadow-sm ring-1 ring-slate-200">
        {items.map((item) => (
          <InventoryRow
            key={item.id}
            item={item}
            currentUserId={currentUserId}
            nameByUser={nameByUser}
            onPatch={onPatch}
          />
        ))}
      </ul>
    </section>
  )
}

function InventoryRow({
  item,
  currentUserId,
  nameByUser,
  onPatch,
}: {
  item: Item
  currentUserId: string
  nameByUser: Map<string, string>
  onPatch: (id: string, patch: Partial<Item>) => void
}) {
  const isOut = item.status === 'out'

  async function toggle() {
    if (isOut) {
      onPatch(item.id, { status: 'stocked', on_list: false, flagged_by: null, flagged_at: null })
      await db.flagInStock(item.id)
    } else {
      onPatch(item.id, {
        status: 'out',
        on_list: true,
        flagged_by: currentUserId,
        flagged_at: new Date().toISOString(),
      })
      await db.flagOut(item.id, currentUserId)
    }
  }

  const flaggerName =
    isOut && item.flagged_by ? nameByUser.get(item.flagged_by) : undefined

  return (
    <li className="flex items-center gap-3 border-b border-slate-100 px-4 py-3.5 last:border-b-0">
      <div className="min-w-0 flex-1">
        <p className="truncate text-base font-medium text-slate-900">{item.name}</p>
        <p className="text-sm text-slate-400">
          {qtyLabel(item)}
          {item.is_one_off && <span className="ml-2">· one-off</span>}
          {flaggerName && (
            <span className="ml-2 text-amber-600">· {flaggerName} flagged this</span>
          )}
        </p>
      </div>
      <Toggle isOut={isOut} onToggle={toggle} />
    </li>
  )
}

function Toggle({ isOut, onToggle }: { isOut: boolean; onToggle: () => void }) {
  return (
    <button
      onClick={onToggle}
      role="switch"
      aria-checked={isOut}
      className={`flex-none rounded-full px-4 py-2 text-sm font-semibold transition active:scale-95 ${
        isOut
          ? 'bg-amber-500 text-white shadow-sm'
          : 'bg-slate-100 text-slate-500'
      }`}
    >
      {isOut ? 'Out' : 'In stock'}
    </button>
  )
}
