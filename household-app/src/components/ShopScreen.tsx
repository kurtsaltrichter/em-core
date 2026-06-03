import { useMemo, useState } from 'react'
import { useStore } from '../hooks/useStore'
import * as db from '../lib/db'
import { qtyLabel } from '../lib/format'
import type { Item, Store } from '../lib/types'
import { EmptyState, Spinner } from './ui'

export function ShopScreen() {
  const { stores, items, dataReady, patchItemLocal } = useStore()

  // Only items a human explicitly flagged Out. Nothing else can ever appear.
  const onList = useMemo(
    () => items.filter((i) => i.on_list && !i.archived),
    [items],
  )

  if (!dataReady) return <Spinner label="Loading your list…" />

  return (
    <div className="px-4 pb-6">
      <Header count={onList.length} />
      {stores.map((store) => (
        <StoreSection
          key={store.id}
          store={store}
          items={onList.filter((i) => i.store_id === store.id)}
          onPatch={patchItemLocal}
        />
      ))}
    </div>
  )
}

function Header({ count }: { count: number }) {
  return (
    <div className="py-4">
      <h1 className="text-2xl font-bold tracking-tight">Shop</h1>
      <p className="text-sm text-slate-500">
        {count === 0
          ? 'Nothing needed right now.'
          : `${count} ${count === 1 ? 'item' : 'items'} flagged out.`}
      </p>
    </div>
  )
}

function StoreSection({
  store,
  items,
  onPatch,
}: {
  store: Store
  items: Item[]
  onPatch: (id: string, patch: Partial<Item>) => void
}) {
  const [clearing, setClearing] = useState(false)

  async function clearAll() {
    setClearing(true)
    // Optimistically remove all from the list locally.
    items.forEach((i) =>
      onPatch(i.id, { on_list: false, status: 'stocked', archived: i.is_one_off }),
    )
    try {
      await db.clearPurchasedForStore(items)
    } finally {
      setClearing(false)
    }
  }

  return (
    <section className="mb-6">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-400">
          {store.name}
        </h2>
        {items.length > 0 && (
          <button
            className="text-sm font-medium text-slate-500 active:text-slate-900 disabled:opacity-40"
            onClick={clearAll}
            disabled={clearing}
          >
            Clear all purchased
          </button>
        )}
      </div>

      {items.length === 0 ? (
        <EmptyState>Nothing needed at {store.name}.</EmptyState>
      ) : (
        <ul className="overflow-hidden rounded-3xl bg-white shadow-sm ring-1 ring-slate-200">
          {items.map((item) => (
            <ShopRow key={item.id} item={item} onPatch={onPatch} />
          ))}
        </ul>
      )}
    </section>
  )
}

function ShopRow({
  item,
  onPatch,
}: {
  item: Item
  onPatch: (id: string, patch: Partial<Item>) => void
}) {
  const [checking, setChecking] = useState(false)

  async function purchase() {
    setChecking(true)
    // Optimistic: drop it from the list at once for a snappy aisle experience.
    onPatch(item.id, {
      on_list: false,
      status: 'stocked',
      archived: item.is_one_off,
    })
    try {
      await db.markPurchased(item)
    } catch {
      // Realtime / next load will reconcile if this fails.
      setChecking(false)
    }
  }

  return (
    <li className="flex items-center gap-4 border-b border-slate-100 px-4 py-4 last:border-b-0">
      <button
        aria-label={`Mark ${item.name} purchased`}
        onClick={purchase}
        disabled={checking}
        className="flex h-9 w-9 flex-none items-center justify-center rounded-full border-2 border-slate-300 text-transparent transition active:scale-90 active:border-slate-900"
      >
        <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="3">
          <path d="M5 13l4 4L19 7" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
      <div className="min-w-0 flex-1">
        <p className="truncate text-lg font-medium text-slate-900">{item.name}</p>
        <p className="text-sm text-slate-400">
          {qtyLabel(item)}
          {item.is_one_off && <span className="ml-2 text-slate-400">· one-off</span>}
        </p>
      </div>
    </li>
  )
}
