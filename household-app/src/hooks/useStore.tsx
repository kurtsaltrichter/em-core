import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import type { Session } from '@supabase/supabase-js'
import { supabase } from '../lib/supabase'
import * as db from '../lib/db'
import type { Household, HouseholdMember, Item, Store } from '../lib/types'

interface StoreState {
  session: Session | null
  authReady: boolean

  household: Household | null
  members: HouseholdMember[]
  stores: Store[]
  items: Item[]
  dataReady: boolean

  refreshHousehold: () => Promise<void>
  refreshStores: () => Promise<void>
  /** Apply an optimistic local patch to an item before the server confirms. */
  patchItemLocal: (id: string, patch: Partial<Item>) => void
}

const Ctx = createContext<StoreState | null>(null)

export function StoreProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null)
  const [authReady, setAuthReady] = useState(false)

  const [household, setHousehold] = useState<Household | null>(null)
  const [members, setMembers] = useState<HouseholdMember[]>([])
  const [stores, setStores] = useState<Store[]>([])
  const [items, setItems] = useState<Item[]>([])
  const [dataReady, setDataReady] = useState(false)

  // --- Auth session ---
  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session)
      setAuthReady(true)
    })
    const { data: sub } = supabase.auth.onAuthStateChange((_event, s) => {
      setSession(s)
    })
    return () => sub.subscription.unsubscribe()
  }, [])

  const refreshHousehold = useCallback(async () => {
    if (!session) {
      setHousehold(null)
      setMembers([])
      return
    }
    const households = await db.getMyHouseholds()
    const current = households[0] ?? null
    setHousehold(current)
    if (current) setMembers(await db.getMembers(current.id))
    else setMembers([])
  }, [session])

  const refreshStores = useCallback(async () => {
    if (!household) return
    setStores(await db.getStores(household.id))
  }, [household])

  // --- Load household whenever the session changes ---
  useEffect(() => {
    if (!authReady) return
    setDataReady(false)
    refreshHousehold().finally(() => {
      // dataReady is finalized once items load (below) or there is no household.
    })
  }, [authReady, session, refreshHousehold])

  // --- Load stores + items whenever the household changes ---
  useEffect(() => {
    let cancelled = false
    if (!household) {
      setStores([])
      setItems([])
      setDataReady(!!session ? true : false)
      return
    }
    setDataReady(false)
    Promise.all([db.getStores(household.id), db.getItems(household.id)]).then(
      ([s, i]) => {
        if (cancelled) return
        setStores(s)
        setItems(i)
        setDataReady(true)
      },
    )
    return () => {
      cancelled = true
    }
  }, [household, session])

  // --- Realtime: keep both phones in sync on every item change ---
  const householdId = household?.id
  const itemsRef = useRef(items)
  itemsRef.current = items

  useEffect(() => {
    if (!householdId) return
    const channel = supabase
      .channel(`items:${householdId}`)
      .on(
        'postgres_changes',
        {
          event: '*',
          schema: 'public',
          table: 'items',
          filter: `household_id=eq.${householdId}`,
        },
        (payload) => {
          setItems((prev) => {
            if (payload.eventType === 'DELETE') {
              return prev.filter((i) => i.id !== (payload.old as Item).id)
            }
            const row = payload.new as Item
            // Archived items drop out of the active working set entirely.
            if (row.archived) return prev.filter((i) => i.id !== row.id)
            const idx = prev.findIndex((i) => i.id === row.id)
            if (idx === -1) return [...prev, row].sort((a, b) => a.name.localeCompare(b.name))
            const next = prev.slice()
            next[idx] = row
            return next
          })
        },
      )
      // Stores can change on the other phone too (add / rename / reorder).
      .on(
        'postgres_changes',
        { event: '*', schema: 'public', table: 'stores', filter: `household_id=eq.${householdId}` },
        () => {
          db.getStores(householdId).then(setStores)
        },
      )
      .subscribe()

    return () => {
      supabase.removeChannel(channel)
    }
  }, [householdId])

  const patchItemLocal = useCallback((id: string, patch: Partial<Item>) => {
    setItems((prev) => {
      const next = prev.map((i) => (i.id === id ? { ...i, ...patch } : i))
      // Drop locally-archived items immediately for snappy UI.
      return next.filter((i) => !i.archived)
    })
  }, [])

  const value = useMemo<StoreState>(
    () => ({
      session,
      authReady,
      household,
      members,
      stores,
      items,
      dataReady,
      refreshHousehold,
      refreshStores,
      patchItemLocal,
    }),
    [session, authReady, household, members, stores, items, dataReady, refreshHousehold, refreshStores, patchItemLocal],
  )

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export function useStore(): StoreState {
  const ctx = useContext(Ctx)
  if (!ctx) throw new Error('useStore must be used within StoreProvider')
  return ctx
}
