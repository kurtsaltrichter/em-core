import { supabase } from './supabase'
import type { Household, HouseholdMember, Item, Store } from './types'

/**
 * All database access lives here so the screens stay declarative. Every write
 * respects the one principle of the app: items only ever reach a shopping list
 * because a human flagged them Out. Nothing here ever creates list entries on
 * a schedule, a recommendation, or any automatic trigger.
 */

// ---- Household membership -------------------------------------------------

export async function getMyHouseholds(): Promise<Household[]> {
  const { data, error } = await supabase
    .from('households')
    .select('*')
    .order('created_at', { ascending: true })
  if (error) throw error
  return data ?? []
}

export async function getMembers(householdId: string): Promise<HouseholdMember[]> {
  const { data, error } = await supabase
    .from('household_members')
    .select('*')
    .eq('household_id', householdId)
    .order('created_at', { ascending: true })
  if (error) throw error
  return data ?? []
}

/** Create a household (server seeds invite code + the three default stores). */
export async function createHousehold(
  name: string,
  displayName: string,
): Promise<Household> {
  const { data, error } = await supabase.rpc('create_household', {
    p_name: name,
    p_display_name: displayName,
  })
  if (error) throw error
  return data as Household
}

/** Join an existing household by its 6-character invite code. */
export async function joinHousehold(
  code: string,
  displayName: string,
): Promise<Household> {
  const { data, error } = await supabase.rpc('join_household', {
    p_code: code.trim().toUpperCase(),
    p_display_name: displayName,
  })
  if (error) throw error
  return data as Household
}

// ---- Stores ---------------------------------------------------------------

export async function getStores(householdId: string): Promise<Store[]> {
  const { data, error } = await supabase
    .from('stores')
    .select('*')
    .eq('household_id', householdId)
    .order('sort_order', { ascending: true })
    .order('name', { ascending: true })
  if (error) throw error
  return data ?? []
}

export async function addStore(
  householdId: string,
  name: string,
  sortOrder: number,
): Promise<Store> {
  const { data, error } = await supabase
    .from('stores')
    .insert({ household_id: householdId, name, sort_order: sortOrder })
    .select()
    .single()
  if (error) throw error
  return data as Store
}

export async function renameStore(storeId: string, name: string): Promise<void> {
  const { error } = await supabase.from('stores').update({ name }).eq('id', storeId)
  if (error) throw error
}

export async function setStoreOrder(storeId: string, sortOrder: number): Promise<void> {
  const { error } = await supabase
    .from('stores')
    .update({ sort_order: sortOrder })
    .eq('id', storeId)
  if (error) throw error
}

// ---- Items ----------------------------------------------------------------

export async function getItems(householdId: string): Promise<Item[]> {
  const { data, error } = await supabase
    .from('items')
    .select('*')
    .eq('household_id', householdId)
    .eq('archived', false)
    .order('name', { ascending: true })
  if (error) throw error
  return data ?? []
}

export interface NewItem {
  name: string
  store_id: string
  default_qty: number
  unit: string | null
  is_one_off: boolean
}

export async function addItem(householdId: string, item: NewItem): Promise<Item> {
  const { data, error } = await supabase
    .from('items')
    .insert({ household_id: householdId, ...item })
    .select()
    .single()
  if (error) throw error
  return data as Item
}

export async function addItems(householdId: string, items: NewItem[]): Promise<void> {
  if (items.length === 0) return
  const rows = items.map((i) => ({ household_id: householdId, ...i }))
  const { error } = await supabase.from('items').insert(rows)
  if (error) throw error
}

/** Flag an item Out: it appears on the Shop list for every phone, instantly. */
export async function flagOut(itemId: string, userId: string): Promise<void> {
  const { error } = await supabase
    .from('items')
    .update({
      status: 'out',
      on_list: true,
      flagged_by: userId,
      flagged_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    })
    .eq('id', itemId)
  if (error) throw error
}

/** Undo a flag from the Inventory screen (puts it back to In stock, off list). */
export async function flagInStock(itemId: string): Promise<void> {
  const { error } = await supabase
    .from('items')
    .update({
      status: 'stocked',
      on_list: false,
      flagged_by: null,
      flagged_at: null,
      updated_at: new Date().toISOString(),
    })
    .eq('id', itemId)
  if (error) throw error
}

/**
 * Mark an item purchased from the Shop screen. Staples return to In stock so
 * they can be flagged again next time; one-offs are archived forever.
 */
export async function markPurchased(item: Item): Promise<void> {
  const { error } = await supabase
    .from('items')
    .update({
      status: 'stocked',
      on_list: false,
      flagged_by: null,
      flagged_at: null,
      archived: item.is_one_off ? true : false,
      updated_at: new Date().toISOString(),
    })
    .eq('id', item.id)
  if (error) throw error
}

/** Clear every purchased-able item for a store in one trip-ending action. */
export async function clearPurchasedForStore(items: Item[]): Promise<void> {
  // Staples in this store go back to stocked; one-offs archive. We split so we
  // only issue two round-trips regardless of list length.
  const staples = items.filter((i) => !i.is_one_off).map((i) => i.id)
  const oneOffs = items.filter((i) => i.is_one_off).map((i) => i.id)
  const now = new Date().toISOString()

  if (staples.length) {
    const { error } = await supabase
      .from('items')
      .update({ status: 'stocked', on_list: false, flagged_by: null, flagged_at: null, updated_at: now })
      .in('id', staples)
    if (error) throw error
  }
  if (oneOffs.length) {
    const { error } = await supabase
      .from('items')
      .update({ status: 'stocked', on_list: false, flagged_by: null, flagged_at: null, archived: true, updated_at: now })
      .in('id', oneOffs)
    if (error) throw error
  }
}

export async function updateItem(
  itemId: string,
  patch: Partial<Pick<Item, 'name' | 'store_id' | 'default_qty' | 'unit' | 'is_one_off'>>,
): Promise<void> {
  const { error } = await supabase
    .from('items')
    .update({ ...patch, updated_at: new Date().toISOString() })
    .eq('id', itemId)
  if (error) throw error
}

export async function archiveItem(itemId: string): Promise<void> {
  const { error } = await supabase
    .from('items')
    .update({ archived: true, on_list: false, updated_at: new Date().toISOString() })
    .eq('id', itemId)
  if (error) throw error
}
