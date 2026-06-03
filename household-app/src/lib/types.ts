export type ItemStatus = 'stocked' | 'out'

export interface Household {
  id: string
  name: string
  invite_code: string
  created_at: string
}

export interface HouseholdMember {
  household_id: string
  user_id: string
  display_name: string
  created_at: string
}

export interface Store {
  id: string
  household_id: string
  name: string
  sort_order: number
  created_at: string
}

export interface Item {
  id: string
  household_id: string
  name: string
  store_id: string
  default_qty: number
  unit: string | null
  is_one_off: boolean
  status: ItemStatus
  on_list: boolean
  flagged_by: string | null
  flagged_at: string | null
  archived: boolean
  created_at: string
  updated_at: string
}
