import type { Item } from './types'

/** "Eggs x2 cartons", "Feta x1", "Shampoo x1 bottle". */
export function itemLabel(item: Item): string {
  const qty = `x${item.default_qty}`
  return item.unit ? `${item.name} ${qty} ${item.unit}` : `${item.name} ${qty}`
}

/** "x2 cartons" — the quantity portion only, for secondary text. */
export function qtyLabel(item: Item): string {
  return item.unit ? `x${item.default_qty} ${item.unit}` : `x${item.default_qty}`
}
