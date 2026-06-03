import type { NewItem } from './db'
import type { Store } from './types'

export interface ParsedLine {
  raw: string
  item?: NewItem
  storeName?: string
  error?: string
}

/**
 * Parse a bulk-paste textarea for the initial seed session. Format, one item
 * per line:
 *
 *   Name, Store, Qty, Unit
 *
 * Only Name is required. Missing store falls back to the first store; missing
 * qty defaults to 1; missing unit is null. Store matching is case-insensitive
 * and by name; an unknown store name is reported as an error so nothing is
 * silently dropped into the wrong place.
 *
 * A trailing "(one off)" or "[one off]" tag (case-insensitive) on the line
 * marks the item as a one-off.
 */
export function parseBulk(text: string, stores: Store[]): ParsedLine[] {
  const fallback = stores[0]
  const byName = new Map(stores.map((s) => [s.name.trim().toLowerCase(), s]))

  return text
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map<ParsedLine>((raw) => {
      let working = raw
      let isOneOff = false

      const oneOffMatch = working.match(/[([]\s*one[\s-]?off\s*[)\]]\s*$/i)
      if (oneOffMatch) {
        isOneOff = true
        working = working.slice(0, oneOffMatch.index).trim().replace(/,\s*$/, '')
      }

      const parts = working.split(',').map((p) => p.trim())
      const name = parts[0]
      if (!name) return { raw, error: 'Missing name' }

      const storeName = parts[1]
      let store: Store | undefined = fallback
      if (storeName) {
        store = byName.get(storeName.toLowerCase())
        if (!store) {
          return { raw, storeName, error: `Unknown store "${storeName}"` }
        }
      }
      if (!store) return { raw, error: 'No store available' }

      let qty = 1
      if (parts[2]) {
        const n = parseInt(parts[2], 10)
        if (!Number.isNaN(n) && n > 0) qty = n
      }

      const unit = parts[3] ? parts[3] : null

      return {
        raw,
        storeName: store.name,
        item: {
          name,
          store_id: store.id,
          default_qty: qty,
          unit,
          is_one_off: isOneOff,
        },
      }
    })
}
