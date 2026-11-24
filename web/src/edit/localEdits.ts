import type { EventOverride } from '../api/types'
import { upgradeStoredEvent } from '../harmony/vocabulary'

export interface KeyValueStore {
  get(key: string): Promise<unknown>
  set(key: string, value: unknown): Promise<void>
  delete(key: string): Promise<void>
}

const DB = 'chordsense'
const STORE = 'chart-edits'

/** A key-value store over IndexedDB, or null where the browser has none. */
export function idbStore(): KeyValueStore | null {
  if (typeof indexedDB === 'undefined') return null
  let opened: Promise<IDBDatabase> | null = null
  const open = () =>
    (opened ??= new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open(DB, 1)
      request.onupgradeneeded = () => request.result.createObjectStore(STORE)
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => reject(request.error)
    }))
  const run = async <T>(mode: IDBTransactionMode, act: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> => {
    const db = await open()
    return new Promise<T>((resolve, reject) => {
      const request = act(db.transaction(STORE, mode).objectStore(STORE))
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => reject(request.error)
    })
  }
  return {
    get: (key) => run('readonly', (s) => s.get(key)),
    set: async (key, value) => void (await run('readwrite', (s) => s.put(value, key))),
    delete: async (key) => void (await run('readwrite', (s) => s.delete(key))),
  }
}

/** Chords stored before schema 1.2 (`suspended`, impossible pairs) are read as their 1.2 chord. */
const upgradeOverrides = (overrides: readonly EventOverride[]): EventOverride[] =>
  (overrides ?? []).map((o) => (o.event ? { ...o, event: upgradeStoredEvent(o.event) } : o))

/** An override layer and the chart version it was made on (null: made without an account chart). */
export interface StoredEdits {
  overrides: EventOverride[]
  baseVersion: number | null
}

/**
 * A person's chord corrections kept on this device (one override layer per chart). When the
 * browser store is missing or refuses, edits live in memory for the session and `persistent`
 * turns false so the page can say they will not be kept.
 */
export class LocalEdits {
  persistent: boolean
  private store: KeyValueStore | null
  private readonly memory = new Map<string, StoredEdits>()

  constructor(store: KeyValueStore | null = idbStore()) {
    this.store = store
    this.persistent = store !== null
  }

  async load(chartId: string): Promise<StoredEdits | null> {
    if (this.store) {
      try {
        const stored = await this.store.get(chartId)
        if (Array.isArray(stored)) return { overrides: upgradeOverrides(stored as EventOverride[]), baseVersion: null } // an earlier build
        if (stored && typeof stored === 'object') {
          const edits = stored as StoredEdits
          return { ...edits, overrides: upgradeOverrides(edits.overrides) }
        }
        return this.memory.get(chartId) ?? null
      } catch {
        this.fail()
      }
    }
    return this.memory.get(chartId) ?? null
  }

  async save(chartId: string, overrides: readonly EventOverride[], baseVersion: number | null = null): Promise<void> {
    const stored: StoredEdits = { overrides: [...overrides], baseVersion }
    this.memory.set(chartId, stored)
    if (!this.store) return
    try {
      await this.store.set(chartId, stored)
    } catch {
      this.fail()
    }
  }

  async clear(chartId: string): Promise<void> {
    this.memory.delete(chartId)
    if (!this.store) return
    try {
      await this.store.delete(chartId)
    } catch {
      this.fail()
    }
  }

  private fail(): void {
    this.store = null
    this.persistent = false
  }
}

export const localEdits = new LocalEdits()
