import type { RhythmEdits } from '../api/types'
import { idbStore, type KeyValueStore } from './localEdits'

/** Rhythm corrections and the chart version they were made on (null: made without an account chart). */
export interface StoredRhythm {
  edits: RhythmEdits | null
  baseVersion: number | null
}

const keyOf = (chartId: string) => `rhythm:${chartId}`

/**
 * A person's rhythm corrections kept on this device, in the same browser store as the chord
 * corrections (key `rhythm:<chartId>`). When the store is missing or refuses, they live in
 * memory for the session and `persistent` turns false.
 */
export class LocalRhythm {
  persistent: boolean
  private store: KeyValueStore | null
  private readonly memory = new Map<string, StoredRhythm>()

  constructor(store: KeyValueStore | null = idbStore()) {
    this.store = store
    this.persistent = store !== null
  }

  async load(chartId: string): Promise<StoredRhythm | null> {
    if (this.store) {
      try {
        const stored = await this.store.get(keyOf(chartId))
        if (stored && typeof stored === 'object') return stored as StoredRhythm
        return this.memory.get(chartId) ?? null
      } catch {
        this.fail()
      }
    }
    return this.memory.get(chartId) ?? null
  }

  async save(chartId: string, edits: RhythmEdits | null, baseVersion: number | null = null): Promise<void> {
    const stored: StoredRhythm = { edits, baseVersion }
    this.memory.set(chartId, stored)
    if (!this.store) return
    try {
      await this.store.set(keyOf(chartId), stored)
    } catch {
      this.fail()
    }
  }

  async clear(chartId: string): Promise<void> {
    this.memory.delete(chartId)
    if (!this.store) return
    try {
      await this.store.delete(keyOf(chartId))
    } catch {
      this.fail()
    }
  }

  private fail(): void {
    this.store = null
    this.persistent = false
  }
}

export const localRhythm = new LocalRhythm()
