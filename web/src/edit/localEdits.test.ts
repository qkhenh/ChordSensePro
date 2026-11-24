import { describe, expect, it } from 'vitest'
import type { EventOverride } from '../api/types'
import { LocalEdits, type KeyValueStore } from './localEdits'

const layer: EventOverride[] = [{ event_id: 'e1', op: 'delete', event: null }]

function memoryKv(): KeyValueStore & { data: Map<string, unknown> } {
  const data = new Map<string, unknown>()
  return {
    data,
    get: async (key) => data.get(key),
    set: async (key, value) => void data.set(key, value),
    delete: async (key) => void data.delete(key),
  }
}

const broken: KeyValueStore = {
  get: async () => {
    throw new Error('blocked')
  },
  set: async () => {
    throw new Error('blocked')
  },
  delete: async () => {
    throw new Error('blocked')
  },
}

describe('LocalEdits', () => {
  it('saves, loads and clears the override layer of one chart', async () => {
    const edits = new LocalEdits(memoryKv())
    expect(await edits.load('c1')).toBeNull()
    await edits.save('c1', layer)
    expect((await edits.load('c1'))?.overrides).toEqual(layer)
    expect(await edits.load('c2')).toBeNull()
    await edits.clear('c1')
    expect(await edits.load('c1')).toBeNull()
    expect(edits.persistent).toBe(true)
  })

  it('keeps an empty layer apart from no edits at all', async () => {
    const edits = new LocalEdits(memoryKv())
    await edits.save('c1', [])
    expect((await edits.load('c1'))?.overrides).toEqual([])
  })

  it('works for the session, and says it will not last, when the browser store is blocked', async () => {
    const edits = new LocalEdits(broken)
    await edits.save('c1', layer)
    expect((await edits.load('c1'))?.overrides).toEqual(layer)
    expect(edits.persistent).toBe(false)
    await edits.clear('c1')
    expect(await edits.load('c1')).toBeNull()
  })

  it('works without IndexedDB at all', async () => {
    const edits = new LocalEdits(null)
    await edits.save('c1', layer)
    expect((await edits.load('c1'))?.overrides).toEqual(layer)
    expect(edits.persistent).toBe(false)
  })
})

describe('LocalEdits and the chart version', () => {
  it('keeps the version an edit was made on, or null when there is none', async () => {
    const edits = new LocalEdits(memoryKv())
    await edits.save('c1', layer, 4)
    await edits.save('c2', layer)
    expect((await edits.load('c1'))?.baseVersion).toBe(4)
    expect((await edits.load('c2'))?.baseVersion).toBeNull()
  })

  it('still reads a layer stored as a bare list by an earlier build', async () => {
    const kv = memoryKv()
    await kv.set('c1', layer)
    expect(await new LocalEdits(kv).load('c1')).toEqual({ overrides: layer, baseVersion: null })
  })
})

describe('local edits with legacy chords', () => {
  it('local edits with legacy chords load: suspended is read as sus4', async () => {
    const kv = memoryKv()
    const legacy = {
      overrides: [
        {
          event_id: 'e1',
          op: 'replace',
          event: {
            event_id: 'e1', start_ms: 0, end_ms: 1000, confidence: 1, symbol: 'Csus7',
            chord: { root: 'C', quality: 'suspended', extension: 'dom7', bass: null },
          },
        },
        { event_id: 'e2', op: 'delete', event: null },
      ],
      baseVersion: 2,
    }
    await kv.set('c1', legacy)
    const loaded = await new LocalEdits(kv).load('c1')
    expect(loaded?.baseVersion).toBe(2)
    expect(loaded?.overrides[0].event?.chord.quality).toBe('sus4')
    expect(loaded?.overrides[0].event?.symbol).toBe('C7sus4')
    expect(loaded?.overrides[1]).toEqual({ event_id: 'e2', op: 'delete', event: null })
  })
})
