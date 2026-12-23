import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'
import { ApiClientContext } from '../api/context'
import { createApiClient, memoryStorage } from '../api/http'
import type { Chart, ChordLabel, RhythmEdits, Role } from '../api/types'
import { AuthContext, type AuthContextValue } from '../auth/context'
import { apiError, http, HttpResponse, server, TEST_USER } from '../test/server'
import { LocalEdits, type KeyValueStore } from './localEdits'
import { LocalRhythm } from './localRhythm'
import { useChartEdits } from './useChartEdits'
import { useRhythmEdits } from './useRhythmEdits'

const fixtures = import.meta.glob<Chart>('../../../contracts/fixtures/charts/autumn_leaves_gm.chart.json', {
  eager: true,
  import: 'default',
})
const chart: Chart = Object.values(fixtures)[0]
const THREE_FOUR = { numerator: 3, denominator: 4 } as const
const EMPTY: RhythmEdits = { meter: null, tempo_scale: 1, shift_beats: 0, meter_changes: [], manual_grid: null, sections: null }

function memoryKv(): KeyValueStore {
  const data = new Map<string, unknown>()
  return {
    get: async (key) => data.get(key),
    set: async (key, value) => void data.set(key, value),
    delete: async (key) => void data.delete(key),
  }
}

function setup(role: Role, store = new LocalRhythm(memoryKv()), shown: Chart = chart) {
  const client = createApiClient({ baseUrl: '/api/v1', storage: memoryStorage() })
  const queries = new QueryClient()
  queries.setQueryData(['chart', chart.id], shown)
  const auth = { status: 'authenticated', user: { ...TEST_USER, role } } as AuthContextValue
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queries}>
      <ApiClientContext.Provider value={client}>
        <AuthContext.Provider value={auth}>{children}</AuthContext.Provider>
      </ApiClientContext.Provider>
    </QueryClientProvider>
  )
  const hook = renderHook(({ shown }: { shown: Chart }) => useRhythmEdits(shown, store), { wrapper, initialProps: { shown } })
  return { ...hook, queries, store }
}

const saved = (edits: RhythmEdits | null, version = 2): Chart => ({ ...chart, rhythm_edits: edits, version })
const bars = (map: ReturnType<typeof useRhythmEdits>['map']) => (map.status === 'bars' ? map.bars.map((b) => b.pulsesMs.length) : [])

let patches: { base_version: number; edits: RhythmEdits | null }[]
beforeEach(() => {
  patches = []
})

describe('a free person', () => {
  it('free edit is saved on the device and sends no request', async () => {
    const requests: string[] = []
    server.events.on('request:start', ({ request }) => void requests.push(`${request.method} ${request.url}`))
    const { result, store } = setup('free')
    expect(bars(result.current.map)[0]).toBe(4)

    await act(() => result.current.update((e) => ({ ...e, meter: THREE_FOUR })))

    expect(result.current.edits?.meter).toEqual(THREE_FOUR)
    expect(result.current.map.status === 'bars' && result.current.map.source).toBe('edited')
    const map = result.current.map
    expect(map.status === 'bars' && map.bars.every((b) => b.meter.numerator === 3)).toBe(true)
    expect(bars(map).slice(0, -1).every((n) => n === 3)).toBe(true) // the last bar holds what is left
    expect((await store.load(chart.id))?.edits?.meter).toEqual(THREE_FOUR)
    expect(requests).toEqual([])
    server.events.removeAllListeners()
  })

  it('finds the earlier edit again on the next visit', async () => {
    const store = new LocalRhythm(memoryKv())
    await store.save(chart.id, { ...EMPTY, meter: THREE_FOUR })
    const { result } = setup('free', store)
    await waitFor(() => expect(result.current.edits?.meter).toEqual(THREE_FOUR))
  })

  it('resets to the AI rhythm by forgetting the local edit', async () => {
    const { result, store } = setup('free')
    await act(() => result.current.update((e) => ({ ...e, shift_beats: 1 })))
    await act(() => result.current.reset())
    expect(result.current.edits).toBeNull()
    expect(result.current.map.status === 'bars' && result.current.map.source).toBe('ai')
    expect(await store.load(chart.id)).toBeNull()
  })

  it('storage blocked keeps the edit for the session and persistent is false', async () => {
    const { result } = setup('free', new LocalRhythm(null))
    await act(() => result.current.update((e) => ({ ...e, meter: THREE_FOUR })))
    expect(result.current.persistent).toBe(false)
    expect(result.current.edits?.meter).toEqual(THREE_FOUR)
  })

  it('keeps rhythm edits apart from chord edits in the same browser store', async () => {
    const kv = memoryKv()
    const store = new LocalRhythm(kv)
    await store.save(chart.id, { ...EMPTY, meter: THREE_FOUR })
    expect(await kv.get(chart.id)).toBeUndefined() // the chord layer's key is the chart id itself
    expect(await kv.get(`rhythm:${chart.id}`)).toBeTruthy()
  })
})

describe('a Pro person', () => {
  const serve = (status?: number) =>
    server.use(
      http.patch('*/api/v1/charts/:id/rhythm', async ({ request }) => {
        const body = (await request.json()) as (typeof patches)[number]
        patches.push(body)
        if (status === 409) return HttpResponse.json({ code: 'version_conflict', message: 'x', version: 9 }, { status: 409 })
        if (status) return apiError(status, 'forbidden')
        return HttpResponse.json(saved(body.edits, body.base_version + 1))
      }),
    )

  it('pro edit is patched and the next one builds on the returned version', async () => {
    serve()
    const { result, queries, store } = setup('paid')
    await act(() => result.current.update((e) => ({ ...e, meter: THREE_FOUR })))
    await act(() => result.current.update((e) => ({ ...e, shift_beats: 1 })))
    expect(patches.map((p) => p.base_version)).toEqual([chart.version, chart.version + 1])
    expect(patches[1].edits).toMatchObject({ meter: THREE_FOUR, shift_beats: 1 })
    expect((queries.getQueryData(['chart', chart.id]) as Chart).version).toBe(chart.version + 2)
    expect(result.current.status).toBe('idle')
    expect(await store.load(chart.id)).toBeNull()
  })

  it('409 keeps the edit and reports conflict', async () => {
    serve(409)
    const { result, store } = setup('paid')
    await act(() => result.current.update((e) => ({ ...e, meter: THREE_FOUR })))
    expect(result.current.status).toBe('conflict')
    expect(result.current.edits?.meter).toEqual(THREE_FOUR)
    expect((await store.load(chart.id))?.baseVersion).toBe(chart.version)
  })

  it('falls back to the device when the server says the role may not save', async () => {
    serve(403)
    const { result } = setup('paid')
    await act(() => result.current.update((e) => ({ ...e, meter: THREE_FOUR })))
    expect(result.current.status).toBe('local-only')
  })

  it('reset sends null', async () => {
    serve()
    const shown = saved({ ...EMPTY, meter: THREE_FOUR }, 2)
    const { result } = setup('paid', new LocalRhythm(memoryKv()), shown)
    expect(result.current.edits?.meter).toEqual(THREE_FOUR)
    await act(() => result.current.reset())
    expect(patches).toEqual([{ base_version: 2, edits: null }])
  })

  it('discard drops what the device holds and shows the account again', async () => {
    serve(409)
    const { result, store } = setup('paid')
    await act(() => result.current.update((e) => ({ ...e, meter: THREE_FOUR })))
    await act(() => result.current.discard())
    expect(result.current.edits).toBeNull()
    expect(result.current.status).toBe('idle')
    expect(await store.load(chart.id)).toBeNull()
  })
})

describe('chord and rhythm edits together', () => {
  it('a chord save then a rhythm save use consecutive versions', async () => {
    const versions: string[] = []
    let stored = chart.version
    server.use(
      http.patch('*/api/v1/charts/:id/events', async ({ request }) => {
        const body = (await request.json()) as { base_version: number; overrides: Chart['overrides'] }
        versions.push(`events@${body.base_version}`)
        if (body.base_version !== stored) return HttpResponse.json({ code: 'version_conflict', message: 'x', version: stored }, { status: 409 })
        stored += 1
        return HttpResponse.json({ ...chart, overrides: body.overrides, version: stored })
      }),
      http.patch('*/api/v1/charts/:id/rhythm', async ({ request }) => {
        const body = (await request.json()) as (typeof patches)[number]
        versions.push(`rhythm@${body.base_version}`)
        if (body.base_version !== stored) return HttpResponse.json({ code: 'version_conflict', message: 'x', version: stored }, { status: 409 })
        stored += 1
        return HttpResponse.json(saved(body.edits, stored))
      }),
    )
    const client = createApiClient({ baseUrl: '/api/v1', storage: memoryStorage() })
    const queries = new QueryClient()
    queries.setQueryData(['chart', chart.id], chart)
    const auth = { status: 'authenticated', user: { ...TEST_USER, role: 'paid' } } as AuthContextValue
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queries}>
        <ApiClientContext.Provider value={client}>
          <AuthContext.Provider value={auth}>{children}</AuthContext.Provider>
        </ApiClientContext.Provider>
      </QueryClientProvider>
    )
    // the page still shows the chart it loaded: neither hook may trust its prop's version
    const { result } = renderHook(
      () => ({ chords: useChartEdits(chart, new LocalEdits(memoryKv())), rhythm: useRhythmEdits(chart, new LocalRhythm(memoryKv())) }),
      { wrapper },
    )
    const minor: ChordLabel = { root: 'D', quality: 'minor', extension: 'min7', bass: null }
    await act(() => result.current.chords.setChord(chart.ai_events[0].event_id, minor))
    await act(() => result.current.rhythm.update((e) => ({ ...e, meter: THREE_FOUR })))
    await act(() => result.current.chords.setChord(chart.ai_events[1].event_id, minor))
    expect(versions).toEqual([`events@${chart.version}`, `rhythm@${chart.version + 1}`, `events@${chart.version + 2}`])
    expect(result.current.rhythm.status).toBe('idle')
    expect(result.current.chords.status).toBe('idle')
  })
})
