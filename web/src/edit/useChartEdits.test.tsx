import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'
import { ApiClientContext } from '../api/context'
import { createApiClient, memoryStorage } from '../api/http'
import type { Chart, ChordLabel, Role } from '../api/types'
import { AuthContext, type AuthContextValue } from '../auth/context'
import { apiError, http, HttpResponse, server, TEST_USER } from '../test/server'
import { LocalEdits, type KeyValueStore } from './localEdits'
import { useChartEdits } from './useChartEdits'

const fixtures = import.meta.glob<Chart>('../../../contracts/fixtures/charts/ii_v_i_c.chart.json', {
  eager: true,
  import: 'default',
})
const chart: Chart = Object.values(fixtures)[0]
const target = chart.ai_events[1] // Dm7
const dominant: ChordLabel = { root: 'D', quality: 'dominant', extension: 'dom7', bass: null }

function memoryKv(): KeyValueStore {
  const data = new Map<string, unknown>()
  return {
    get: async (key) => data.get(key),
    set: async (key, value) => void data.set(key, value),
    delete: async (key) => void data.delete(key),
  }
}

function setup(role: Role, edits = new LocalEdits(memoryKv()), shown: Chart = chart) {
  const client = createApiClient({ baseUrl: '/api/v1', storage: memoryStorage() })
  const queries = new QueryClient()
  queries.setQueryData(['chart', chart.id], chart)
  const auth = { status: 'authenticated', user: { ...TEST_USER, role } } as AuthContextValue
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queries}>
      <ApiClientContext.Provider value={client}>
        <AuthContext.Provider value={auth}>{children}</AuthContext.Provider>
      </ApiClientContext.Provider>
    </QueryClientProvider>
  )
  const hook = renderHook(({ shown }: { shown: Chart }) => useChartEdits(shown, edits), { wrapper, initialProps: { shown } })
  return { ...hook, queries, edits }
}

const savedChart = (overrides: Chart['overrides'], version = 2): Chart => ({ ...chart, overrides, version, is_customized: overrides.length > 0 })

let patches: { base_version: number; overrides: Chart['overrides'] }[]
beforeEach(() => {
  patches = []
})

describe('a free person', () => {
  it('edits on the device and never sends a write request', async () => {
    const requests: string[] = []
    server.events.on('request:start', ({ request }) => void requests.push(`${request.method} ${request.url}`))
    const { result, edits } = setup('free')

    await act(() => result.current.setChord(target.event_id, dominant))

    const changed = result.current.effective.find((e) => e.event_id === target.event_id)!
    expect(changed.symbol).toBe('D7')
    expect(changed.is_user_edited).toBe(true)
    expect((await edits.load(chart.id))?.overrides).toHaveLength(1)
    expect(requests).toEqual([])
    server.events.removeAllListeners()
  })

  it('finds the earlier edit again on the next visit', async () => {
    const edits = new LocalEdits(memoryKv())
    await edits.save(chart.id, [
      { event_id: target.event_id, op: 'set', event: { ...target, chord: dominant, symbol: 'D7' } },
    ])
    const { result } = setup('free', edits)
    await waitFor(() => expect(result.current.effective.find((e) => e.event_id === target.event_id)!.symbol).toBe('D7'))
  })

  it('resets to the AI baseline by forgetting the local edit', async () => {
    const { result, edits } = setup('free')
    await act(() => result.current.setChord(target.event_id, dominant))
    await act(() => result.current.reset())
    expect(result.current.effective).toEqual(chart.ai_events)
    expect(await edits.load(chart.id)).toBeNull()
  })

  it('says so when the browser will not keep the edit', async () => {
    const { result } = setup('free', new LocalEdits(null))
    await act(() => result.current.setChord(target.event_id, dominant))
    expect(result.current.persistent).toBe(false)
    expect(result.current.effective.find((e) => e.event_id === target.event_id)!.symbol).toBe('D7')
  })
})

describe('a Pro person', () => {
  it('saves to the account on the chart version it was shown and takes the saved chart back', async () => {
    server.use(
      http.patch('*/api/v1/charts/:id/events', async ({ request }) => {
        const body = (await request.json()) as (typeof patches)[number]
        patches.push(body)
        return HttpResponse.json(savedChart(body.overrides))
      }),
    )
    const { result, queries, edits } = setup('paid')

    await act(() => result.current.setChord(target.event_id, dominant))

    expect(patches).toHaveLength(1)
    expect(patches[0].base_version).toBe(chart.version)
    expect(patches[0].overrides[0]).toMatchObject({ event_id: target.event_id, op: 'set' })
    expect((queries.getQueryData(['chart', chart.id]) as Chart).version).toBe(2)
    expect(result.current.status).toBe('idle')
    expect(await edits.load(chart.id)).toBeNull()
  })

  it('shows a conflict instead of overwriting, and keeps the edit visible', async () => {
    server.use(
      http.patch('*/api/v1/charts/:id/events', () =>
        HttpResponse.json({ code: 'version_conflict', message: 'x', version: 5 }, { status: 409 }),
      ),
    )
    const { result } = setup('paid')
    await act(() => result.current.setChord(target.event_id, dominant))
    expect(result.current.status).toBe('conflict')
    expect(result.current.effective.find((e) => e.event_id === target.event_id)!.symbol).toBe('D7')
  })

  it('falls back to the device when the server says the role may not save', async () => {
    server.use(http.patch('*/api/v1/charts/:id/events', () => apiError(403, 'forbidden')))
    const { result, edits } = setup('paid')
    await act(() => result.current.setChord(target.event_id, dominant))
    expect(result.current.status).toBe('local-only')
    expect((await edits.load(chart.id))?.overrides).toHaveLength(1)
  })

  it('resets by sending an empty layer', async () => {
    server.use(
      http.patch('*/api/v1/charts/:id/events', async ({ request }) => {
        const body = (await request.json()) as (typeof patches)[number]
        patches.push(body)
        return HttpResponse.json(savedChart(body.overrides, body.overrides.length ? 2 : 3))
      }),
    )
    const { result, rerender } = setup('paid')
    await act(() => result.current.setChord(target.event_id, dominant))
    rerender({ shown: savedChart(patches[0].overrides) }) // the page now shows the saved chart
    await act(() => result.current.reset())
    expect(patches.at(-1)!.overrides).toEqual([])
    expect(patches.at(-1)!.base_version).toBe(2)
  })
})

describe('a Pro person with edits kept on the device', () => {
  const kept = [{ event_id: target.event_id, op: 'set', event: { ...target, chord: dominant, symbol: 'D7' } }] as Chart['overrides']

  it('is told, and does not overwrite, when the chart moved on since those edits were made', async () => {
    const edits = new LocalEdits(memoryKv())
    await edits.save(chart.id, kept, 1)
    server.use(
      http.patch('*/api/v1/charts/:id/events', async ({ request }) => {
        patches.push((await request.json()) as (typeof patches)[number])
        return HttpResponse.json(savedChart(patches.at(-1)!.overrides, 4))
      }),
    )
    const { result } = setup('paid', edits, { ...chart, version: 3 })
    await waitFor(() => expect(result.current.status).toBe('conflict'))

    await act(() => result.current.setChord(chart.ai_events[2].event_id, dominant))

    expect(patches).toEqual([])
    expect(result.current.status).toBe('conflict')
    expect((await edits.load(chart.id))?.overrides).toHaveLength(2)
  })

  it('saves them as usual when the chart is still the version they were made on', async () => {
    const edits = new LocalEdits(memoryKv())
    await edits.save(chart.id, kept, 1)
    server.use(
      http.patch('*/api/v1/charts/:id/events', async ({ request }) => {
        patches.push((await request.json()) as (typeof patches)[number])
        return HttpResponse.json(savedChart(patches.at(-1)!.overrides))
      }),
    )
    const { result } = setup('paid', edits)
    await waitFor(() => expect(result.current.overrides).toHaveLength(1))
    await act(() => result.current.setChord(chart.ai_events[2].event_id, dominant))
    expect(patches).toHaveLength(1)
    expect(patches[0].overrides).toHaveLength(2)
  })
})

describe('edits that follow each other quickly', () => {
  it('are saved one after the other, each on the version the previous one produced', async () => {
    let stored = 1
    server.use(
      http.patch('*/api/v1/charts/:id/events', async ({ request }) => {
        const body = (await request.json()) as (typeof patches)[number]
        patches.push(body)
        await new Promise((resolve) => setTimeout(resolve, 20))
        if (body.base_version !== stored) {
          return HttpResponse.json({ code: 'version_conflict', message: 'x', version: stored }, { status: 409 })
        }
        stored += 1
        return HttpResponse.json(savedChart(body.overrides, stored))
      }),
    )
    const { result } = setup('paid')
    await act(async () => {
      const first = result.current.setChord(chart.ai_events[1].event_id, dominant)
      const second = result.current.setChord(chart.ai_events[2].event_id, dominant)
      await Promise.all([first, second])
    })
    expect(patches.map((p) => p.base_version)).toEqual([1, 2])
    expect(patches[1].overrides).toHaveLength(2) // the second save carries both edits
    expect(result.current.status).toBe('idle')
  })
})

describe('a chord made from the pickers', () => {
  it('is stored as the chord its symbol names, not as a label the contract would never produce', async () => {
    const { result, edits } = setup('free')
    await act(() => result.current.setChord(target.event_id, { root: 'D', quality: 'major', extension: 'dom7', bass: null }))
    const saved = (await edits.load(chart.id))!.overrides[0].event!
    expect(saved.symbol).toBe('D7')
    expect(saved.chord).toEqual({ root: 'D', quality: 'dominant', extension: 'dom7', bass: null })
  })
})
