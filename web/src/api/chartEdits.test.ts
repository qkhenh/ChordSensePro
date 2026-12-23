import { afterEach, describe, expect, it } from 'vitest'
import { patchChartEvents } from './chartEdits'
import { ApiError, createApiClient, memoryStorage } from './http'
import type { Chart } from './types'
import { apiError, http, HttpResponse, server } from '../test/server'

const client = () => createApiClient({ baseUrl: '/api/v1', storage: memoryStorage() })
const chart = { id: 'c1', version: 2 } as Chart

afterEach(() => server.resetHandlers())

describe('patchChartEvents', () => {
  it('sends the base version and the whole override layer, and returns the saved chart', async () => {
    let seen: unknown
    server.use(
      http.patch('*/api/v1/charts/c1/events', async ({ request }) => {
        seen = await request.json()
        return HttpResponse.json(chart)
      }),
    )
    const saved = await patchChartEvents(client(), 'c1', 1, [])
    expect(seen).toEqual({ base_version: 1, overrides: [] })
    expect(saved).toEqual(chart)
  })

  it('surfaces a version conflict as an ApiError 409 with the current version', async () => {
    server.use(
      http.patch('*/api/v1/charts/c1/events', () =>
        HttpResponse.json({ code: 'version_conflict', message: 'x', version: 3 }, { status: 409 }),
      ),
    )
    await expect(patchChartEvents(client(), 'c1', 1, [])).rejects.toMatchObject({ status: 409, code: 'version_conflict' })
  })

  it('surfaces a 403 for a free role', async () => {
    server.use(http.patch('*/api/v1/charts/c1/events', () => apiError(403, 'forbidden')))
    const error = await patchChartEvents(client(), 'c1', 1, []).catch((e) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error.status).toBe(403)
  })
})
