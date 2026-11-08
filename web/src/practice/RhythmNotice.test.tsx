import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { ReactNode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiClientContext } from '../api/context'
import { createApiClient, memoryStorage } from '../api/http'
import type { Chart, RhythmEdits } from '../api/types'
import { I18nProvider } from '../i18n/I18nProvider'
import { rhythmMap } from '../rhythm/map'
import { apiError, http, HttpResponse, server } from '../test/server'
import type { Transport } from '../transport/types'
import { RhythmNotice } from './RhythmNotice'

const fixtures = import.meta.glob<Chart>('../../../contracts/fixtures/charts/autumn_leaves_gm.chart.json', {
  eager: true,
  import: 'default',
})
const detected: Chart = Object.values(fixtures)[0]
const EMPTY: RhythmEdits = { meter: null, tempo_scale: 1, shift_beats: 0, meter_changes: [], manual_grid: null, sections: null }
const unknown: Chart = {
  ...detected,
  metadata: {
    ...detected.metadata,
    rhythm: { status: 'unknown', beats_ms: [], downbeat_activation: [], downbeats_ms: [], segments: [], meter_confidence: 0, alternative: null, detector: 'test' },
  },
}
const embedded: Chart = { ...detected, metadata: { ...detected.metadata, rhythm: null } } // the fixture is a YouTube chart
const legacy: Chart = {
  ...embedded,
  source: { ...embedded.source, kind: 'file', url: null, playback: { kind: 'file', embed_id: null, audio_url: null } } as Chart['source'],
}

const transport = { pos: 0, currentTimeMs() { return this.pos } }
const rhythm = { update: vi.fn<(change: (e: RhythmEdits) => RhythmEdits) => void>(), reset: vi.fn() }

function wrap(children: ReactNode, queries = new QueryClient()) {
  const client = createApiClient({ baseUrl: '/api/v1', storage: memoryStorage() })
  return render(
    <QueryClientProvider client={queries}>
      <ApiClientContext.Provider value={client}>
        <I18nProvider>{children}</I18nProvider>
      </ApiClientContext.Provider>
    </QueryClientProvider>,
  )
}

const notice = (chart: Chart, queries?: QueryClient) =>
  wrap(<RhythmNotice chart={chart} map={rhythmMap(chart.metadata, null)} transport={transport as unknown as Transport} rhythm={rhythm} />, queries)

beforeEach(() => {
  rhythm.update.mockClear()
  rhythm.reset.mockClear()
  transport.pos = 0
})

describe('RhythmNotice', () => {
  it('says nothing for a detected rhythm', () => {
    notice(detected)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })

  it('unknown shows the prompt and four taps create a manual grid', async () => {
    notice(unknown)
    expect(screen.getByRole('status')).toHaveTextContent('Chưa nhận diện được nhịp của bài')
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Loại nhịp' }), '3/4')
    const tap = screen.getByRole('button', { name: 'Tap theo phách' })
    for (const at of [1000, 1500, 2000]) {
      transport.pos = at
      fireEvent.click(tap)
    }
    expect(rhythm.update).not.toHaveBeenCalled()
    transport.pos = 2500
    fireEvent.click(tap)
    expect(rhythm.update.mock.calls[0][0](EMPTY).manual_grid).toEqual({
      tempo_bpm: 120,
      first_downbeat_ms: 1000,
      time_signature: { numerator: 3, denominator: 4 },
    })
  })

  it('legacy chart with stored audio offers re-detect', async () => {
    const queries = new QueryClient()
    queries.setQueryData(['chart', legacy.id], legacy)
    server.use(http.post('*/api/v1/charts/:id/rhythm/redetect', () => HttpResponse.json({ ...detected, version: 7 })))
    notice(legacy, queries)
    expect(screen.getByRole('status')).toHaveTextContent('Nhịp của bài này chưa được nhận diện')
    await userEvent.click(screen.getByRole('button', { name: 'Nhận diện lại nhịp' }))
    await act(async () => {})
    expect((queries.getQueryData(['chart', legacy.id]) as Chart).version).toBe(7)
  })

  it('embedded legacy chart has no re-detect button', () => {
    notice(embedded)
    expect(screen.getByRole('status')).toHaveTextContent('Nhịp của bài này chưa được nhận diện')
    expect(screen.queryByRole('button', { name: 'Nhận diện lại nhịp' })).not.toBeInTheDocument()
  })

  it('503 shows the not-installed message', async () => {
    server.use(http.post('*/api/v1/charts/:id/rhythm/redetect', () => apiError(503, 'rhythm_unavailable')))
    notice(legacy)
    await userEvent.click(screen.getByRole('button', { name: 'Nhận diện lại nhịp' }))
    expect(await screen.findByText('Máy chủ chưa cài bộ nhận diện nhịp.')).toBeInTheDocument()
  })

  it('any other failure says to try again later', async () => {
    server.use(http.post('*/api/v1/charts/:id/rhythm/redetect', () => apiError(500, 'internal')))
    notice(legacy)
    await userEvent.click(screen.getByRole('button', { name: 'Nhận diện lại nhịp' }))
    expect(await screen.findByText(/Thử lại sau/)).toBeInTheDocument()
  })
})
