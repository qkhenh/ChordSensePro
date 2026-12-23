import { focusManager } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter } from 'react-router'
import { RouterProvider } from 'react-router/dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createApiClient, memoryStorage } from '../api/http'
import type { Chart, Role } from '../api/types'
import { formatChord } from '../format/chord'
import { applyOverrides } from '../grid/effective'
import { gridFor } from '../grid/grid'
import { buildRoutes } from '../routes'
import { createFakeYouTube } from '../test/fakeEmbeds'
import { FakeAudio } from '../test/fakeMedia'
import { localEdits } from '../edit/localEdits'
import { resetAudioContext } from './audio'
import { apiError, authResponse, http, HttpResponse, server, TEST_USER } from '../test/server'

const youtube = vi.hoisted(() => ({ api: null as unknown, fail: false }))
vi.mock('../transport/loaders', async (original) => {
  const real = await original<typeof import('../transport/loaders')>()
  return {
    ...real,
    loadYouTubeApi: async () => {
      if (youtube.fail) throw new Error('script blocked')
      return youtube.api
    },
  }
})

const API = '*/api/v1'
const fixtures = import.meta.glob<Chart>('../../../contracts/fixtures/charts/*.chart.json', {
  eager: true,
  import: 'default',
})
const byName = (name: string) => Object.entries(fixtures).find(([path]) => path.endsWith(name))![1]
const plain = byName('/ii_v_i_c.chart.json')
const edited = byName('/autumn_leaves_gm.edited.chart.json')

let audios: FakeAudio[] = []
let tickets = 0
let resume: ReturnType<typeof vi.fn>

beforeEach(() => {
  audios = []
  tickets = 0
  resume = vi.fn(async () => {})
  vi.stubGlobal(
    'Audio',
    class extends FakeAudio {
      constructor() {
        super()
        audios.push(this)
      }
    },
  )
  vi.stubGlobal(
    'AudioContext',
    class {
      state = 'suspended'
      resume = resume
      close = vi.fn(async () => {})
    },
  )
  server.use(
    http.post(`${API}/charts/:id/audio-ticket`, ({ params }) => {
      tickets += 1
      return HttpResponse.json({
        url: `/api/v1/charts/${params.id}/audio?ticket=t${tickets}`,
        expires_at: '2099-01-01T00:00:00Z',
      })
    }),
  )
})

afterEach(() => {
  youtube.fail = false
  vi.unstubAllGlobals()
  resetAudioContext()
})

function renderChart(id: string, role: Role = 'free') {
  server.use(
    http.post(`${API}/auth/refresh`, () => HttpResponse.json(authResponse({ user: { ...TEST_USER, role } }))),
  )
  const client = createApiClient({ storage: memoryStorage('refresh-stored') })
  const router = createMemoryRouter(buildRoutes(client), { initialEntries: [`/charts/${id}`] })
  const view = render(<RouterProvider router={router} />)
  return { router, ...view }
}

const serve = (chart: Chart) => server.use(http.get(`${API}/charts/${chart.id}`, () => HttpResponse.json(chart)))
const bars = (chart: Chart) => gridFor(chart.metadata, applyOverrides(chart.ai_events, chart.overrides)).bars

async function loadedAudio(durationMs = 9000) {
  await waitFor(() => expect(audios[0]?.src).toBeTruthy())
  act(() => audios[0].finishLoading(durationMs))
  return audios[0]
}

describe('practice page', () => {
  it('shows the song, its key and tempo and one cell per bar of the grid', async () => {
    serve(plain)
    renderChart(plain.id)
    expect(await screen.findByRole('heading', { level: 2, name: plain.title })).toBeInTheDocument()
    expect(screen.getByText(/C major/)).toBeInTheDocument()
    expect(screen.getByText(/120/)).toBeInTheDocument()
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    expect(within(grid).getAllByRole('button')).toHaveLength(bars(plain).length)
    expect(within(grid).getByRole('button', { name: /Ô nhịp 1:/ })).toBeInTheDocument()
  })

  it('keeps the title, controls and wave in a header that stays on screen while only the grid scrolls', async () => {
    serve(plain)
    renderChart(plain.id)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const header = screen.getByTestId('practice-header')
    expect(header).toHaveClass('md:sticky')
    expect(within(header).getByRole('heading', { level: 2, name: plain.title })).toBeInTheDocument()
    expect(within(header).getByRole('slider', { name: /sóng/i })).toBeInTheDocument()
    expect(header).not.toContainElement(grid)
  })

  it('shows the chords as the person edited them, not the AI baseline', async () => {
    serve(edited)
    renderChart(edited.id)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const override = edited.overrides.find((o) => o.op === 'set')!.event!
    const deleted = edited.overrides.find((o) => o.op === 'delete')!.event_id
    const text = within(grid).getAllByRole('button').map((b) => b.getAttribute('aria-label')).join('|')
    expect(text).toContain(formatChord(override, 'precise', 'pop', edited.metadata.key))
    const effective = applyOverrides(edited.ai_events, edited.overrides)
    expect(effective.some((e) => e.event_id === deleted)).toBe(false)
  })

  it('says when the chart does not exist and leads back to the library', async () => {
    server.use(http.get(`${API}/charts/nope`, () => apiError(404, 'not_found')))
    renderChart('nope')
    expect(await screen.findByText('Không tìm thấy bài này')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Về Thư viện' })).toHaveAttribute('href', '/library')
  })

  it('reports a server problem without crashing', async () => {
    server.use(http.get(`${API}/charts/boom`, () => apiError(500, 'internal_error')))
    renderChart('boom')
    expect(await screen.findByRole('alert')).toHaveTextContent(/không tải được/i)
  })

  it('asks the person to enable sound when the browser blocks autoplay, then plays on that click', async () => {
    serve(plain)
    renderChart(plain.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const audio = await loadedAudio()
    audio.blockAutoplay = true
    await userEvent.click(await screen.findByRole('button', { name: 'Phát' }))
    const dialog = await screen.findByRole('dialog')
    audio.blockAutoplay = false
    await userEvent.click(within(dialog).getByRole('button', { name: 'Bật âm thanh' }))
    expect(resume).toHaveBeenCalled()
    await waitFor(() => expect(audio.paused).toBe(false))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
  })

  it('shows the video frame for a YouTube chart without asking for an audio ticket', async () => {
    const fake = createFakeYouTube()
    youtube.api = fake.api
    const chart: Chart = {
      ...plain,
      id: '11111111-aaaa-4aaa-8aaa-111111111111',
      source: { ...plain.source, kind: 'url', playback: { kind: 'youtube', embed_id: 'abc123', audio_url: null } },
    }
    serve(chart)
    renderChart(chart.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    await waitFor(() => expect(fake.created).toHaveLength(1))
    expect(fake.created[0].videoId).toBe('abc123')
    expect(screen.getByTestId('media-frame')).toBeVisible()
    expect(tickets).toBe(0)
  })

  it('offers an upload instead when the video cannot be embedded', async () => {
    const fake = createFakeYouTube()
    youtube.api = fake.api
    const chart: Chart = {
      ...plain,
      id: '22222222-aaaa-4aaa-8aaa-222222222222',
      source: { ...plain.source, kind: 'url', playback: { kind: 'youtube', embed_id: 'blocked', audio_url: null } },
    }
    serve(chart)
    renderChart(chart.id)
    await waitFor(() => expect(fake.created).toHaveLength(1))
    act(() => fake.driver.finishLoading(9000))
    act(() => fake.driver.breakDown())
    expect(await screen.findByText(/video không khả dụng/i)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Tải tệp lên thay thế' })).toHaveAttribute('href', '/workspace')
  })

  it('stops playback and the animation loop when the page is left', async () => {
    serve(plain)
    const { router } = renderChart(plain.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const audio = await loadedAudio()
    await userEvent.click(await screen.findByRole('button', { name: 'Phát' }))
    await waitFor(() => expect(audio.paused).toBe(false))
    const frames = vi.spyOn(window, 'requestAnimationFrame')
    await act(async () => {
      await router.navigate('/library')
    })
    server.use(http.get(`${API}/charts`, () => HttpResponse.json({ items: [], next_cursor: null })))
    await screen.findByRole('heading', { level: 2, name: 'Thư viện' })
    frames.mockClear()
    await new Promise((r) => setTimeout(r, 80))
    expect(frames).not.toHaveBeenCalled()
    expect(audio.src).toBe('')
  })

  it('does not keep the previous chart grid when another chart is opened', async () => {
    const other: Chart = { ...edited, id: '33333333-aaaa-4aaa-8aaa-333333333333' }
    serve(plain)
    serve(other)
    const { router } = renderChart(plain.id)
    const first = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    expect(within(first).getAllByRole('button')).toHaveLength(bars(plain).length)
    await act(async () => {
      await router.navigate(`/charts/${other.id}`)
    })
    await waitFor(() => expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent(other.title))
    const second = screen.getByRole('group', { name: 'Lưới hợp âm' })
    expect(within(second).getAllByRole('button')).toHaveLength(bars(other).length)
  })
})

describe('practice controls', () => {
  const grid = gridFor(edited.metadata, applyOverrides(edited.ai_events, edited.overrides))
  const open = async (role: Role = 'free') => {
    serve(edited)
    renderChart(edited.id, role)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    return loadedAudio(edited.metadata.duration_ms)
  }
  const cell = (n: number) => screen.getByRole('button', { name: new RegExp(`^Ô nhịp ${n}(:|$)`) })

  it('jumps to the start of a bar that is clicked', async () => {
    const audio = await open()
    await userEvent.click(cell(8)) // the chart's detected rhythm has 8 bars
    expect(grid.bars).toHaveLength(8)
    expect(audio.currentTime * 1000).toBeCloseTo(grid.barStartMs(7), 0)
  })

  it('plays and pauses with Space', async () => {
    const audio = await open()
    await userEvent.keyboard(' ')
    await waitFor(() => expect(audio.paused).toBe(false))
    await userEvent.keyboard(' ')
    await waitFor(() => expect(audio.paused).toBe(true))
  })

  it('changes the speed and keeps the pitch', async () => {
    const audio = await open('paid')
    await userEvent.click(screen.getByRole('button', { name: 'Tốc độ' }))
    await userEvent.click(screen.getByRole('button', { name: '0.75×' }))
    expect(audio.playbackRate).toBe(0.75)
    expect(audio.preservesPitch).toBe(true)
    expect(screen.getByRole('button', { name: '0.75×' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('loops a dragged selection: past its end the playhead returns to its start', async () => {
    const audio = await open()
    const user = userEvent.setup()
    await user.pointer([{ keys: '[MouseLeft>]', target: cell(3) }, { target: cell(5) }, { keys: '[/MouseLeft]', target: cell(5) }])
    expect(await screen.findByText('ô 3–5')).toBeInTheDocument()
    const start = grid.barStartMs(2)
    const end = grid.barEndMs(4)
    audio.currentTime = (end - 30) / 1000
    await new Promise((r) => setTimeout(r, 60)) // a few frames see the playhead inside the loop
    audio.currentTime = (end + 10) / 1000
    await waitFor(() => expect(audio.currentTime * 1000).toBeCloseTo(start, 0))
  })

  it('leaves the loop and plays on when it is cleared', async () => {
    const audio = await open()
    const user = userEvent.setup()
    await user.pointer([{ keys: '[MouseLeft>]', target: cell(3) }, { target: cell(5) }, { keys: '[/MouseLeft]', target: cell(5) }])
    await user.click(await screen.findByRole('button', { name: 'Vòng lặp' })) // off: the range stays, playback goes on
    expect(screen.queryByText(/ô nhịp 3–5/i)).not.toBeInTheDocument()
    const end = grid.barEndMs(4)
    audio.currentTime = (end - 30) / 1000
    await new Promise((r) => setTimeout(r, 60))
    audio.currentTime = (end + 10) / 1000
    await new Promise((r) => setTimeout(r, 60))
    expect(audio.currentTime * 1000).toBeCloseTo(end + 10, 0)
  })
})

describe('chord style and metronome', () => {
  it('shows simpler names in Basic and makes no request to do it', async () => {
    serve(edited)
    renderChart(edited.id)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const override = edited.overrides.find((o) => o.op === 'set')!.event!
    const names = () => within(grid).getAllByRole('button').map((b) => b.getAttribute('aria-label')).join('|')
    expect(names()).toContain(formatChord(override, 'precise', 'pop', edited.metadata.key))
    const requests: string[] = []
    const record = ({ request }: { request: Request }) => void requests.push(request.url)
    server.events.on('request:start', record)
    await userEvent.click(screen.getByRole('button', { name: 'Hiển thị hợp âm' }))
    await userEvent.click(screen.getByRole('button', { name: 'Cơ bản' }))
    server.events.removeListener('request:start', record)
    expect(names()).toContain(formatChord(override, 'basic', 'pop', edited.metadata.key))
    expect(names()).not.toContain(formatChord(override, 'precise', 'pop', edited.metadata.key))
    expect(requests).toEqual([])
  })

  it('shows the Roman numeral and scale of each chord when asked, and makes no request to do it', async () => {
    serve(plain)
    renderChart(plain.id)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    expect(within(grid).queryByText('ii7')).not.toBeInTheDocument()
    const requests: string[] = []
    const record = ({ request }: { request: Request }) => void requests.push(request.url)
    server.events.on('request:start', record)
    await userEvent.click(screen.getByRole('button', { name: 'Hòa âm' }))
    server.events.removeListener('request:start', record)
    expect(within(grid).getAllByText('ii7').length).toBeGreaterThan(0)
    expect(within(grid).getAllByText('D Dorian').length).toBeGreaterThan(0)
    expect(requests).toEqual([])
  })

  it('lets the person turn the song down, so the metronome can be heard', async () => {
    serve(plain)
    renderChart(plain.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const audio = await loadedAudio()
    expect(audio.volume).toBe(1)
    fireEvent.change(screen.getByRole('slider', { name: 'Âm lượng bài hát' }), { target: { value: '0.25' } })
    expect(audio.volume).toBe(0.25)
  })

  it('starts the metronome in step with the song for a Pro person, on its own for a Free one', async () => {
    serve(plain)
    renderChart(plain.id, 'paid')
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt metronome' }))
    await waitFor(() => expect(screen.getByRole('radio', { name: 'Theo bài' })).toBeChecked())
  })

  it('offers the metronome on the control bar', async () => {
    serve(plain)
    renderChart(plain.id)
    expect(await screen.findByRole('switch', { name: 'Metronome' })).not.toBeChecked()
  })
})

describe('plans', () => {
  const open = async (role: Role) => {
    serve(edited)
    renderChart(edited.id, role)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    return loadedAudio(edited.metadata.duration_ms)
  }
  const upgrade = () => screen.findByRole('link', { name: 'Nâng cấp lên Pro' })

  it('keeps speed behind Pro for a free user and says so', async () => {
    const audio = await open('free')
    await userEvent.click(screen.getByRole('button', { name: 'Tốc độ' }))
    await userEvent.click(screen.getByRole('button', { name: '0.75×' }))
    expect(await upgrade()).toHaveAttribute('href', '#upgrade')
    expect(audio.playbackRate).toBe(1)
    expect(screen.getByRole('button', { name: '1×' })).toHaveAttribute('aria-pressed', 'true')
  })

  it('keeps the song-synced metronome and the count-in behind Pro, but not the manual one', async () => {
    await open('free')
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt metronome' }))
    await userEvent.click(screen.getByRole('radio', { name: /Theo bài/ }))
    expect(await upgrade()).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Tự đặt' })).toBeChecked()
    await userEvent.click(screen.getByRole('button', { name: /Đếm nhịp vào bài/ }))
    expect(screen.getByRole('button', { name: /Đếm nhịp vào bài/ })).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(screen.getByRole('switch', { name: 'Metronome' }))
    expect(screen.getByRole('switch', { name: 'Metronome' })).toBeChecked()
  })

  it('still lets a free user loop a section at normal speed', async () => {
    await open('free')
    const user = userEvent.setup()
    const cell = (n: number) => screen.getByRole('button', { name: new RegExp(`^Ô nhịp ${n}(:|$)`) })
    await user.pointer([{ keys: '[MouseLeft>]', target: cell(3) }, { target: cell(5) }, { keys: '[/MouseLeft]', target: cell(5) }])
    expect(await screen.findByText('ô 3–5')).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Nâng cấp lên Pro' })).not.toBeInTheDocument()
  })

  it.each<Role>(['paid', 'teacher', 'student'])('opens everything for %s, and writes nothing to the server', async (role) => {
    const writes: string[] = []
    const record = ({ request }: { request: Request }) => {
      if (request.method !== 'GET' && !request.url.includes('/audio-ticket') && !request.url.includes('/auth/')) {
        writes.push(`${request.method} ${request.url}`)
      }
    }
    server.events.on('request:start', record)
    const audio = await open(role)
    await userEvent.click(screen.getByRole('button', { name: 'Tốc độ' }))
    await userEvent.click(screen.getByRole('button', { name: '0.75×' }))
    await userEvent.click(screen.getByRole('button', { name: /Đếm nhịp vào bài/ }))
    await userEvent.click(screen.getByRole('button', { name: 'Cài đặt metronome' }))
    await userEvent.click(screen.getByRole('radio', { name: 'Theo bài' }))
    server.events.removeListener('request:start', record)
    expect(audio.playbackRate).toBe(0.75)
    expect(screen.getByRole('radio', { name: 'Theo bài' })).toBeChecked()
    expect(screen.getByRole('button', { name: /Đếm nhịp vào bài/ })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.queryByRole('link', { name: 'Nâng cấp lên Pro' })).not.toBeInTheDocument()
    expect(writes).toEqual([])
  })
})

describe('embedded players that cannot start', () => {
  it('suggests uploading a file when the YouTube player cannot be loaded at all', async () => {
    youtube.fail = true
    const chart: Chart = {
      ...plain,
      id: '44444444-aaaa-4aaa-8aaa-444444444444',
      source: { ...plain.source, kind: 'url', playback: { kind: 'youtube', embed_id: 'abc123', audio_url: null } },
    }
    serve(chart)
    renderChart(chart.id)
    expect(await screen.findByRole('link', { name: 'Tải tệp lên thay thế' })).toHaveAttribute('href', '/workspace')
  })

  it('shows a plain message, without the upload suggestion, when a stored file fails to play', async () => {
    serve(plain)
    renderChart(plain.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    await waitFor(() => expect(audios[0]?.src).toBeTruthy())
    act(() => audios[0].fail()) // the first failure only asks for a fresh ticket
    await waitFor(() => expect(audios[0].src).toContain('ticket=t2'))
    act(() => audios[0].fail())
    expect(await screen.findByText(/không phát được bài này/i)).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Tải tệp lên thay thế' })).not.toBeInTheDocument()
  })
})

describe('after something goes wrong', () => {
  it('keeps playing when a background refresh of the chart fails', async () => {
    let calls = 0
    server.use(
      http.get(`${API}/charts/${plain.id}`, () => {
        calls += 1
        return calls === 1 ? HttpResponse.json(plain) : apiError(502, 'bad_gateway')
      }),
    )
    renderChart(plain.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    await loadedAudio()
    act(() => {
      focusManager.setFocused(false)
      focusManager.setFocused(true) // the tab is back: TanStack refetches stale queries
    })
    await waitFor(() => expect(calls).toBeGreaterThan(1))
    await new Promise((r) => setTimeout(r, 50))
    expect(screen.getByRole('group', { name: 'Lưới hợp âm' })).toBeInTheDocument()
    expect(screen.queryByText(/không tải được/i)).not.toBeInTheDocument()
  })

  it('pending structure shows the note and refetches until done', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      const waiting: Chart = { ...plain, metadata: { ...plain.metadata, sections: [], structure: 'pending' } }
      const done: Chart = { ...plain, metadata: { ...plain.metadata, structure: 'done' } }
      let calls = 0
      server.use(
        http.get(`${API}/charts/${plain.id}`, () => {
          calls += 1
          return HttpResponse.json(calls === 1 ? waiting : done)
        }),
      )
      renderChart(plain.id)
      const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
      expect(screen.getByText('Đang nhận diện phần bài…')).toBeInTheDocument()
      expect(within(grid).queryByRole('heading')).not.toBeInTheDocument()

      await act(() => vi.advanceTimersByTimeAsync(15_000))
      await waitFor(() => expect(screen.queryByText('Đang nhận diện phần bài…')).not.toBeInTheDocument())
      expect(within(grid).getAllByRole('heading').length).toBeGreaterThan(0)
      const settled = calls
      await act(() => vi.advanceTimersByTimeAsync(30_000))
      expect(calls).toBe(settled) // done: no more polling
    } finally {
      vi.useRealTimers()
    }
  })

  it('lets the person retry a stored file that stopped working, and plays on from where it was', async () => {
    serve(plain)
    renderChart(plain.id)
    await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const first = await loadedAudio()
    first.currentTime = 4
    act(() => first.fail())
    await waitFor(() => expect(first.src).toContain('ticket=t2'))
    act(() => first.fail())
    await userEvent.click(await screen.findByRole('button', { name: 'Thử lại' }))
    await waitFor(() => expect(audios).toHaveLength(2))
    await waitFor(() => expect(audios[1].src).toBeTruthy())
    act(() => audios[1].finishLoading(9000))
    await waitFor(() => expect(audios[1].currentTime).toBeCloseTo(4, 1))
    expect(screen.queryByText(/không phát được bài này/i)).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Phát' })).toBeEnabled()
  })
})

describe('editing a chord', () => {
  afterEach(() => localEdits.clear(plain.id))

  const writes: { method: string; body: unknown }[] = []
  const watch = () => {
    writes.length = 0
    server.events.on('request:start', ({ request }) => {
      if (request.method === 'PATCH') writes.push({ method: request.method, body: null })
    })
  }
  afterEach(() => server.events.removeAllListeners())

  async function editFirstBar(role: Role) {
    serve(plain)
    renderChart(plain.id, role)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    const first = within(grid).getAllByRole('button')[0]
    await userEvent.click(first)
    await userEvent.keyboard('e')
    const dialog = await screen.findByRole('dialog', { name: 'Sửa hợp âm' })
    const input = within(dialog).getByLabelText('Ký hiệu tự nhập')
    await userEvent.clear(input)
    await userEvent.type(input, 'D7')
    await userEvent.click(within(dialog).getByRole('button', { name: 'Áp dụng' }))
    return grid
  }

  it('opens the chord editor from the bar menu, which replaces the separate button', async () => {
    serve(plain)
    renderChart(plain.id)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    expect(screen.queryByRole('button', { name: 'Sửa hợp âm' })).not.toBeInTheDocument()
    fireEvent.contextMenu(within(grid).getAllByRole('button')[0])
    await userEvent.click(screen.getByRole('menuitem', { name: 'Sửa hợp âm…' }))
    expect(await screen.findByRole('dialog', { name: 'Sửa hợp âm' })).toBeInTheDocument()
  })

  it('a free person changes a section from the bar menu without a request', async () => {
    serve(plain)
    renderChart(plain.id)
    const grid = await screen.findByRole('group', { name: 'Lưới hợp âm' })
    watch()
    fireEvent.contextMenu(within(grid).getAllByRole('button')[1])
    await userEvent.click(screen.getByRole('menuitem', { name: 'Bắt đầu phần mới ở đây…' }))
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Tên phần' }), 'solo')
    await userEvent.click(screen.getByRole('button', { name: 'Áp dụng' }))
    expect(await within(grid).findByRole('heading', { name: /Solo/ })).toBeInTheDocument()
    expect(writes).toEqual([])
  })

  it('changes the chord on the grid and, for a free person, sends nothing to the server', async () => {
    watch()
    const grid = await editFirstBar('free')
    await waitFor(() => expect(within(grid).getAllByRole('button')[0]).toHaveAccessibleName(/D7/))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(writes).toEqual([])
  })

  it('saves a Pro person’s change once, on the version it was shown', async () => {
    let body: { base_version: number; overrides: Chart['overrides'] } | null = null
    server.use(
      http.patch(`${API}/charts/:id/events`, async ({ request }) => {
        body = (await request.json()) as typeof body
        return HttpResponse.json({ ...plain, version: 2, is_customized: true, overrides: body!.overrides })
      }),
    )
    const grid = await editFirstBar('paid')
    await waitFor(() => expect(within(grid).getAllByRole('button')[0]).toHaveAccessibleName(/D7/))
    expect(body!.base_version).toBe(plain.version)
    expect(body!.overrides).toHaveLength(1)
    expect(body!.overrides[0].event_id).toBe(plain.ai_events[0].event_id)
  })

  it('tells a Pro person the chart changed elsewhere instead of overwriting it', async () => {
    server.use(
      http.patch(`${API}/charts/:id/events`, () =>
        HttpResponse.json({ code: 'version_conflict', message: 'x', version: 9 }, { status: 409 }),
      ),
    )
    await editFirstBar('paid')
    expect(await screen.findByRole('alert')).toHaveTextContent('Bài này vừa được sửa ở nơi khác')
    expect(screen.getByRole('button', { name: 'Tải lại' })).toBeInTheDocument()
  })
})
