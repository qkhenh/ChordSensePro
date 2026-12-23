import { fireEvent, render, screen } from '@testing-library/react'
import { Profiler } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata, ChordEvent, WaveformPeaks } from '../api/types'
import { gridFor } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import type { Transport } from '../transport/types'
import { FALLBACK_WIDTH, WAVE_COLOR, WaveStrip, WINDOW_MS } from './WaveStrip'

const meta: AnalysisMetadata = {
  duration_ms: 30_000,
  key: { tonic: 'C', mode: 'major', confidence: 0.9 },
  beat_grid: {
    tempo_bpm: 120,
    tempo_confidence: 0.9,
    time_signature: { numerator: 4, denominator: 4 },
    beats_per_bar: 4,
    first_beat_offset_ms: 0,
    downbeats_ms: null,
  },
  model_version: 'm',
  pipeline_version: 'p',
  structure: 'unavailable',
  rhythm: null,
  sections: [],
}

const chord = (id: string, start: number, end: number, root: ChordEvent['chord']['root']): ChordEvent => ({
  event_id: id,
  start_ms: start,
  end_ms: end,
  chord: { root, quality: 'major', extension: 'none', bass: null },
  symbol: root,
  confidence: null,
  is_user_edited: false,
})
const events = [chord('a', 0, 2000, 'C'), chord('b', 2000, 4000, 'F'), chord('c', 10_000, 12_000, 'G')]
const grid = gridFor(meta, events)
const peaks: WaveformPeaks = { rate_hz: 100, peaks: Array.from({ length: 3000 }, (_, i) => 50 + (i % 100)) }

interface Drawn {
  texts: string[]
  placed: { text: string; x: number; y: number }[]
  rects: string[] // fill colours of every fillRect
}

/** A 2D context that records what is drawn; everything else is a no-op. */
function fakeContext(drawn: Drawn) {
  const state: Record<string, unknown> = { fillStyle: '', strokeStyle: '', font: '' }
  return new Proxy(state, {
    get(target, prop: string) {
      if (prop === 'fillText')
        return (text: string, x: number, y: number) => {
          drawn.texts.push(text)
          drawn.placed.push({ text, x, y })
        }
      if (prop === 'fillRect') return () => drawn.rects.push(String(target.fillStyle))
      if (prop === 'measureText') return (text: string) => ({ width: text.length * 8 })
      if (prop in target) return target[prop]
      return () => {}
    },
    set(target, prop: string, value) {
      target[prop] = value
      return true
    },
  })
}

function frames() {
  let next: FrameRequestCallback | null = null
  let time = 0
  return {
    raf: (cb: FrameRequestCallback) => {
      next = cb
      return 1
    },
    cancel: () => {
      next = null
    },
    step(n = 1) {
      for (let i = 0; i < n; i++) {
        const cb = next
        next = null
        time += 16
        cb?.(time)
      }
    },
  }
}

const transport = {
  state: 'playing' as Transport['state'],
  pos: 2000,
  currentTimeMs() {
    return this.pos
  },
  durationMs: () => 30_000,
  play: vi.fn(async () => {}),
  pause: vi.fn(),
}

let drawn: Drawn
let commits = 0

function show(props: { peaks?: WaveformPeaks | null; onSeek?: (ms: number) => void; events?: ChordEvent[] } = {}) {
  const loop = frames()
  const onSeek = props.onSeek ?? vi.fn()
  const view = render(
    <I18nProvider>
      <Profiler id="strip" onRender={() => (commits += 1)}>
        <WaveStrip
          transport={transport as unknown as Transport}
          grid={props.events ? gridFor(meta, props.events) : grid}
          effectiveEvents={props.events ?? events}
          mode="precise"
          style="pop"
          keyRef={meta.key}
          peaks={props.peaks === undefined ? peaks : props.peaks}
          onSeek={onSeek}
          raf={loop.raf}
          cancel={loop.cancel}
        />
      </Profiler>
    </I18nProvider>,
  )
  return { loop, onSeek, view, strip: screen.getByRole('slider', { name: /sóng âm/i }) }
}

beforeEach(() => {
  drawn = { texts: [], rects: [], placed: [] }
  commits = 0
  transport.state = 'playing'
  transport.pos = 2000
  transport.play.mockClear()
  transport.pause.mockClear()
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    () => fakeContext(drawn) as unknown as CanvasRenderingContext2D,
  )
})
afterEach(() => vi.restoreAllMocks())

const lastFrame = () => {
  drawn.texts.length = 0
  drawn.placed.length = 0
  drawn.rects.length = 0
}

describe('WaveStrip', () => {
  it('shows six seconds with the playhead in the middle', () => {
    expect(WINDOW_MS).toBe(6000)
    expect(FALLBACK_WIDTH).toBeGreaterThan(0)
  })

  it('draws chord labels for the visible window', () => {
    const { loop } = show()
    lastFrame()
    loop.step()
    // 2.0 s in the middle: the window is -1.0 s .. 5.0 s
    expect(drawn.texts).toEqual(expect.arrayContaining(['C', 'F']))
    expect(drawn.texts).not.toContain('G')
    expect(drawn.texts).toEqual(expect.arrayContaining(['0:01', '0:02', '0:03', '0:04']))
    expect(drawn.rects).toContain(WAVE_COLOR)
  })

  it('never draws two chord names on top of each other, even when the chords are very short', () => {
    // at 720 px per 6 s a one-letter name (20 px in this fake) covers 167 ms: chords 100 ms apart collide
    const close = [
      chord('a', 1000, 1100, 'C'),
      chord('b', 1100, 1200, 'F'),
      chord('c', 1200, 1300, 'G'),
      chord('d', 1300, 2500, 'D'),
    ]
    const { loop } = show({ events: close })
    lastFrame()
    loop.step()
    const names = drawn.placed.filter((p) => !/^\d+:\d\d$/.test(p.text)) // leave out the ruler
    expect(names).toHaveLength(4) // every chord keeps its name
    const width = (text: string) => text.length * 8 + 12
    for (let i = 0; i < names.length; i++) {
      for (let j = i + 1; j < names.length; j++) {
        const a = names[i]
        const b = names[j]
        const sameRow = a.y === b.y
        const apart = a.x + width(a.text) <= b.x || b.x + width(b.text) <= a.x
        expect(sameRow && !apart).toBe(false)
      }
    }
  })

  it('follows the song as it plays', () => {
    const { loop } = show()
    transport.pos = 11_000
    lastFrame()
    loop.step()
    expect(drawn.texts).toContain('G')
    expect(drawn.texts).not.toContain('C')
  })

  it('no peaks still draws ruler and chords', () => {
    const { loop } = show({ peaks: null })
    lastFrame()
    loop.step()
    expect(drawn.texts).toEqual(expect.arrayContaining(['C', 'F', '0:02']))
    expect(drawn.rects).not.toContain(WAVE_COLOR)
  })

  it('drag seeks to the released position and resumes playback', () => {
    transport.pos = 10_000
    const { loop, onSeek, strip } = show()
    fireEvent.pointerDown(strip, { clientX: 300, pointerId: 1 })
    expect(transport.pause).toHaveBeenCalledTimes(1)
    // 120 px to the right at 720 px per 6 s = 1 s back in the song
    fireEvent.pointerMove(strip, { clientX: 420, pointerId: 1 })
    lastFrame()
    loop.step()
    expect(drawn.texts).toContain('0:06') // the view follows the pointer: 9 s is now in the middle
    expect(onSeek).not.toHaveBeenCalled()
    fireEvent.pointerUp(strip, { clientX: 420, pointerId: 1 })
    expect(onSeek).toHaveBeenCalledWith(9000)
    expect(transport.play).toHaveBeenCalledTimes(1)
  })

  it('a drag while paused seeks without starting playback', () => {
    transport.state = 'paused'
    transport.pos = 10_000
    const { onSeek, strip } = show()
    fireEvent.pointerDown(strip, { clientX: 300, pointerId: 1 })
    fireEvent.pointerMove(strip, { clientX: 60, pointerId: 1 }) // 240 px left = 2 s ahead
    fireEvent.pointerUp(strip, { clientX: 60, pointerId: 1 })
    expect(onSeek).toHaveBeenCalledWith(12_000)
    expect(transport.pause).not.toHaveBeenCalled()
    expect(transport.play).not.toHaveBeenCalled()
  })

  it('never drags before the start or past the end', () => {
    transport.state = 'paused'
    transport.pos = 500
    const { onSeek, strip } = show()
    fireEvent.pointerDown(strip, { clientX: 0, pointerId: 1 })
    fireEvent.pointerMove(strip, { clientX: 700, pointerId: 1 })
    fireEvent.pointerUp(strip, { clientX: 700, pointerId: 1 })
    expect(onSeek).toHaveBeenLastCalledWith(0)
  })

  it('moves by a second with the arrows when focused, five with Shift, and keeps the keys to itself', () => {
    transport.pos = 10_000
    const { onSeek, strip } = show()
    const page = vi.fn()
    window.addEventListener('keydown', page)
    strip.focus()
    fireEvent.keyDown(strip, { key: 'ArrowRight' })
    expect(onSeek).toHaveBeenLastCalledWith(11_000)
    fireEvent.keyDown(strip, { key: 'ArrowLeft', shiftKey: true })
    expect(onSeek).toHaveBeenLastCalledWith(5000)
    expect(page).not.toHaveBeenCalled() // the page's bar-by-bar arrows do not also fire
    window.removeEventListener('keydown', page)
  })

  it('does not re-render per frame', () => {
    const { loop } = show()
    const before = commits
    for (let i = 0; i < 30; i++) {
      transport.pos += 16
      loop.step()
    }
    expect(commits).toBe(before)
  })

  it('stops drawing when it goes away', () => {
    const { loop, view } = show()
    view.unmount()
    lastFrame()
    loop.step()
    expect(drawn.texts).toEqual([])
  })
})
