import { fireEvent, render, screen } from '@testing-library/react'
import { Profiler } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata, ChordEvent } from '../api/types'
import { gridFor, type Grid } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import type { Transport } from '../transport/types'
import { LoopOverview } from './LoopOverview'
import type { LoopRegion } from './useLoopRegion'

const WIDTH = 800
const meta = (bars: number, rhythm: AnalysisMetadata['rhythm'] = null): AnalysisMetadata => ({
  duration_ms: bars * 2000,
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
  rhythm,
  sections: [],
})
const twenty = gridFor(meta(20), []) // 2 s bars, 40 px each at 800 px

function frames() {
  let next: FrameRequestCallback | null = null
  return {
    raf: (cb: FrameRequestCallback) => {
      next = cb
      return 1
    },
    cancel: () => {
      next = null
    },
    step() {
      const cb = next
      next = null
      cb?.(0)
    },
  }
}

const transport = { pos: 0, currentTimeMs() { return this.pos } }
let commits = 0

function region(over: Partial<LoopRegion> = {}): LoopRegion {
  return { range: null, enabled: false, setRange: vi.fn(), toggle: vi.fn(), clear: vi.fn(), ...over }
}

function show(loop = region(), grid: Grid = twenty) {
  const loopFrames = frames()
  const onSeek = vi.fn()
  const view = render(
    <I18nProvider>
      <Profiler id="overview" onRender={() => (commits += 1)}>
        <LoopOverview grid={grid} transport={transport as unknown as Transport} loop={loop} onSeek={onSeek} raf={loopFrames.raf} cancel={loopFrames.cancel} />
      </Profiler>
    </I18nProvider>,
  )
  return { loop, onSeek, frames: loopFrames, view, track: screen.getByTestId('overview-track') }
}

const px = (el: Element, prop: 'left' | 'width') => Number.parseFloat((el as HTMLElement).style[prop])

beforeEach(() => {
  commits = 0
  transport.pos = 0
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
    left: 0, top: 0, right: WIDTH, bottom: 26, width: WIDTH, height: 26, x: 0, y: 0, toJSON: () => ({}),
  } as DOMRect)
})
afterEach(() => vi.restoreAllMocks())

describe('LoopOverview', () => {
  it('is named for screen readers', () => {
    show()
    expect(screen.getByRole('group', { name: 'Toàn bài và vòng lặp' })).toBeInTheDocument()
  })

  it('dragging across the bar creates a brace snapped to bars', () => {
    const { loop, onSeek, track } = show()
    fireEvent.pointerDown(track, { clientX: 90, pointerId: 1 })
    fireEvent.pointerMove(track, { clientX: 200, pointerId: 1 })
    fireEvent.pointerUp(track, { clientX: 330, pointerId: 1 })
    expect(loop.setRange).toHaveBeenCalledWith(2, 8)
    expect(onSeek).not.toHaveBeenCalled()
  })

  it('a click seeks instead', () => {
    const { loop, onSeek, track } = show()
    fireEvent.pointerDown(track, { clientX: 410, pointerId: 1 })
    fireEvent.pointerUp(track, { clientX: 412, pointerId: 1 })
    expect(onSeek).toHaveBeenCalledWith(20_500)
    expect(loop.setRange).not.toHaveBeenCalled()
  })

  it('draws the brace over its bars', () => {
    show(region({ range: { from: 2, to: 8 }, enabled: true }))
    const brace = screen.getByTestId('loop-brace')
    expect(px(brace, 'left')).toBe(80)
    expect(px(brace, 'width')).toBe(280)
  })

  it('dragging a handle moves that end', () => {
    const { loop } = show(region({ range: { from: 2, to: 8 }, enabled: true }))
    const end = screen.getByRole('slider', { name: 'Điểm kết thúc vòng lặp' })
    fireEvent.pointerDown(end, { clientX: 360, pointerId: 1 })
    fireEvent.pointerMove(end, { clientX: 450, pointerId: 1 })
    fireEvent.pointerUp(end, { clientX: 500, pointerId: 1 })
    expect(loop.setRange).toHaveBeenCalledWith(2, 12)
  })

  it('dragging the brace moves both ends', () => {
    const { loop } = show(region({ range: { from: 2, to: 8 }, enabled: true }))
    const body = screen.getByTestId('loop-brace')
    fireEvent.pointerDown(body, { clientX: 200, pointerId: 1 })
    fireEvent.pointerMove(body, { clientX: 240, pointerId: 1 })
    fireEvent.pointerUp(body, { clientX: 280, pointerId: 1 })
    expect(loop.setRange).toHaveBeenCalledWith(4, 10)
  })

  it('a moved brace stops at the end of the song', () => {
    const { loop } = show(region({ range: { from: 14, to: 18 }, enabled: true }))
    const body = screen.getByTestId('loop-brace')
    fireEvent.pointerDown(body, { clientX: 600, pointerId: 1 })
    fireEvent.pointerUp(body, { clientX: 760, pointerId: 1 })
    expect(loop.setRange).toHaveBeenCalledWith(15, 19)
  })

  it('arrow keys move a focused end by one bar', () => {
    const { loop } = show(region({ range: { from: 2, to: 8 }, enabled: true }))
    const start = screen.getByRole('slider', { name: 'Điểm bắt đầu vòng lặp' })
    expect(start).toHaveAttribute('aria-valuenow', '3') // bars counted from 1
    fireEvent.keyDown(start, { key: 'ArrowLeft' })
    expect(loop.setRange).toHaveBeenLastCalledWith(1, 8)
    fireEvent.keyDown(screen.getByRole('slider', { name: 'Điểm kết thúc vòng lặp' }), { key: 'ArrowRight' })
    expect(loop.setRange).toHaveBeenLastCalledWith(2, 9)
  })

  it('the brace is dimmed while the loop is off', () => {
    show(region({ range: { from: 2, to: 8 }, enabled: false }))
    expect(screen.getByTestId('loop-brace')).toHaveAttribute('data-enabled', 'false')
  })

  it('labels thin out on a long song', () => {
    show(region(), gridFor(meta(900), []))
    const lefts = screen.getAllByTestId('overview-label').map((l) => px(l, 'left'))
    expect(lefts.length).toBeGreaterThan(3)
    for (let i = 1; i < lefts.length; i++) expect(lefts[i] - lefts[i - 1]).toBeGreaterThanOrEqual(28)
  })

  it('numbers every bar of a short song', () => {
    show(region(), gridFor(meta(3), []))
    expect(screen.getAllByTestId('overview-label').map((l) => l.textContent)).toEqual(['1', '2', '3'])
  })

  it('a one-bar loop stays at least 8 px wide', () => {
    show(region({ range: { from: 5, to: 5 }, enabled: true }), gridFor(meta(900), []))
    expect(px(screen.getByTestId('loop-brace'), 'width')).toBeGreaterThanOrEqual(8)
  })

  it('the playhead moves without re-rendering', () => {
    const { frames: loopFrames } = show()
    const head = screen.getByTestId('overview-playhead')
    const before = commits
    transport.pos = 10_000
    loopFrames.step()
    expect(head.style.left).toBe('25%')
    transport.pos = 30_000
    loopFrames.step()
    expect(head.style.left).toBe('75%')
    expect(commits).toBe(before)
  })

  it('unknown rhythm shows cells without numbers', () => {
    const chord = (id: string, start: number, end: number): ChordEvent => ({
      event_id: id,
      start_ms: start,
      end_ms: end,
      chord: { root: 'C', quality: 'major', extension: 'none', bass: null },
      symbol: 'C',
      confidence: null,
      is_user_edited: false,
    })
    const unknown = meta(20, {
      status: 'unknown', beats_ms: [], downbeat_activation: [], downbeats_ms: [], segments: [],
      meter_confidence: 0, alternative: null, detector: 't',
    })
    const { loop, track } = show(region(), gridFor(unknown, [chord('a', 0, 10_000), chord('b', 10_000, 25_000)]))
    expect(screen.queryAllByTestId('overview-label')).toHaveLength(0)
    expect(screen.getAllByTestId('overview-cell')).toHaveLength(2)
    fireEvent.pointerDown(track, { clientX: 20, pointerId: 1 })
    fireEvent.pointerUp(track, { clientX: 300, pointerId: 1 })
    expect(loop.setRange).toHaveBeenCalledWith(0, 1)
  })

  it('stops the playhead loop when it goes away', () => {
    const { frames: loopFrames, view } = show()
    view.unmount()
    transport.pos = 10_000
    expect(() => loopFrames.step()).not.toThrow()
  })
})
