import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata } from '../api/types'
import { gridFor, type Grid } from '../grid/grid'
import type { PracticeController } from './controller'
import { useLoopRegion } from './useLoopRegion'

const meta = (duration: number): AnalysisMetadata => ({
  duration_ms: duration,
  key: { tonic: 'C', mode: 'major', confidence: 0.9 },
  beat_grid: {
    tempo_bpm: 120,
    tempo_confidence: 0.9,
    time_signature: { numerator: 4, denominator: 4 },
    beats_per_bar: 4,
    first_beat_offset_ms: 1000, // a one-second pre-roll, then 2-second bars
    downbeats_ms: null,
  },
  model_version: 'm',
  pipeline_version: 'p',
  structure: 'unavailable',
  rhythm: null,
  sections: [],
})
const ten = gridFor(meta(21_000), []) // bars 0..9
const six = gridFor(meta(13_000), []) // bars 0..5

function fakeController() {
  const loop = { setFromBars: vi.fn(() => true), clear: vi.fn() }
  return { controller: { loop } as unknown as PracticeController, loop }
}

function setup(grid: Grid = ten) {
  const { controller, loop } = fakeController()
  const hook = renderHook(({ g }: { g: Grid }) => useLoopRegion(g, controller), { initialProps: { g: grid } })
  return { ...hook, loop }
}

describe('useLoopRegion', () => {
  it('starts with no loop', () => {
    const { result } = setup()
    expect(result.current.range).toBeNull()
    expect(result.current.enabled).toBe(false)
  })

  it('setRange orders the ends and turns the loop on', () => {
    const { result, loop } = setup()
    act(() => result.current.setRange(5, 2))
    expect(result.current.range).toEqual({ from: 2, to: 5 })
    expect(result.current.enabled).toBe(true)
    expect(loop.setFromBars).toHaveBeenLastCalledWith(ten, 2, 5)
  })

  it('toggle off keeps the range and clears the controller loop', () => {
    const { result, loop } = setup()
    act(() => result.current.setRange(2, 5))
    act(() => result.current.toggle(0))
    expect(result.current.enabled).toBe(false)
    expect(result.current.range).toEqual({ from: 2, to: 5 })
    expect(loop.clear).toHaveBeenCalled()
  })

  it('toggle on again loops the same range', () => {
    const { result, loop } = setup()
    act(() => result.current.setRange(2, 5))
    act(() => result.current.toggle(0))
    loop.setFromBars.mockClear()
    act(() => result.current.toggle(0))
    expect(result.current.enabled).toBe(true)
    expect(loop.setFromBars).toHaveBeenLastCalledWith(ten, 2, 5)
  })

  it('toggle with no range loops the bar being played', () => {
    const { result, loop } = setup()
    act(() => result.current.toggle(7500)) // bar 3 runs 7000–9000
    expect(result.current.range).toEqual({ from: 3, to: 3 })
    expect(loop.setFromBars).toHaveBeenLastCalledWith(ten, 3, 3)
  })

  it('toggle in the pre-roll loops bar 1', () => {
    const { result } = setup()
    act(() => result.current.toggle(400))
    expect(result.current.range).toEqual({ from: 0, to: 0 })
  })

  it('a range past the end is clamped after the grid shrinks', () => {
    const { result, loop, rerender } = setup()
    act(() => result.current.setRange(8, 9))
    rerender({ g: six })
    expect(loop.setFromBars).toHaveBeenLastCalledWith(six, 5, 5)
    expect(result.current.range).toEqual({ from: 5, to: 5 })
  })

  it('a rebuilt grid keeps the loop while it is off', () => {
    const { result, loop, rerender } = setup()
    act(() => result.current.setRange(2, 3))
    act(() => result.current.toggle(0))
    loop.setFromBars.mockClear()
    rerender({ g: gridFor(meta(21_000), []) })
    expect(loop.setFromBars).not.toHaveBeenCalled()
  })

  it('clear forgets the range', () => {
    const { result, loop } = setup()
    act(() => result.current.setRange(2, 5))
    act(() => result.current.clear())
    expect(result.current.range).toBeNull()
    expect(result.current.enabled).toBe(false)
    expect(loop.clear).toHaveBeenCalled()
  })

  it('a song with no bars has nothing to loop', () => {
    const { result } = setup(gridFor(meta(500), []))
    act(() => result.current.toggle(100))
    expect(result.current.range).toBeNull()
    expect(result.current.enabled).toBe(false)
  })
})
