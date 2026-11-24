import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata } from '../api/types'
import { gridFor } from '../grid/grid'
import type { BeatSource } from '../metronome/beats'
import type { PlaybackClock, SchedulerOptions } from '../metronome/scheduler'
import type { Transport } from '../transport/types'
import { resetAudioContext } from './audio'
import { PracticeController } from './controller'
import { useMetronome } from './useMetronome'

interface FakeScheduler {
  ctx: unknown
  source: BeatSource
  clock: PlaybackClock
  opts: SchedulerOptions
  start: ReturnType<typeof vi.fn>
  stop: ReturnType<typeof vi.fn>
  reset: ReturnType<typeof vi.fn>
  setTimbre: ReturnType<typeof vi.fn>
  setVolume: ReturnType<typeof vi.fn>
}

const made = vi.hoisted(() => ({ schedulers: [] as unknown[] }))
vi.mock('../metronome/scheduler', () => ({
  MetronomeScheduler: class {
    start = vi.fn()
    stop = vi.fn()
    reset = vi.fn()
    setTimbre = vi.fn()
    setVolume = vi.fn()
    constructor(ctx: unknown, source: unknown, clock: unknown, opts: unknown) {
      Object.assign(this, { ctx, source, clock, opts })
      made.schedulers.push(this)
    }
  },
}))

const latest = () => (made.schedulers as FakeScheduler[])[made.schedulers.length - 1]

function buildMeta(tempoBpm: number, firstBeatOffsetMs = 3747): AnalysisMetadata {
  return {
    duration_ms: 20_000,
    key: { tonic: 'A', mode: 'major', confidence: 0.9 },
    beat_grid: {
      tempo_bpm: tempoBpm,
      tempo_confidence: 0.9,
      time_signature: { numerator: 4, denominator: 4 },
      beats_per_bar: 4,
      first_beat_offset_ms: firstBeatOffsetMs,
      downbeats_ms: null,
    },
    model_version: 'm',
    pipeline_version: 'p',
    structure: 'unavailable',
    rhythm: null,
    sections: [],
  }
}

describe('useMetronome', () => {
  const ctx = {
    currentTime: 5.0,
    state: 'running',
    resume: vi.fn(async () => {}),
    close: vi.fn(async () => {}),
  }

  beforeEach(() => {
    made.schedulers.length = 0
    vi.stubGlobal('AudioContext', function () {
      return ctx
    })
  })

  afterEach(async () => {
    await resetAudioContext()
    vi.unstubAllGlobals()
  })

  it('anchors manual mode beat 1 to firstBarMs when starting inside the pre-roll intro', async () => {
    const grid = gridFor(buildMeta(73, 3747), [])
    const transport = {
      state: 'playing' as const,
      pos: 0,
      capabilities: { rate: true },
      currentTimeMs() {
        return this.pos
      },
      play: vi.fn(async () => {}),
    }
    const controller = new PracticeController(
      { seek: (ms) => { transport.pos = ms }, currentTimeMs: () => transport.pos },
      grid,
    )

    const { result } = renderHook(() =>
      useMetronome({
        transport: transport as unknown as Transport,
        grid,
        controller,
        rate: 1,
        songSync: false,
      }),
    )

    await act(async () => {
      await result.current.setEnabled(true)
    })

    const sched = latest()
    // At 0 ms (before firstBarMs = 3747 ms) songMs is negative: the lead-in is clicked on the grid
    // of bar 1, counted backwards, so the player is counted in (owner 2026-11-11).
    expect(sched.clock.sample().songMs).toBe(-3747)
    const leadIn = sched.source.beatsBetween(-1700, -100)
    expect(leadIn.map((b) => b.pulse)).toEqual([2, 3])
    expect(leadIn.every((b) => !b.accent)).toBe(true)

    // At 3747 ms (firstBarMs), songMs reaches 0 and beat 1 fires with accent
    transport.pos = 3747
    expect(sched.clock.sample().songMs).toBe(0)
    expect(sched.source.beatsBetween(0, 100)[0]).toMatchObject({ ms: 0, accent: true, pulse: 0 })
  })

  it('syncs manual bpm and meter when the chart grid changes after redetect or tempo_scale edit', () => {
    const initialGrid = gridFor(buildMeta(144, 3747), [])
    const updatedGrid = gridFor(
      {
        ...buildMeta(73, 3747),
        beat_grid: {
          ...buildMeta(73, 3747).beat_grid,
          time_signature: { numerator: 3, denominator: 4 },
          beats_per_bar: 3,
        },
      },
      [],
    )

    const { result, rerender } = renderHook(
      ({ g }) =>
        useMetronome({
          transport: null,
          grid: g,
          controller: null,
          rate: 1,
          songSync: false,
        }),
      { initialProps: { g: initialGrid } },
    )

    expect(result.current.bpm).toBe(144)
    expect(result.current.meter).toEqual({ numerator: 4, denominator: 4 })

    rerender({ g: updatedGrid })

    expect(result.current.bpm).toBe(73)
    expect(result.current.meter).toEqual({ numerator: 3, denominator: 4 })
  })
})
