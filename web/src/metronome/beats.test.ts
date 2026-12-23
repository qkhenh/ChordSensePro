import { describe, expect, it } from 'vitest'
import type { AnalysisMetadata } from '../api/types'
import { gridFor } from '../grid/grid'
import { clampBpm, manualBeats, MAX_BPM, MIN_BPM, songBeats, subdivided } from './beats'

function meta(over: Partial<AnalysisMetadata['beat_grid']> = {}, duration = 20_000): AnalysisMetadata {
  return {
    duration_ms: duration,
    key: { tonic: 'C', mode: 'major', confidence: 0.9 },
    beat_grid: {
      tempo_bpm: 120,
      tempo_confidence: 0.9,
      time_signature: { numerator: 4, denominator: 4 },
      beats_per_bar: 4,
      first_beat_offset_ms: 0,
      downbeats_ms: null,
      ...over,
    },
    model_version: 'm',
    pipeline_version: 'p',
    structure: 'unavailable',
    rhythm: null,
    sections: [],
  }
}

describe('songBeats', () => {
  it('4/4 at 120 BPM: a beat every 500 ms, the first of each bar accented', () => {
    const beats = songBeats(gridFor(meta(), [])).beatsBetween(0, 4000)
    expect(beats.map((b) => b.ms)).toEqual([0, 500, 1000, 1500, 2000, 2500, 3000, 3500])
    expect(beats.map((b) => b.accent)).toEqual([true, false, false, false, true, false, false, false])
  })

  it('each beat says where it falls in its bar', () => {
    const beats = songBeats(gridFor(meta(), [])).beatsBetween(0, 2500)
    expect(beats.map((b) => b.pulse)).toEqual([0, 1, 2, 3, 0])
    expect(beats.map((b) => b.pulses)).toEqual([4, 4, 4, 4, 4])
    expect(beats[0].accents).toEqual([0])
  })

  it('windows are half open, so consecutive windows neither repeat nor skip a beat', () => {
    const source = songBeats(gridFor(meta(), []))
    const edges = [0, 700, 1500, 1501, 3300, 4000]
    const joined = edges.slice(0, -1).flatMap((from, i) => source.beatsBetween(from, edges[i + 1]))
    expect(joined).toEqual(source.beatsBetween(0, 4000))
  })

  it('song beats accent per bar: 6/8 tracked in dotted quarters clicks six pulses, accented on 1 and 4', () => {
    const grid = gridFor(
      meta({ tempo_bpm: 60, beats_per_bar: 2, time_signature: { numerator: 6, denominator: 8 } }),
      [],
    )
    const beats = songBeats(grid).beatsBetween(0, 4000)
    expect(beats.map((b) => [b.ms, b.accent])).toEqual([
      [0, true],
      [333, false],
      [667, false],
      [1000, true],
      [1333, false],
      [1667, false],
      [2000, true],
      [2333, false],
      [2667, false],
      [3000, true],
      [3333, false],
      [3667, false],
    ])
    expect(beats[0].accents).toEqual([0, 3])
  })

  it('irregular downbeats spread the beats evenly inside each bar', () => {
    const grid = gridFor(meta({ downbeats_ms: [0, 1900, 4100] }, 6000), [])
    const beats = songBeats(grid).beatsBetween(1900, 4100)
    expect(beats.map((b) => b.ms)).toEqual([1900, 2450, 3000, 3550])
    expect(beats[0].accent).toBe(true)
  })

  it('makes no click before the first beat', () => {
    const source = songBeats(gridFor(meta({ first_beat_offset_ms: 700 }), []))
    expect(source.beatsBetween(0, 700)).toEqual([])
    expect(source.beatsBetween(0, 701)[0]).toMatchObject({ ms: 700, accent: true })
  })

  it('an empty or reversed window has no beats', () => {
    const source = songBeats(gridFor(meta(), []))
    expect(source.beatsBetween(500, 500)).toEqual([])
    expect(source.beatsBetween(900, 100)).toEqual([])
  })

  it('a song with no bars has no beats', () => {
    const empty = gridFor(meta({ first_beat_offset_ms: 99_999 }), [])
    expect(songBeats(empty).beatsBetween(0, 50_000)).toEqual([])
  })

  it('clicks confident pickup beats before the first downbeat without accenting them', () => {
    const grid = gridFor(
      {
        ...meta({ first_beat_offset_ms: 3747 }, 10_500),
        rhythm: {
          status: 'detected',
          beats_ms: [2969, 3747, 4536, 5339, 6156, 6907, 7700, 8500, 9300],
          downbeat_activation: [0.18, 0.72, 0.05, 0.25, 0.04, 0.68, 0.05, 0.2, 0.04],
          downbeats_ms: [3747, 6907],
          segments: [
            {
              start_bar: 0,
              time_signature: { numerator: 4, denominator: 4 },
              beats_per_bar: 4,
              tempo_bpm: 72.7,
              accents: [0],
            },
          ],
          meter_confidence: 0.9,
          alternative: null,
          detector: 'beat_this',
        },
      },
      [],
    )
    const beats = songBeats(grid).beatsBetween(0, 5000)
    expect(beats.map((b) => [b.ms, b.accent, b.pulse, b.pulses])).toEqual([
      [2969, false, 3, 4],
      [3747, true, 0, 4],
      [4536, false, 1, 4],
    ])
  })
})

describe('manualBeats', () => {
  it('60 BPM in 4: a click every second, accent on every fourth', () => {
    const beats = manualBeats(60, 4).beatsBetween(0, 5000)
    expect(beats.map((b) => b.ms)).toEqual([0, 1000, 2000, 3000, 4000])
    expect(beats.map((b) => b.accent)).toEqual([true, false, false, false, true])
  })

  it('finds the beats in a window far from the start without drifting', () => {
    const beats = manualBeats(90, 3).beatsBetween(600_000, 601_000)
    expect(beats).toHaveLength(2)
    const k = beats[0].ms / (60_000 / 90)
    expect(k).toBeCloseTo(Math.round(k), 6) // on the beat grid, not between beats
    expect(beats[1].ms - beats[0].ms).toBeCloseTo(60_000 / 90, 6)
  })

  it('accents the downbeat by counting from zero in every window', () => {
    const source = manualBeats(120, 4)
    expect(source.beatsBetween(1900, 2100)).toMatchObject([{ ms: 2000, accent: true }])
    expect(source.beatsBetween(2400, 2600)).toMatchObject([{ ms: 2500, accent: false }])
  })

  it('a meter sets the pulses of a bar and the accented ones', () => {
    const beats = manualBeats(120, { numerator: 3, denominator: 4 }).beatsBetween(0, 3000)
    expect(beats.map((b) => b.ms)).toEqual([0, 500, 1000, 1500, 2000, 2500])
    expect(beats.map((b) => b.pulse)).toEqual([0, 1, 2, 0, 1, 2])
    expect(beats.every((b) => b.pulses === 3)).toBe(true)
    expect(beats.map((b) => b.accent)).toEqual([true, false, false, true, false, false])
  })

  it('manual seven-eight accents follow the given groups, or 1-3-5 by default', () => {
    const seven = { numerator: 7, denominator: 8 } as const
    const byDefault = manualBeats(120, seven).beatsBetween(0, 3500)
    expect(byDefault.slice(0, 7).map((b) => b.accent)).toEqual([true, false, true, false, true, false, false])
    expect(byDefault[1].ms).toBeCloseTo(500, 6) // 7/8 counts the eighth
    const grouped = manualBeats(120, seven, [0, 3]).beatsBetween(0, 3500)
    expect(grouped.slice(0, 7).map((b) => b.accent)).toEqual([true, false, false, true, false, false, false])
  })

  it('6/8 counts the dotted quarter: six pulses per bar, accents on 1 and 4', () => {
    const beats = manualBeats(60, { numerator: 6, denominator: 8 }).beatsBetween(0, 2000)
    expect(beats).toHaveLength(6)
    expect(beats[1].ms).toBeCloseTo(1000 / 3, 6)
    expect(beats.map((b) => b.accent)).toEqual([true, false, false, true, false, false])
    expect(beats[0].accents).toEqual([0, 3])
  })
})

describe('clampBpm', () => {
  it.each([
    [10, MIN_BPM],
    [29.9, MIN_BPM],
    [30, 30],
    [120, 120],
    [280, 280],
    [999, MAX_BPM],
  ])('%f becomes %f', (input, expected) => {
    expect(clampBpm(input)).toBe(expected)
  })

  it('keeps manualBeats inside the range too', () => {
    expect(manualBeats(10, 4).beatsBetween(0, 2001).map((b) => b.ms)).toEqual([0, 2000])
    expect(manualBeats(999, 4).beatsBetween(0, 215).length).toBe(2) // 280 BPM: every ~214.3 ms
  })
})

describe('manualBeats before its origin', () => {
  it('keeps clicking on the same grid, so a lead-in before bar 1 is counted in', () => {
    const beats = manualBeats(60, 4).beatsBetween(-2000, 1000)
    expect(beats.map((b) => b.ms)).toEqual([-2000, -1000, 0])
    expect(beats.map((b) => b.pulse)).toEqual([2, 3, 0])
    expect(beats.map((b) => b.accent)).toEqual([false, false, true])
  })
})

describe('subdivided', () => {
  it('1 is the source itself', () => {
    const source = manualBeats(60, 4)
    expect(subdivided(source, 1)).toBe(source)
  })

  it('eighths: one soft click halfway between beats', () => {
    const beats = subdivided(manualBeats(60, 4), 2).beatsBetween(0, 2000)
    expect(beats.map((b) => b.ms)).toEqual([0, 500, 1000, 1500])
    expect(beats.map((b) => b.sub === true)).toEqual([false, true, false, true])
    expect(beats.map((b) => b.accent)).toEqual([true, false, false, false])
  })

  it('triplets and sixteenths split the beat in three and four', () => {
    const triplets = subdivided(manualBeats(60, 4), 3).beatsBetween(0, 1000)
    expect(triplets.map((b) => Math.round(b.ms))).toEqual([0, 333, 667])
    const sixteenths = subdivided(manualBeats(60, 4), 4).beatsBetween(0, 1000)
    expect(sixteenths.map((b) => b.ms)).toEqual([0, 250, 500, 750])
  })

  it('a window that starts between two beats still gets the clicks inside it', () => {
    const beats = subdivided(manualBeats(60, 4), 4).beatsBetween(1200, 1800)
    expect(beats.map((b) => b.ms)).toEqual([1250, 1500, 1750])
    expect(beats.every((b) => b.sub)).toBe(true)
  })

  it('follows the uneven beats of a song: each gap is split on its own', () => {
    const source = {
      beatsBetween: (from: number, to: number) =>
        [0, 800, 1700]
          .filter((ms) => ms >= from && ms < to)
          .map((ms) => ({ ms, accent: ms === 0, pulse: 0, pulses: 4, accents: [0] })),
    }
    const beats = subdivided(source, 2).beatsBetween(0, 3000)
    expect(beats.map((b) => b.ms)).toEqual([0, 400, 800, 1250, 1700]) // nothing after the last beat
  })
})
