import { describe, expect, it } from 'vitest'
import type { AnalysisMetadata, AnalysisResult, ChordEvent } from '../api/types'
import { gridFor } from './grid'

const results = Object.values(
  import.meta.glob<AnalysisResult>('../../../contracts/fixtures/results/*.json', {
    eager: true,
    import: 'default',
  }),
)

interface Opts {
  tempo?: number
  offset?: number
  perBar?: number
  signature?: [number, number]
  duration?: number
  downbeats?: number[] | null
}

function meta({ tempo = 120, offset = 0, perBar = 4, signature = [4, 4], duration = 20000, downbeats = null }: Opts = {}): AnalysisMetadata {
  return {
    duration_ms: duration,
    key: { tonic: 'C', mode: 'major', confidence: 0.9 },
    beat_grid: {
      tempo_bpm: tempo,
      tempo_confidence: 0.9,
      time_signature: { numerator: signature[0], denominator: signature[1] as 4 },
      beats_per_bar: perBar,
      first_beat_offset_ms: offset,
      downbeats_ms: downbeats,
    },
    model_version: 'm',
    pipeline_version: 'p',
    structure: 'unavailable',
    rhythm: null,
    sections: [],
  }
}

const chord = (id: string, start: number, end: number, symbol = 'C'): ChordEvent => ({
  event_id: id,
  start_ms: start,
  end_ms: end,
  chord: { root: 'C', quality: 'major', extension: 'none', bass: null },
  symbol,
  confidence: null,
  is_user_edited: false,
})

describe('bar boundaries', () => {
  it('4/4 at 120 BPM with no offset: bar k starts at k·2000 ms with beats every 500 ms', () => {
    const grid = gridFor(meta(), [])
    expect(grid.bars.slice(0, 3).map((b) => b.startMs)).toEqual([0, 2000, 4000])
    expect(grid.bars[1].pulsesMs).toEqual([2000, 2500, 3000, 3500])
    expect(grid.bars).toHaveLength(10)
  })

  it('the first beat offset shifts everything and leaves a pre-roll before it', () => {
    const grid = gridFor(meta({ offset: 350 }), [])
    expect(grid.firstBarMs).toBe(350)
    expect(grid.bars[0].startMs).toBe(350)
    expect(grid.bars[1].startMs).toBe(2350)
    expect(grid.barAtMs(349)).toBe(-1)
    expect(grid.barAtMs(350)).toBe(0)
  })

  it('3/4 at 90 BPM has 2000 ms bars of three beats', () => {
    const grid = gridFor(meta({ tempo: 90, perBar: 3, signature: [3, 4] }), [])
    expect(grid.bars[0].endMs - grid.bars[0].startMs).toBe(2000)
    expect(grid.bars[0].pulsesMs).toEqual([0, 667, 1333])
  })

  it('six-eight bar has six pulses accented on one and four', () => {
    const grid = gridFor(meta({ tempo: 60, perBar: 2, signature: [6, 8] }), [])
    expect(grid.bars[0].pulsesMs).toEqual([0, 333, 667, 1000, 1333, 1667])
    expect(grid.bars[0].accents).toEqual([0, 3])
    expect(grid.bars[0].meter).toEqual({ numerator: 6, denominator: 8 })
    expect(grid.bars[1].startMs).toBe(2000)
  })

  it('a fractional tempo does not drift: bar 100 stays within a millisecond of the exact value', () => {
    const grid = gridFor(meta({ tempo: 133.33, offset: 123, duration: 400_000 }), [])
    const exact = 123 + 100 * ((4 * 60000) / 133.33)
    expect(Math.abs(grid.bars[100].startMs - exact)).toBeLessThanOrEqual(1)
  })

  it('the last bar is cut at the end of the song', () => {
    const grid = gridFor(meta({ duration: 9000 }), [])
    const last = grid.bars[grid.bars.length - 1]
    expect([last.startMs, last.endMs]).toEqual([8000, 9000])
    expect(last.pulsesMs).toEqual([8000, 8500]) // only the beats that still fit
  })

  it('explicit downbeats win over the interpolated grid (rubato)', () => {
    const grid = gridFor(meta({ downbeats: [0, 1900, 4100], duration: 6000 }), [])
    expect(grid.bars.map((b) => [b.startMs, b.endMs])).toEqual([
      [0, 1900],
      [1900, 4100],
      [4100, 6000],
    ])
    expect(grid.bars[0].pulsesMs).toEqual([0, 475, 950, 1425])
    expect(grid.bars[1].pulsesMs[1]).toBe(1900 + 550)
  })

  it('downbeats that start late leave a pre-roll, and ones past the end are dropped', () => {
    const grid = gridFor(meta({ downbeats: [700, 2700, 99999], duration: 5000 }), [])
    expect(grid.firstBarMs).toBe(700)
    expect(grid.bars).toHaveLength(2)
    expect(grid.barAtMs(699)).toBe(-1)
  })

  it('an offset beyond the end of the song gives no bars at all', () => {
    const grid = gridFor(meta({ offset: 30000, duration: 9000 }), [])
    expect(grid.bars).toHaveLength(0)
    expect(grid.barAtMs(5000)).toBe(-1)
  })
})

describe('a detected rhythm', () => {
  const rhythm = (segments: [number, number, number][], downbeats: number[], beats: number[]): AnalysisMetadata['rhythm'] => ({
    status: 'detected',
    beats_ms: beats,
    downbeat_activation: beats.map((b) => (downbeats.includes(b) ? 1 : 0.1)),
    downbeats_ms: downbeats,
    segments: segments.map(([startBar, numerator, perBar]) => ({
      start_bar: startBar,
      time_signature: { numerator, denominator: 4 },
      beats_per_bar: perBar,
      tempo_bpm: 120,
      accents: [0],
    })),
    meter_confidence: 0.8,
    alternative: null,
    detector: 'test',
  })

  it('three-four bar inside four-four', () => {
    const beats = Array.from({ length: 11 }, (_, i) => i * 500)
    const grid = gridFor({ ...meta({ duration: 5500 }), rhythm: rhythm([[0, 4, 4], [1, 3, 3], [2, 4, 4]], [0, 2000, 3500], beats) }, [])
    expect(grid.rhythm).toBe('bars')
    expect(grid.bars.map((b) => b.pulsesMs.length)).toEqual([4, 3, 4])
    expect(grid.bars.map((b) => b.meterChange)).toEqual([false, true, true])
    expect(grid.bars.map((b) => b.free)).toEqual([false, false, false])
    expect(grid.bars[1].tempoBpm).toBe(120)
  })

  it('carries the section that starts on a bar', () => {
    const beats = Array.from({ length: 8 }, (_, i) => i * 500)
    const grid = gridFor(
      {
        ...meta({ duration: 4000 }),
        rhythm: rhythm([[0, 4, 4]], [0, 2000], beats),
        sections: [{ start_ms: 2000, end_ms: 4000, label: 'chorus', number: null, confidence: null }],
      },
      [],
    )
    expect(grid.bars[0].section).toBeUndefined()
    expect(grid.bars[1].section).toEqual({ label: 'chorus', number: null, letter: 'A' })
  })

  it('unknown rhythm gives one free cell per chord and no pulses', () => {
    const unknown: AnalysisMetadata['rhythm'] = {
      status: 'unknown',
      beats_ms: [],
      downbeat_activation: [],
      downbeats_ms: [],
      segments: [],
      meter_confidence: 0,
      alternative: null,
      detector: 'test',
    }
    const events = [chord('b', 3000, 7000, 'F'), chord('a', 500, 3000, 'C')]
    const grid = gridFor({ ...meta({ duration: 9000 }), rhythm: unknown }, events)
    expect(grid.rhythm).toBe('unknown')
    expect(grid.bars.map((b) => [b.startMs, b.endMs, b.free, b.pulsesMs.length, b.meter])).toEqual([
      [500, 3000, true, 0, null],
      [3000, 7000, true, 0, null],
    ])
    expect(grid.bars.map((b) => b.chords.map((c) => c.event.symbol))).toEqual([['C'], ['F']])
    expect(grid.barAtMs(4000)).toBe(1)
    expect(grid.firstBarMs).toBe(500)
  })

  it('person edits apply on top of the AI rhythm', () => {
    const beats = Array.from({ length: 12 }, (_, i) => i * 500)
    const edited = gridFor({ ...meta({ duration: 6000 }), rhythm: rhythm([[0, 4, 4]], [0, 2000, 4000], beats) }, [], {
      meter: { numerator: 3, denominator: 4 },
      tempo_scale: 1,
      shift_beats: 0,
      meter_changes: [],
      manual_grid: null,
      sections: null,
    })
    expect(edited.bars.map((b) => b.pulsesMs.length)).toEqual([3, 3, 3, 3])
  })

  it('exposes pickupPulsesMs before firstBarMs', () => {
    const beats = [2969, 3747, 4536, 5339, 6156, 6907, 7700, 8500, 9300]
    const grid = gridFor(
      {
        ...meta({ duration: 10_500 }),
        rhythm: rhythm([[0, 4, 4]], [3747, 6907], beats),
      },
      [],
    )
    expect(grid.firstBarMs).toBe(3747)
    expect(grid.pickupPulsesMs).toEqual([2969])
  })
})

describe('looking a time up', () => {
  const grid = gridFor(meta({ duration: 9000 }), [])

  it('finds the bar that contains a time, boundaries belonging to the later bar', () => {
    expect(grid.barAtMs(0)).toBe(0)
    expect(grid.barAtMs(1999)).toBe(0)
    expect(grid.barAtMs(2000)).toBe(1)
  })

  it('stays on the last bar at and after the end so the playhead does not vanish', () => {
    expect(grid.barAtMs(8999)).toBe(4)
    expect(grid.barAtMs(9000)).toBe(4)
    expect(grid.barAtMs(60000)).toBe(4)
  })

  it('reads a bar back as milliseconds', () => {
    expect(grid.barStartMs(2)).toBe(4000)
    expect(grid.barEndMs(2)).toBe(6000)
    expect(grid.barEndMs(4)).toBe(9000)
  })

  it('is exact on every bar of every fixture: a time inside a bar finds that bar', () => {
    for (const result of results) {
      const g = gridFor(result.metadata, result.chord_events)
      for (const bar of g.bars) {
        expect(g.barAtMs(bar.startMs)).toBe(bar.index)
        expect(g.barAtMs(bar.endMs - 1)).toBe(bar.index)
      }
    }
  })
})

describe('placing chords in bars', () => {
  it('splits an event across the bars it spans and marks where it starts', () => {
    const grid = gridFor(meta({ duration: 12000 }), [chord('e1', 5000, 9000)])
    const spans = grid.bars
      .filter((b) => b.chords.length > 0)
      .map((b) => [b.index, b.chords[0].fromMs, b.chords[0].toMs, b.chords[0].startsHere])
    expect(spans).toEqual([
      [2, 5000, 6000, true],
      [3, 6000, 8000, false],
      [4, 8000, 9000, false],
    ])
  })

  it('keeps two chords of one bar in time order', () => {
    const grid = gridFor(meta(), [chord('a', 0, 1000, 'C'), chord('b', 1000, 2000, 'G')])
    expect(grid.bars[0].chords.map((c) => c.event.symbol)).toEqual(['C', 'G'])
  })

  it('leaves the bars before the first chord empty', () => {
    const grid = gridFor(meta(), [chord('a', 4000, 6000)])
    expect(grid.bars[0].chords).toEqual([])
    expect(grid.bars[2].chords).toHaveLength(1)
  })

  it('clips an event that begins in the pre-roll', () => {
    const grid = gridFor(meta({ offset: 1000 }), [chord('a', 0, 3000)])
    expect(grid.bars[0].chords[0]).toMatchObject({ fromMs: 1000, toMs: 3000, startsHere: false })
  })

  it('drops events entirely before the first bar or after the song', () => {
    const grid = gridFor(meta({ offset: 1000, duration: 5000 }), [chord('a', 0, 800), chord('b', 6000, 7000)])
    expect(grid.bars.every((b) => b.chords.length === 0)).toBe(true)
  })

  it('still draws the bars when there are no events', () => {
    expect(gridFor(meta({ duration: 9000 }), []).bars).toHaveLength(5)
  })

  it('covers every event of every fixture completely', () => {
    for (const result of results) {
      const g = gridFor(result.metadata, result.chord_events)
      for (const e of result.chord_events) {
        const covered = g.bars
          .flatMap((b) => b.chords)
          .filter((c) => c.event.event_id === e.event_id)
          .reduce((sum, c) => sum + (c.toMs - c.fromMs), 0)
        expect(covered).toBe(Math.min(e.end_ms, g.durationMs) - Math.max(e.start_ms, g.firstBarMs))
      }
    }
  })
})

describe('properties', () => {
  // mulberry32: a small seeded generator so a failure can be replayed
  function random(seed: number) {
    let a = seed
    return () => {
      a |= 0
      a = (a + 0x6d2b79f5) | 0
      let t = Math.imul(a ^ (a >>> 15), 1 | a)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }
  }

  it('bars tile the song and every time maps to the bar that contains it', () => {
    const rnd = random(20261026)
    for (let run = 0; run < 500; run++) {
      const grid = gridFor(
        meta({
          tempo: Math.round((40 + rnd() * 200) * 10) / 10,
          offset: Math.floor(rnd() * 2000),
          perBar: 1 + Math.floor(rnd() * 12),
          duration: 10_000 + Math.floor(rnd() * 50_000),
        }),
        [],
      )
      for (let i = 0; i + 1 < grid.bars.length; i++) {
        expect(grid.bars[i].endMs).toBe(grid.bars[i + 1].startMs)
      }
      const ms = Math.floor(grid.firstBarMs + rnd() * (grid.durationMs - grid.firstBarMs))
      const index = grid.barAtMs(ms)
      expect(grid.barStartMs(index)).toBeLessThanOrEqual(ms)
      expect(ms).toBeLessThan(grid.barEndMs(index))
    }
  })
})
