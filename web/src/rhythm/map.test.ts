import { describe, expect, it } from 'vitest'
import type { AnalysisMetadata, RhythmEdits } from '../api/types'
import { rhythmMap, type RhythmBar } from './map'

interface GoldenBar {
  startMs: number
  endMs: number
  meter: string
  pulses: number[]
  accents: number[]
  section?: { label: string; number: number | null; letter: string }
}

interface GoldenCase {
  name: string
  metadata: AnalysisMetadata
  edits: RhythmEdits | null
  expect: { status: 'unknown' } | { status: 'bars'; source: string; bars: GoldenBar[] }
}

const golden = Object.values(
  import.meta.glob<{ cases: GoldenCase[] }>(
    '../../../contracts/fixtures/rhythm/rhythm_golden.json',
    { eager: true, import: 'default' },
  ),
)[0]

const asGolden = (bar: RhythmBar): GoldenBar => ({
  startMs: bar.startMs,
  endMs: bar.endMs,
  meter: `${bar.meter.numerator}/${bar.meter.denominator}`,
  pulses: bar.pulsesMs,
  accents: bar.accents,
  ...(bar.section ? { section: bar.section } : {}),
})

const base = golden.cases.find((c) => c.name === 'one 3/4 bar inside 4/4')!.metadata

describe('rhythmMap', () => {
  it('reads at least 14 golden cases', () => {
    expect(golden.cases.length).toBeGreaterThanOrEqual(14)
  })

  it.each(golden.cases.map((c) => [c.name, c] as const))(
    'every golden case maps to its bars: %s',
    (_name, c) => {
      const map = rhythmMap(c.metadata, c.edits)
      if (c.expect.status === 'unknown') {
        expect(map).toEqual({ status: 'unknown' })
        return
      }
      expect(map.status).toBe('bars')
      if (map.status !== 'bars') return
      expect(map.source).toBe(c.expect.source)
      expect(map.bars.map(asGolden)).toEqual(c.expect.bars)
      map.bars.forEach((bar, i) => expect(bar.index).toBe(i))
    },
  )

  it('marks a bar whose meter differs from the previous one', () => {
    const map = rhythmMap(base, null)
    if (map.status !== 'bars') throw new Error('expected bars')
    expect(map.bars.map((b) => b.meterChange)).toEqual([false, true, true])
  })

  it('keeps the tempo of each AI segment', () => {
    const c = golden.cases.find((g) => g.name === 'tempo change')!
    const map = rhythmMap(c.metadata, null)
    if (map.status !== 'bars') throw new Error('expected bars')
    expect(map.bars.map((b) => b.tempoBpm)).toEqual([120, 150])
  })

  it('an empty edit layer is the AI map', () => {
    const empty: RhythmEdits = {
      meter: null,
      tempo_scale: 1,
      shift_beats: 0,
      meter_changes: [],
      manual_grid: null,
      sections: null,
    }
    expect(rhythmMap(base, empty)).toEqual(rhythmMap(base, null))
  })

  it('bars continue over tracked beats after the last downbeat', () => {
    const rhythm = base.rhythm!
    const meta: AnalysisMetadata = {
      ...base,
      duration_ms: 8000,
      rhythm: {
        ...rhythm,
        beats_ms: Array.from({ length: 16 }, (_, i) => i * 500),
        downbeat_activation: Array.from({ length: 16 }, () => 0.5),
        downbeats_ms: [0, 2000],
        segments: [rhythm.segments[0]],
      },
    }
    const map = rhythmMap(meta, null)
    if (map.status !== 'bars') throw new Error('expected bars')
    expect(map.bars.map((b) => [b.startMs, b.endMs])).toEqual([
      [0, 2000],
      [2000, 4000],
      [4000, 6000],
      [6000, 8000],
    ])
  })

  it('an old chart without rhythm ignores meter edits', () => {
    const legacy = golden.cases.find((g) => g.name === 'legacy 4/4')!.metadata
    const edits: RhythmEdits = {
      meter: { numerator: 3, denominator: 4 },
      tempo_scale: 2,
      shift_beats: 1,
      meter_changes: [],
      manual_grid: null,
      sections: null,
    }
    const map = rhythmMap(legacy, edits)
    if (map.status !== 'bars') throw new Error('expected bars')
    expect(map.source).toBe('legacy')
    expect(map.bars.map((b) => b.startMs)).toEqual([0, 2000])
  })

  it('retains confident pickup pulses within one bar before the first downbeat', () => {
    const rhythm = base.rhythm!
    const meta: AnalysisMetadata = {
      ...base,
      duration_ms: 10_500,
      rhythm: {
        ...rhythm,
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
      },
    }
    const map = rhythmMap(meta, null)
    if (map.status !== 'bars') throw new Error('expected bars')
    expect(map.pickupPulsesMs).toEqual([2969])
    expect(map.bars[0].startMs).toBe(3747)
  })
})
