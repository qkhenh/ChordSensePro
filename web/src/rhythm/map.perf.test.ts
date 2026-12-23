import { describe, expect, it } from 'vitest'
import type { AnalysisMetadata } from '../api/types'
import { rhythmMap } from './map'

const BARS = 400
const BEAT_MS = 500

function chart(): AnalysisMetadata {
  const beats = Array.from({ length: BARS * 4 }, (_, i) => i * BEAT_MS)
  return {
    duration_ms: BARS * 4 * BEAT_MS,
    key: { tonic: 'C', mode: 'major', confidence: 0.9 },
    beat_grid: {
      tempo_bpm: 120,
      tempo_confidence: 0.9,
      time_signature: { numerator: 4, denominator: 4 },
      beats_per_bar: 4,
      first_beat_offset_ms: 0,
      downbeats_ms: null,
    },
    model_version: 'perf',
    pipeline_version: 'perf',
    structure: 'unavailable',
    rhythm: {
      status: 'detected',
      beats_ms: beats,
      downbeat_activation: beats.map((_, i) => (i % 4 === 0 ? 0.9 : 0.1)),
      downbeats_ms: beats.filter((_, i) => i % 4 === 0),
      segments: [
        {
          start_bar: 0,
          time_signature: { numerator: 4, denominator: 4 },
          beats_per_bar: 4,
          tempo_bpm: 120,
          accents: [0],
        },
      ],
      meter_confidence: 0.8,
      alternative: null,
      detector: 'perf',
    },
    sections: Array.from({ length: 20 }, (_, i) => ({
      start_ms: i * 40_000,
      end_ms: (i + 1) * 40_000,
      label: i % 2 === 0 ? 'verse' : 'chorus',
      number: null,
      confidence: null,
    })),
  }
}

describe('rhythmMap performance', () => {
  it('maps a 400-bar chart with a meter edit in under 5 ms', () => {
    const meta = chart()
    const edits = {
      meter: { numerator: 3, denominator: 4 } as const,
      tempo_scale: 1 as const,
      shift_beats: 1,
      meter_changes: [{ at_ms: 100_000, time_signature: { numerator: 7, denominator: 8 as const }, beats_per_bar: 7 }],
      manual_grid: null,
      sections: null,
    }
    for (let i = 0; i < 5; i++) rhythmMap(meta, edits) // warm up the JIT
    const runs = 20
    const t0 = performance.now()
    for (let i = 0; i < runs; i++) rhythmMap(meta, edits)
    const perMap = (performance.now() - t0) / runs
    const map = rhythmMap(meta, null)
    expect(map.status === 'bars' && map.bars.length).toBe(BARS)
    expect(perMap).toBeLessThan(5)
  })
})
