import { describe, expect, it } from 'vitest'
import type { AnalysisMetadata, ChordEvent, ChordLabel, EventOverride } from '../api/types'
import { applyOverrides } from '../grid/effective'
import { gridFor } from '../grid/grid'
import { describeHarmony } from '../harmony/describe'
import { chordSymbol } from '../harmony/symbol'

// NFR-03: after a chord edit the grid and its harmony are recomputed in at most 50 ms on a 4x
// slower CPU, i.e. 12.5 ms here. Best of several runs, so one slow tick does not fail the build.
const EVENTS = 400
const BUDGET_MS = 50 / 4

const meta: AnalysisMetadata = {
  duration_ms: EVENTS * 2000,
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
const roots: ChordLabel['root'][] = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
const events: ChordEvent[] = Array.from({ length: EVENTS }, (_, i) => {
  const chord: ChordLabel = { root: roots[i % 7], quality: i % 2 ? 'minor' : 'major', extension: 'none', bass: null }
  return { event_id: `e${i}`, start_ms: i * 2000, end_ms: (i + 1) * 2000, chord, symbol: chordSymbol(chord), confidence: null, is_user_edited: false }
})

describe('editing one chord of a 400-event chart', () => {
  it('recomputes the timeline, the grid and every cell’s harmony inside the budget', () => {
    const key = meta.key
    for (const e of events) describeHarmony(e.chord, key) // the display has been drawn before the edit
    const timings: number[] = []
    for (let run = 0; run < 7; run++) {
      const edited: ChordLabel = { root: 'D', quality: 'dominant', extension: 'dom7', bass: run % 11 === 10 ? 'C' : null }
      const override: EventOverride = {
        event_id: 'e5',
        op: 'set',
        event: { ...events[5], chord: edited, symbol: chordSymbol(edited), is_user_edited: true },
      }
      const started = performance.now()
      const effective = applyOverrides(events, [override])
      const grid = gridFor(meta, effective)
      for (const bar of grid.bars) for (const c of bar.chords) describeHarmony(c.event.chord, key)
      timings.push(performance.now() - started)
    }
    expect(Math.min(...timings)).toBeLessThan(BUDGET_MS)
  })
})
