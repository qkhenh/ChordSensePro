import { describe, expect, it } from 'vitest'
import type { ChordEvent } from '../api/types'
import type { Bar, BarChord } from './grid'
import { barSlots } from './barLayout'

const event = (id: string, start: number, end: number): ChordEvent => ({
  event_id: id,
  start_ms: start,
  end_ms: end,
  symbol: id,
  chord: { root: 'C', quality: 'major', extension: 'none', bass: null },
  confidence: null,
  is_user_edited: false,
})

/** A 4/4 bar from 2000 to 4000 ms (beats every 500 ms) holding the given chords. */
function bar(chords: BarChord[]): Bar {
  return {
    index: 1,
    startMs: 2000,
    endMs: 4000,
    pulsesMs: [2000, 2500, 3000, 3500],
    accents: [0],
    meter: { numerator: 4, denominator: 4 },
    tempoBpm: 120,
    beatsPerBar: 4,
    meterChange: false,
    free: false,
    chords,
  }
}

const part = (id: string, from: number, to: number, startsHere = true): BarChord => ({
  event: event(id, startsHere ? from : 0, to),
  fromMs: from,
  toMs: to,
  startsHere,
})

const summary = (b: Bar) => barSlots(b).map((s) => (s.kind === 'gap' ? `gap ${s.grow}` : `${s.chord.event.event_id} ${s.grow}`))

describe('barSlots', () => {
  it('gives each chord a share of the bar as long as it lasts', () => {
    expect(summary(bar([part('C', 2000, 3000), part('G', 3000, 4000)]))).toEqual(['C 0.5', 'G 0.5'])
  })

  it('keeps the silence before a chord that starts after the downbeat', () => {
    expect(summary(bar([part('F', 2500, 4000)]))).toEqual(['gap 0.25', 'F 0.75'])
  })

  it('keeps a gap between two chords that do not touch', () => {
    expect(summary(bar([part('C', 2000, 2500), part('G', 3000, 4000)]))).toEqual(['C 0.25', 'gap 0.25', 'G 0.5'])
  })

  it('does not name again a chord carried over from the previous bar for less than a beat', () => {
    // 2000-2300: the end of the previous bar's chord; its name would sit on top of the next one
    expect(summary(bar([part('D', 2000, 2300, false), part('Bm', 2300, 4000)]))).toEqual(['gap 0.15', 'Bm 0.85'])
  })

  it('names a carried-over chord that lasts at least a beat', () => {
    const slots = barSlots(bar([part('D', 2000, 2500, false), part('Bm', 2500, 4000)]))
    expect(slots.map((s) => s.kind)).toEqual(['chord', 'chord'])
    expect(slots[0].kind === 'chord' && slots[0].chord.startsHere).toBe(false)
  })

  it('returns nothing for an empty bar', () => {
    expect(barSlots(bar([]))).toEqual([])
  })
})
