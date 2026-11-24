import { describe, expect, it } from 'vitest'
import type { AnalysisMetadata, RhythmEdits, SongSection } from '../api/types'
import { gridFor } from '../grid/grid'
import { barWithBeats, meterFrom, removeSection, shiftDownbeat, startSection, editSection } from './barEdits'

const EMPTY: RhythmEdits = { meter: null, tempo_scale: 1, shift_beats: 0, meter_changes: [], manual_grid: null, sections: null }

// 4/4 at 120 BPM, beats every 500 ms, four 2-second bars and a detected rhythm
const beats = Array.from({ length: 16 }, (_, i) => i * 500)
const meta: AnalysisMetadata = {
  duration_ms: 8000,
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
  rhythm: {
    status: 'detected',
    beats_ms: beats,
    downbeat_activation: beats.map(() => 0.5),
    downbeats_ms: [0, 2000, 4000, 6000],
    segments: [{ start_bar: 0, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4, tempo_bpm: 120, accents: [0] }],
    meter_confidence: 0.9,
    alternative: null,
    detector: 'test',
  },
  sections: [],
}
const grid = gridFor(meta, [])
const section = (start: number, end: number, label: SongSection['label'], number: number | null = null): SongSection => ({
  start_ms: start,
  end_ms: end,
  label,
  number,
  confidence: null,
})

describe('moving bar lines', () => {
  it('shift earlier saves shift -1, later +1, within ±16', () => {
    expect(shiftDownbeat(EMPTY, -1).shift_beats).toBe(-1)
    expect(shiftDownbeat({ ...EMPTY, shift_beats: 2 }, 1).shift_beats).toBe(3)
    expect(shiftDownbeat({ ...EMPTY, shift_beats: -16 }, -1).shift_beats).toBe(-16)
  })
})

describe('a bar of a different length', () => {
  it('bar with three beats adds two meter changes: 3/4 here, 4/4 again on the next downbeat', () => {
    const edits = barWithBeats(EMPTY, grid, 1, 3)
    expect(edits.meter_changes).toEqual([
      { at_ms: 2000, time_signature: { numerator: 3, denominator: 4 }, beats_per_bar: 3 },
      { at_ms: 3500, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4 },
    ])
    const after = gridFor(meta, [], edits)
    expect(after.bars.map((b) => b.startMs)).toEqual([0, 2000, 3500, 5500, 7500])
  })

  it('a longer bar reaches into the next one', () => {
    const edits = barWithBeats(EMPTY, grid, 1, 5)
    expect(edits.meter_changes.map((c) => c.at_ms)).toEqual([2000, 4500])
    expect(edits.meter_changes[0].time_signature).toEqual({ numerator: 5, denominator: 4 })
  })

  it('replaces the changes it overlaps and keeps the others in order', () => {
    const before: RhythmEdits = {
      ...EMPTY,
      meter_changes: [
        { at_ms: 2500, time_signature: { numerator: 2, denominator: 4 }, beats_per_bar: 2 },
        { at_ms: 6000, time_signature: { numerator: 3, denominator: 4 }, beats_per_bar: 3 },
      ],
    }
    expect(barWithBeats(before, grid, 1, 3).meter_changes.map((c) => c.at_ms)).toEqual([2000, 3500, 6000])
  })

  it('a last bar made shorter leaves its spare beat as a short bar of the old meter', () => {
    expect(barWithBeats(EMPTY, grid, 3, 3).meter_changes.map((c) => c.at_ms)).toEqual([6000, 7500])
  })

  it('a last bar made longer than the song gets no change after it', () => {
    expect(barWithBeats(EMPTY, grid, 3, 5).meter_changes.map((c) => c.at_ms)).toEqual([6000])
  })
})

describe('a meter from here on', () => {
  it('adds one change, in the beats of the bar it starts on', () => {
    const edits = meterFrom(EMPTY, grid, 2, { numerator: 3, denominator: 4 })
    expect(edits.meter_changes).toEqual([{ at_ms: 4000, time_signature: { numerator: 3, denominator: 4 }, beats_per_bar: 3 }])
  })

  it('replaces a change already on that bar', () => {
    const once = meterFrom(EMPTY, grid, 2, { numerator: 3, denominator: 4 })
    expect(meterFrom(once, grid, 2, { numerator: 2, denominator: 4 }).meter_changes).toHaveLength(1)
  })
})

describe('sections', () => {
  const sections = [section(0, 4000, 'verse', 1), section(4000, 8000, 'chorus')]

  it('new section here splits the section at the bar', () => {
    expect(startSection(sections, 2000, 8000, 'bridge', null)).toEqual([
      section(0, 2000, 'verse', 1),
      section(2000, 4000, 'bridge'),
      section(4000, 8000, 'chorus'),
    ])
  })

  it('a new section where one starts relabels it', () => {
    expect(startSection(sections, 4000, 8000, 'solo', 2)).toEqual([section(0, 4000, 'verse', 1), section(4000, 8000, 'solo', 2)])
  })

  it('a new section in a gap runs to the next section or the end', () => {
    expect(startSection([section(4000, 6000, 'chorus')], 2000, 8000, 'verse', null)).toEqual([
      section(2000, 4000, 'verse'),
      section(4000, 6000, 'chorus'),
    ])
    expect(startSection([], 2000, 8000, 'intro', null)).toEqual([section(2000, 8000, 'intro')])
  })

  it('editing a section changes its name and number only', () => {
    expect(editSection(sections, 4000, 'outro', 3)).toEqual([section(0, 4000, 'verse', 1), section(4000, 8000, 'outro', 3)])
  })

  it('removing a section gives its time to the one before', () => {
    expect(removeSection(sections, 4000)).toEqual([section(0, 8000, 'verse', 1)])
    expect(removeSection(sections, 0)).toEqual([section(4000, 8000, 'chorus')])
  })
})
