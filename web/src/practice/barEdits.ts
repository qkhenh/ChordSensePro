import type { MeterChange, RhythmEdits, SectionLabel, SongSection, TimeSignature } from '../api/types'
import type { Grid } from '../grid/grid'

const MAX_SHIFT = 16

/** Every bar line one beat earlier (-1) or later (+1). */
export function shiftDownbeat(edits: RhythmEdits, by: -1 | 1): RhythmEdits {
  return { ...edits, shift_beats: Math.min(MAX_SHIFT, Math.max(-MAX_SHIFT, (edits.shift_beats ?? 0) + by)) }
}

/** The tracked (felt) beats of the song from bar `from` on, as the grid shows them. */
function beatsFrom(grid: Grid, from: number): number[] {
  const out: number[] = []
  for (const bar of grid.bars.slice(from)) {
    if (!bar.meter || !bar.beatsPerBar) break
    const step = bar.pulsesMs.length % bar.beatsPerBar === 0 ? bar.pulsesMs.length / bar.beatsPerBar : 1
    for (let i = 0; i < bar.pulsesMs.length; i += Math.max(1, step)) out.push(bar.pulsesMs[i])
  }
  return out
}

function withChanges(edits: RhythmEdits, drop: (c: MeterChange) => boolean, add: MeterChange[]): RhythmEdits {
  const kept = (edits.meter_changes ?? []).filter((c) => !drop(c))
  return { ...edits, meter_changes: [...kept, ...add].sort((a, b) => a.at_ms - b.at_ms) }
}

/**
 * "This bar has N beats": a meter change at the bar and one bringing its meter back on the beat
 * where the next bar now starts. N counts the beats a person feels (dotted quarters in 6/8).
 */
export function barWithBeats(edits: RhythmEdits, grid: Grid, index: number, beats: number): RhythmEdits {
  const bar = grid.bars[index]
  if (!bar?.meter || !bar.beatsPerBar || beats < 1) return edits
  const pulsesPerBeat = bar.meter.numerator / bar.beatsPerBar
  const meter: TimeSignature = { numerator: Math.max(1, Math.round(beats * pulsesPerBeat)), denominator: bar.meter.denominator }
  const restoreAt = beatsFrom(grid, index)[beats]
  const add: MeterChange[] = [{ at_ms: bar.startMs, time_signature: meter, beats_per_bar: beats }]
  if (restoreAt !== undefined) add.push({ at_ms: restoreAt, time_signature: bar.meter, beats_per_bar: bar.beatsPerBar })
  const end = restoreAt ?? Number.POSITIVE_INFINITY
  return withChanges(edits, (c) => c.at_ms >= bar.startMs && c.at_ms <= end, add)
}

/** "Change the meter from this bar on": one meter change, in the beat unit of this bar. */
export function meterFrom(edits: RhythmEdits, grid: Grid, index: number, meter: TimeSignature): RhythmEdits {
  const bar = grid.bars[index]
  if (!bar?.meter || !bar.beatsPerBar) return edits
  const beatsPerBar = Math.max(1, Math.round((meter.numerator * bar.beatsPerBar) / bar.meter.numerator))
  return withChanges(edits, (c) => c.at_ms === bar.startMs, [{ at_ms: bar.startMs, time_signature: meter, beats_per_bar: beatsPerBar }])
}

const sorted = (sections: readonly SongSection[]) => [...sections].sort((a, b) => a.start_ms - b.start_ms)
const make = (start: number, end: number, label: SectionLabel, number: number | null): SongSection => ({
  start_ms: start,
  end_ms: end,
  label,
  number,
  confidence: null,
})

/** "Start a new section here": splits the section the bar is in (or fills the gap it is in). */
export function startSection(
  sections: readonly SongSection[],
  atMs: number,
  durationMs: number,
  label: SectionLabel,
  number: number | null,
): SongSection[] {
  const list = sorted(sections)
  const inside = list.find((s) => s.start_ms <= atMs && atMs < s.end_ms)
  if (inside?.start_ms === atMs) return editSection(list, atMs, label, number)
  if (inside) {
    return sorted([
      ...list.filter((s) => s !== inside),
      { ...inside, end_ms: atMs },
      make(atMs, inside.end_ms, label, number),
    ])
  }
  const next = list.find((s) => s.start_ms > atMs)
  return sorted([...list, make(atMs, next?.start_ms ?? durationMs, label, number)])
}

/** Rename the section that starts at `startMs`. */
export function editSection(sections: readonly SongSection[], startMs: number, label: SectionLabel, number: number | null): SongSection[] {
  return sorted(sections).map((s) => (s.start_ms === startMs ? { ...s, label, number, confidence: null } : s))
}

/** Remove the section that starts at `startMs`; the section right before it takes its time. */
export function removeSection(sections: readonly SongSection[], startMs: number): SongSection[] {
  const list = sorted(sections)
  const gone = list.find((s) => s.start_ms === startMs)
  if (!gone) return list
  return list
    .filter((s) => s !== gone)
    .map((s) => (s.end_ms === gone.start_ms ? { ...s, end_ms: gone.end_ms } : s))
}
