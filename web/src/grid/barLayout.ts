import type { Bar, BarChord } from './grid'

/** A stretch of a bar: empty time, or a chord (or the part of one) that is named there. */
export type Slot = { kind: 'gap'; grow: number } | { kind: 'chord'; grow: number; chord: BarChord }

const share = (ms: number, span: number) => Math.round((Math.max(0, ms) / span) * 10_000) / 10_000

/**
 * How a bar's width is shared out: every stretch gets a share as long as it lasts (its flex-grow),
 * so a chord's name starts where the chord starts while there is room. A chord carried over from
 * the previous bar for less than a beat is not named again: its name would sit on top of the
 * chord that follows it. Empty for a bar without chords.
 */
export function barSlots(bar: Bar): Slot[] {
  const span = bar.endMs - bar.startMs
  if (span <= 0 || bar.chords.length === 0) return []
  const beatMs =
    bar.pulsesMs.length > 1 ? bar.pulsesMs[1] - bar.pulsesMs[0] : span / Math.max(1, bar.beatsPerBar ?? 4)

  const slots: Slot[] = []
  let cursor = bar.startMs
  const chords = [...bar.chords].sort((a, b) => a.fromMs - b.fromMs)
  for (const chord of chords) {
    if (!chord.startsHere && chord.toMs - chord.fromMs < beatMs) continue // left as empty time
    const from = Math.max(chord.fromMs, cursor)
    if (from - cursor >= 1) slots.push({ kind: 'gap', grow: share(from - cursor, span) })
    slots.push({ kind: 'chord', grow: share(chord.toMs - from, span), chord })
    cursor = Math.max(cursor, chord.toMs)
  }
  if (slots.length > 0 && bar.endMs - cursor >= 1) slots.push({ kind: 'gap', grow: share(bar.endMs - cursor, span) })
  return slots
}
