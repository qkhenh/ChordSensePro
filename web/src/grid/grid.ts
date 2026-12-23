import type { AnalysisMetadata, ChordEvent, RhythmEdits, TimeSignature } from '../api/types'
import { rhythmMap, type RhythmBar, type RhythmMap } from '../rhythm/map'

/** A chord, or the part of a chord, that falls inside one bar. */
export interface BarChord {
  event: ChordEvent
  fromMs: number
  toMs: number
  /** The chord begins in this bar (not carried over from the previous one). */
  startsHere: boolean
}

export interface Bar {
  index: number
  startMs: number
  endMs: number
  /** Click/beat-line positions; the first is the downbeat. Empty for a free cell. */
  pulsesMs: number[]
  /** Indexes into pulsesMs that are accented. */
  accents: number[]
  /** null for a free cell (rhythm unknown). */
  meter: TimeSignature | null
  tempoBpm: number | null
  /** Tracked (felt) beats in the bar; null for a free cell. */
  beatsPerBar: number | null
  /** The meter differs from the previous bar's: print it on the bar. */
  meterChange: boolean
  /** Set on the first bar of a section. */
  section?: RhythmBar['section']
  /** Rhythm unknown: a cell that holds one chord, with no bar line, number or pulses. */
  free: boolean
  chords: BarChord[]
}

export interface Grid {
  bars: readonly Bar[]
  durationMs: number
  /** Whether the cells are bars of a known rhythm or free cells, one per chord. */
  rhythm: RhythmMap['status']
  /** Start of the first bar; anything earlier is pre-roll and belongs to no bar. */
  firstBarMs: number
  /** Confident pickup beats (anacrusis) before `firstBarMs`. */
  pickupPulsesMs: readonly number[]
  /** Index of the bar containing `ms`; -1 before the first bar, the last bar from the end on. */
  barAtMs(ms: number): number
  barStartMs(index: number): number
  barEndMs(index: number): number
}

function freeCells(events: readonly ChordEvent[], durationMs: number): Bar[] {
  return [...events]
    .filter((e) => e.start_ms < durationMs && e.end_ms > e.start_ms)
    .sort((a, b) => a.start_ms - b.start_ms)
    .map((e, index) => ({
      index,
      startMs: e.start_ms,
      endMs: Math.min(e.end_ms, durationMs),
      pulsesMs: [],
      accents: [],
      meter: null,
      tempoBpm: null,
      beatsPerBar: null,
      meterChange: false,
      free: true,
      chords: [],
    }))
}

/** The grid the page draws, plays and loops on: the rhythm map's bars with the chords in them. */
export function buildGrid(map: RhythmMap, durationMs: number, events: readonly ChordEvent[]): Grid {
  const bars: Bar[] =
    map.status === 'unknown'
      ? freeCells(events, durationMs)
      : map.bars.map((b) => ({
          index: b.index,
          startMs: b.startMs,
          endMs: b.endMs,
          pulsesMs: b.pulsesMs,
          accents: b.accents,
          meter: b.meter,
          tempoBpm: b.tempoBpm,
          beatsPerBar: b.beatsPerBar,
          meterChange: b.meterChange,
          ...(b.section ? { section: b.section } : {}),
          free: false,
          chords: [],
        }))

  const firstBarMs = bars[0]?.startMs ?? 0

  /** First bar that ends after `ms` (the bar holding `ms`, or the next one when `ms` is in a gap). */
  const firstBarEndingAfter = (ms: number): number => {
    let lo = 0
    let hi = bars.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (bars[mid].endMs > ms) hi = mid
      else lo = mid + 1
    }
    return lo
  }

  for (const event of events) {
    for (let i = firstBarEndingAfter(event.start_ms); i < bars.length; i++) {
      const bar = bars[i]
      if (bar.startMs >= event.end_ms) break
      const fromMs = Math.max(event.start_ms, bar.startMs)
      const toMs = Math.min(event.end_ms, bar.endMs)
      if (toMs > fromMs) {
        bar.chords.push({ event, fromMs, toMs, startsHere: event.start_ms >= bar.startMs })
      }
    }
  }

  return {
    bars,
    durationMs,
    rhythm: map.status,
    firstBarMs,
    pickupPulsesMs: map.status === 'bars' ? (map.pickupPulsesMs ?? []) : [],
    barAtMs(ms) {
      if (bars.length === 0 || ms < firstBarMs) return -1
      const last = bars.length - 1
      return Math.min(firstBarEndingAfter(ms), last)
    },
    barStartMs: (index) => bars[index].startMs,
    barEndMs: (index) => bars[index].endMs,
  }
}

/** The grid of a chart: its rhythm (with the person's rhythm edits, if any) and its chords. */
export function gridFor(meta: AnalysisMetadata, events: readonly ChordEvent[], edits: RhythmEdits | null = null): Grid {
  return buildGrid(rhythmMap(meta, edits), meta.duration_ms, events)
}
