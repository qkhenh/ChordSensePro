import type { TimeSignature } from '../api/types'
import type { Grid } from '../grid/grid'
import { defaultAccents, feltBeatsPerBar } from '../rhythm/map'

export const MIN_BPM = 30
export const MAX_BPM = 280

export interface Beat {
  /** Position in the song, in milliseconds. */
  ms: number
  /** Sounded as an accent (the downbeat, and e.g. pulse 4 of a 6/8 bar). */
  accent: boolean
  /** Which pulse of its bar this is (0 = the downbeat) and how many the bar has. */
  pulse: number
  pulses: number
  /** The accented pulses of its bar (shared by every beat of the bar). */
  accents: readonly number[]
  /** A click between two beats (an eighth, a triplet, a sixteenth): softer, lights nothing. */
  sub?: boolean
}

/** Clicks per beat: the beat alone, eighths, triplets or sixteenths. */
export type Subdivision = 1 | 2 | 3 | 4
export const SUBDIVISIONS: readonly Subdivision[] = [1, 2, 3, 4]

export interface BeatSource {
  /** The beats in the half-open window [fromMs, toMs). */
  beatsBetween(fromMs: number, toMs: number): Beat[]
}

export function clampBpm(bpm: number): number {
  return Math.min(Math.max(bpm, MIN_BPM), MAX_BPM)
}

/** Every pulse of the song's bars (plus any confident pickup anacrusis), accented as each bar's meter says (Song Sync mode). */
export function songBeats(grid: Grid): BeatSource {
  const firstBar = grid.bars[0]
  const pickupPulses = grid.pickupPulsesMs ?? []
  const pickupCount = pickupPulses.length
  const leadPulses = firstBar?.pulsesMs.length ?? Math.max(1, pickupCount)
  const leadAccents = firstBar?.accents ?? [0]
  const pickups: Beat[] = pickupPulses.map((ms, i) => ({
    ms,
    accent: false,
    pulse: Math.max(0, leadPulses - pickupCount + i),
    pulses: leadPulses,
    accents: leadAccents,
  }))
  const all: Beat[] = [
    ...pickups,
    ...grid.bars.flatMap((bar) =>
      bar.pulsesMs.map((ms, i) => ({
        ms,
        accent: bar.accents.includes(i),
        pulse: i,
        pulses: bar.pulsesMs.length,
        accents: bar.accents,
      })),
    ),
  ]
  return {
    beatsBetween(fromMs, toMs) {
      let lo = 0
      let hi = all.length
      while (lo < hi) {
        const mid = (lo + hi) >> 1
        if (all[mid].ms < fromMs) lo = mid + 1
        else hi = mid
      }
      const out: Beat[] = []
      for (let i = lo; i < all.length && all[i].ms < toMs; i++) out.push(all[i])
      return out
    },
  }
}

/**
 * A free-running metronome with no song behind it (Manual mode). `bpm` counts the felt beat of
 * the meter (the dotted quarter in 6/8, 9/8 and 12/8); a bare number is that many quarter notes.
 */
export function manualBeats(bpm: number, meter: TimeSignature | number, accentsOverride?: readonly number[]): BeatSource {
  const ts: TimeSignature = typeof meter === 'number' ? { numerator: meter, denominator: 4 } : meter
  const pulses = Math.max(1, ts.numerator)
  const interval = (60_000 / clampBpm(bpm)) * (feltBeatsPerBar(ts) / pulses)
  const accents = accentsOverride ? [...accentsOverride] : defaultAccents(ts)
  return {
    beatsBetween(fromMs, toMs) {
      const out: Beat[] = []
      // The tiny allowance keeps a beat that floating point puts a hair before `fromMs`.
      // Before 0 the grid simply continues backwards: the lead-in before bar 1 is counted in.
      for (let k = Math.ceil(fromMs / interval - 1e-9) + 0; k * interval < toMs; k++) { // + 0: never -0
        const pulse = ((k % pulses) + pulses) % pulses
        out.push({ ms: k * interval, accent: accents.includes(pulse), pulse, pulses, accents })
      }
      return out
    },
  }
}

// Two beats further apart than this are not neighbours (30 BPM is 2000 ms): nothing goes between.
const MAX_BEAT_GAP_MS = 2500

/** `source` with `parts - 1` soft clicks evenly between each beat and the next one. */
export function subdivided(source: BeatSource, parts: Subdivision): BeatSource {
  if (parts === 1) return source
  return {
    beatsBetween(fromMs, toMs) {
      const beats = source.beatsBetween(fromMs - MAX_BEAT_GAP_MS, toMs + MAX_BEAT_GAP_MS)
      const out: Beat[] = []
      beats.forEach((beat, i) => {
        if (beat.ms >= fromMs && beat.ms < toMs) out.push(beat)
        const next = beats[i + 1]
        if (!next || next.ms - beat.ms > MAX_BEAT_GAP_MS) return
        for (let j = 1; j < parts; j++) {
          const ms = beat.ms + ((next.ms - beat.ms) * j) / parts
          if (ms >= fromMs && ms < toMs) out.push({ ...beat, ms, accent: false, sub: true })
        }
      })
      return out
    },
  }
}
