import type { MeterSegment, TimeSignature } from '../api/types'

/** Mean of `values[phase::step]`; an empty phase scores -1 so it never wins. */
function phaseMean(values: readonly number[], phase: number, step: number): number {
  let sum = 0
  let count = 0
  for (let i = phase; i < values.length; i += step) {
    sum += values[i]
    count++
  }
  return count === 0 ? -1 : sum / count
}

/** The phase in [0, step) whose beats carry the highest mean activation; ties → the smaller. */
function bestPhase(activation: readonly number[], step: number): number {
  let best = 0
  let bestScore = -Infinity
  for (let p = 0; p < step; p++) {
    const score = phaseMean(activation, p, step)
    if (score > bestScore) {
      best = p
      bestScore = score
    }
  }
  return best
}

/**
 * Bar lines for a chosen number of beats per bar (the "Chord ai way"): every `beatsPerBar`-th
 * beat, starting at the phase whose beats carry the strongest downbeat activation.
 */
export function refitDownbeats(
  beatsMs: readonly number[],
  activation: readonly number[],
  beatsPerBar: number,
): number[] {
  if (beatsMs.length === 0) return []
  const step = Math.max(1, Math.round(beatsPerBar))
  const out: number[] = []
  for (let i = bestPhase(activation, step); i < beatsMs.length; i += step) out.push(beatsMs[i])
  return out
}

/**
 * Double or halve the tracked beats. ×2 inserts a midpoint (activation 0) between beats;
 * ×0.5 keeps every other beat, on the side that carries the downbeats.
 */
export function scaleBeats(
  beatsMs: readonly number[],
  activation: readonly number[],
  scale: 0.5 | 1 | 2,
): { beatsMs: number[]; activation: number[] } {
  if (scale === 1) return { beatsMs: [...beatsMs], activation: [...activation] }
  if (scale === 2) {
    const beats: number[] = []
    const act: number[] = []
    beatsMs.forEach((ms, i) => {
      if (i > 0) {
        beats.push(Math.round((beatsMs[i - 1] + ms) / 2))
        act.push(0)
      }
      beats.push(ms)
      act.push(activation[i] ?? 0)
    })
    return { beatsMs: beats, activation: act }
  }
  const keep = bestPhase(activation, 2)
  const beats: number[] = []
  const act: number[] = []
  for (let i = keep; i < beatsMs.length; i += 2) {
    beats.push(beatsMs[i])
    act.push(activation[i] ?? 0)
  }
  return { beatsMs: beats, activation: act }
}

/** Tracked beats per bar for `meter`, in the beat unit of the reference segment. */
export function beatsPerBarFor(meter: TimeSignature, reference: MeterSegment): number {
  const perPulse = reference.beats_per_bar / reference.time_signature.numerator
  return Math.max(1, Math.round(meter.numerator * perPulse))
}
