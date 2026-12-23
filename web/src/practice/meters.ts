import type { TimeSignature } from '../api/types'

/** The meters a person can pick from (the control bar, the bar menu, the meter chip). */
export const METERS: readonly TimeSignature[] = [
  { numerator: 2, denominator: 4 },
  { numerator: 3, denominator: 4 },
  { numerator: 4, denominator: 4 },
  { numerator: 5, denominator: 4 },
  { numerator: 6, denominator: 8 },
  { numerator: 7, denominator: 8 },
  { numerator: 12, denominator: 8 },
]

export const meterName = (m: TimeSignature) => `${m.numerator}/${m.denominator}`
