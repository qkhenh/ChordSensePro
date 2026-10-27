import type { ChordLabel } from '../api/types'
import type { KeyRef } from './pitch'
import { romanNumeral } from './roman'
import { scaleFor } from './scales'

export interface HarmonyInfo {
  roman: string
  /** `D Dorian`: the primary scale suggestion. */
  scale: string
  /** The chord's tones, for a tooltip: `D F A C`. */
  notes: string
}

const cache = new Map<string, HarmonyInfo>()

/** Roman numeral, scale and tones of a chord in a key; remembered, so a grid redraw costs a lookup. */
export function describeHarmony(chord: ChordLabel, key: KeyRef): HarmonyInfo {
  const id = `${key.tonic}${key.mode}|${chord.root}|${chord.quality}|${chord.extension}|${chord.bass ?? ''}`
  let info = cache.get(id)
  if (!info) {
    const scale = scaleFor(chord, key)
    info = {
      roman: romanNumeral(chord, key),
      scale: `${scale.primary.root} ${scale.primary.name}`,
      notes: scale.notes.join(' '),
    }
    cache.set(id, info)
  }
  return info
}
