import type { ChordLabel } from '../api/types'

export type RootNote = ChordLabel['root']

export interface KeyRef {
  tonic: RootNote
  mode: 'major' | 'minor'
}

/** The twelve pitch classes as DE stores them: sharp-canonical, C first. */
export const SHARP_ROOTS: readonly RootNote[] = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

/** C = 0 … B = 11. */
export function semitone(root: RootNote): number {
  return SHARP_ROOTS.indexOf(root)
}
