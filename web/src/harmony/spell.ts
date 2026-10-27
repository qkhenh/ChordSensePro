import type { ChordLabel } from '../api/types'
import type { KeyRef, RootNote } from './pitch'

export { semitone, SHARP_ROOTS, type KeyRef, type RootNote } from './pitch'

const FLAT_NAME: Readonly<Partial<Record<RootNote, string>>> = {
  'C#': 'Db',
  'D#': 'Eb',
  'F#': 'Gb',
  'G#': 'Ab',
  'A#': 'Bb',
}

// Keys written with flats, named by their sharp-canonical tonic. The key of F#/Gb (six accidentals
// either way) and D# minor / Eb minor are spelled with sharps: a ruling, DE only stores sharps.
const FLAT_MAJOR: ReadonlySet<RootNote> = new Set<RootNote>(['F', 'A#', 'D#', 'G#', 'C#'])
const FLAT_MINOR: ReadonlySet<RootNote> = new Set<RootNote>(['D', 'G', 'C', 'F', 'A#'])

function usesFlats(key: KeyRef): boolean {
  return (key.mode === 'major' ? FLAT_MAJOR : FLAT_MINOR).has(key.tonic)
}

/** `Bb`, not `A#`, in a key that is written with flats. */
export function spellRoot(root: RootNote, key: KeyRef): string {
  return usesFlats(key) ? (FLAT_NAME[root] ?? root) : root
}

export function spellChord(chord: ChordLabel, key: KeyRef): { root: string; bass: string | null } {
  return { root: spellRoot(chord.root, key), bass: chord.bass ? spellRoot(chord.bass, key) : null }
}
