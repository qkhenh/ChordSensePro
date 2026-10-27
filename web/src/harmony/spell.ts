import type { ChordLabel } from '../api/types'
import { SHARP_ROOTS, type KeyRef, type RootNote } from './pitch'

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

/** The name a note has in the key's own family of accidentals: `Bb` in F, `A#` in B. */
function familyName(root: RootNote, key: KeyRef): string {
  return usesFlats(key) ? (FLAT_NAME[root] ?? root) : root
}

const LETTERS = ['C', 'D', 'E', 'F', 'G', 'A', 'B'] as const
const LETTER_PITCH = [0, 2, 4, 5, 7, 9, 11] as const
// Which scale degree (1-7) a pitch sits on, counted on the parallel major: ♭VII is the seventh.
const DEGREE_OF = [1, 2, 2, 3, 3, 4, 4, 5, 6, 6, 7, 7] as const

/**
 * `Bb`, not `A#`, for the ♭VII of C and for the V of Eb; `F#` for the ♯IV of C. Each note is
 * written on the letter of its scale degree, so a chromatic chord is spelled the way its Roman
 * numeral reads. Where that would need a double accidental or `B#`/`E#`/`Cb`/`Fb`, the key's
 * own family of accidentals is used instead.
 */
export function spellRoot(root: RootNote, key: KeyRef): string {
  const tonic = familyName(key.tonic, key)
  const above = (((SHARP_ROOTS.indexOf(root) - SHARP_ROOTS.indexOf(key.tonic)) % 12) + 12) % 12
  const letter = (LETTERS.indexOf(tonic[0] as (typeof LETTERS)[number]) + DEGREE_OF[above] - 1) % 7
  const drift = ((((SHARP_ROOTS.indexOf(root) - LETTER_PITCH[letter] + 6) % 12) + 12) % 12) - 6
  const name = `${LETTERS[letter]}${drift === 0 ? '' : drift === 1 ? '#' : drift === -1 ? 'b' : '??'}`
  return name.includes('?') || ['B#', 'E#', 'Cb', 'Fb'].includes(name) ? familyName(root, key) : name
}

export function spellChord(chord: ChordLabel, key: KeyRef): { root: string; bass: string | null } {
  return { root: spellRoot(chord.root, key), bass: chord.bass ? spellRoot(chord.bass, key) : null }
}
