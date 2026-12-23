import type { ChordLabel } from '../api/types'
import { semitone, type KeyRef, type RootNote } from './pitch'
import { chordSuffix } from './symbol'

// Degrees are always counted against the major scale of the tonic, in minor keys too (parallel
// major): `Cmaj7` in A minor is `♭IIImaj7` and `G7` is `♭VII7`. Index = semitones above the tonic.
const DEGREE = ['I', '♭II', 'II', '♭III', 'III', 'IV', '♯IV', 'V', '♭VI', 'VI', '♭VII', 'VII'] as const

const interval = (note: RootNote, key: KeyRef): number => (((semitone(note) - semitone(key.tonic)) % 12) + 12) % 12

/** Lower-case the numeral letters, keep the accidental: `♭VII` -> `♭vii`. */
const lower = (numeral: string): string => numeral.replace(/[IV]+/, (letters) => letters.toLowerCase())

/** What follows the numeral: the chord's own suffix minus what the case or `°`/`ø` already say. */
function suffixOf(chord: ChordLabel): { minor: boolean; text: string } {
  const suffix = chordSuffix(chord)
  switch (chord.quality) {
    case 'minor':
      return { minor: true, text: suffix.replace(/^m/, '') }
    case 'diminished':
      if (chord.extension === 'min7') return { minor: true, text: 'ø' }
      return { minor: true, text: `°${suffix.replace(/^dim/, '')}` }
    default:
      return { minor: false, text: suffix }
  }
}

/** `Imaj7`, `ii7`, `V7`, `viiø`, `♭VII7`, `♯iv°7`; a slash chord adds its bass as a numeral (`I/III`). */
export function romanNumeral(chord: ChordLabel, key: KeyRef): string {
  const degree = DEGREE[interval(chord.root, key)]
  const { minor, text } = suffixOf(chord)
  const base = `${minor ? lower(degree) : degree}${text}`
  return chord.bass ? `${base}/${DEGREE[interval(chord.bass, key)]}` : base
}
