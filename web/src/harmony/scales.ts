import type { ChordLabel } from '../api/types'
import { semitone, SHARP_ROOTS, type KeyRef } from './pitch'
import { spellRoot } from './spell'

export type ScaleName =
  | 'Ionian'
  | 'Dorian'
  | 'Phrygian'
  | 'Lydian'
  | 'Mixolydian'
  | 'Aeolian'
  | 'Locrian'
  | 'Altered'
  | 'Lydian ♭7'
  | 'Mixolydian ♭9 ♭13'
  | 'Locrian ♮2'
  | 'Diminished (W-H)'

export interface ScaleChoice {
  name: ScaleName
  root: string
}

export interface ScaleSuggestion {
  primary: ScaleChoice
  alt: ScaleChoice[]
  /** The chord's tones, spelled letter by letter from the root (`Bb D F Ab`). */
  notes: string[]
}

const LETTERS = ['C', 'D', 'E', 'F', 'G', 'A', 'B'] as const
const LETTER_PITCH = [0, 2, 4, 5, 7, 9, 11] as const

/** [semitones above the root, scale degree 1–7 the tone is written on]. */
type Tone = readonly [number, number]

const TRIAD: Record<ChordLabel['quality'], Tone[]> = {
  major: [[0, 1], [4, 3], [7, 5]],
  dominant: [[0, 1], [4, 3], [7, 5]],
  minor: [[0, 1], [3, 3], [7, 5]],
  diminished: [[0, 1], [3, 3], [6, 5]],
  sus2: [[0, 1], [2, 2], [7, 5]],
  sus4: [[0, 1], [5, 4], [7, 5]],
}

export function chordTones(chord: ChordLabel): Tone[] {
  const { quality, extension } = chord
  const tones: Tone[] = TRIAD[quality].map(([semitones, degree]): Tone => [semitones, degree])
  const setFifth = (semitones: number) => {
    tones[tones.findIndex(([, degree]) => degree === 5)] = [semitones, 5]
  }
  // The seventh a "9/11/13" chord carries: major 7th over a major chord, otherwise the flat one.
  const seventh: Tone = quality === 'major' ? [11, 7] : [10, 7]

  switch (extension) {
    case 'none':
      break
    case 'b5':
      setFifth(6)
      break
    case '#5':
      setFifth(8)
      break
    case 'maj7':
      tones.push([11, 7])
      break
    case 'min7':
      tones.push([10, 7])
      break
    case 'dom7':
      tones.push(quality === 'diminished' ? [9, 7] : [10, 7])
      break
    case 'add9':
      tones.push([2, 2])
      break
    case 'b9':
      tones.push([10, 7], [1, 2])
      break
    case 'nat9':
      tones.push(seventh, [2, 2])
      break
    case '#9':
      tones.push([10, 7], [3, 2])
      break
    case 'nat11':
      tones.push(seventh, [2, 2], [5, 4])
      break
    case '#11':
      tones.push(seventh, [6, 4])
      break
    case 'nat13':
      tones.push(seventh, [2, 2], [9, 6])
      break
    case 'b13':
      tones.push([10, 7], [8, 6])
      break
    case 'alt':
      tones.push([10, 7], [1, 2], [3, 2], [8, 6])
      break
  }
  const seen = new Set<number>()
  return tones.filter(([semitones]) => !seen.has(semitones) && seen.add(semitones))
}

/** `D` for the second degree above C, with the accidental that makes the pitch right. */
function spellTone(rootName: string, rootPitch: number, [semitones, degree]: Tone): string {
  const letterIndex = (LETTERS.indexOf(rootName[0] as (typeof LETTERS)[number]) + degree - 1) % 7
  const drift = (((rootPitch + semitones - LETTER_PITCH[letterIndex] + 6) % 12) + 12) % 12 - 6
  const accidental = drift === 0 ? '' : drift > 0 ? '#'.repeat(drift) : 'b'.repeat(-drift)
  return `${LETTERS[letterIndex]}${accidental}`
}

/** Pitch-class distance of the chord root above the key's tonic. */
const degreeOf = (root: ChordLabel['root'], key: KeyRef): number =>
  (((semitone(root) - semitone(key.tonic)) % 12) + 12) % 12

function chooseScales(chord: ChordLabel, key: KeyRef): [ScaleName, ScaleName[]] {
  const { quality, extension } = chord
  const degree = degreeOf(chord.root, key)
  switch (quality) {
    case 'dominant':
      if (['b9', '#9', 'b13', 'alt', 'b5', '#5'].includes(extension)) return ['Altered', ['Mixolydian ♭9 ♭13']]
      if (extension === '#11') return ['Lydian ♭7', ['Mixolydian']]
      return ['Mixolydian', ['Lydian ♭7']]
    case 'diminished':
      if (extension === 'min7') return ['Locrian', ['Locrian ♮2']]
      if (extension === 'none' && degree === 11) return ['Locrian', ['Diminished (W-H)']]
      return ['Diminished (W-H)', []]
    case 'sus2':
    case 'sus4':
      return ['Mixolydian', ['Dorian']]
    case 'minor':
      if (degree === 4) return ['Phrygian', ['Aeolian']] // iii
      if (degree === 9) return ['Aeolian', ['Dorian']] // vi
      if (degree === 0 && key.mode === 'minor') return ['Aeolian', ['Dorian']] // i of a minor key
      if (degree === 7 && key.mode === 'minor') return ['Aeolian', ['Dorian']] // v of a minor key
      return ['Dorian', ['Aeolian']]
    default:
      if (extension === '#11' || degree === 5 || degree === 8) return ['Lydian', ['Ionian']] // IV, ♭VI
      return ['Ionian', ['Lydian']]
  }
}

/** A scale to improvise over the chord in this key (primary first), and the chord's own tones. */
export function scaleFor(chord: ChordLabel, key: KeyRef): ScaleSuggestion {
  const rootName = spellRoot(chord.root, key)
  const rootPitch = SHARP_ROOTS.indexOf(chord.root)
  const [primary, alt] = chooseScales(chord, key)
  return {
    primary: { name: primary, root: rootName },
    alt: alt.map((name) => ({ name, root: rootName })),
    notes: chordTones(chord).map((tone) => spellTone(rootName, rootPitch, tone)),
  }
}
