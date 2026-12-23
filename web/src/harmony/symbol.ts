import type { ChordLabel } from '../api/types'
import { CHORD_SUFFIX, validCombos } from './vocabulary'

type Root = ChordLabel['root']
type Quality = ChordLabel['quality']
type Extension = ChordLabel['extension']

export class InvalidSymbol extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'InvalidSymbol'
  }
}

const MAX_LENGTH = 32

const ROOTS: readonly Root[] = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
const FLATS: Readonly<Record<string, Root>> = { Db: 'C#', Eb: 'D#', Gb: 'F#', Ab: 'G#', Bb: 'A#' }
const ROOT_BY_TEXT: ReadonlyMap<string, Root> = new Map<string, Root>([
  ...ROOTS.map((r): [string, Root] => [r, r]),
  ...Object.entries(FLATS),
])

/** What follows the root. Same text as `chord_symbol` in DE/src/analysis_contract/models.py. */
function suffixOf(quality: Quality, extension: Extension): string {
  return CHORD_SUFFIX.get(`${quality}|${extension}`) ?? `[${quality}+${extension}]`
}

export function chordSymbol(chord: Pick<ChordLabel, 'root' | 'quality' | 'extension' | 'bass'>): string {
  const base = `${chord.root}${suffixOf(chord.quality, chord.extension)}`
  return chord.bass ? `${base}/${chord.bass}` : base
}

/** The suffixes of the real chords plus the pre-1.2 spellings `sus` (sus4) and `sus7` (7sus4). Same as symbols.py. */
const SUFFIXES: ReadonlyMap<string, [Quality, Extension]> = new Map<string, [Quality, Extension]>([
  ...validCombos().map(([q, e]): [string, [Quality, Extension]] => [suffixOf(q, e), [q, e]]),
  ['sus', ['sus4', 'none']],
  ['sus7', ['sus4', 'dom7']],
])

export function parseSymbol(text: string): ChordLabel {
  const reject = (why: string): never => {
    throw new InvalidSymbol(`${why}: ${JSON.stringify(text.slice(0, MAX_LENGTH))}`)
  }
  if (!text || text.length > MAX_LENGTH || /\s/.test(text)) reject('not a chord symbol')
  for (const length of [2, 1]) { // "Bb" and "C#" before "B" and "C"
    const root = ROOT_BY_TEXT.get(text.slice(0, length))
    if (!root) continue
    const [body, ...slashed] = text.slice(length).split('/')
    const quality = SUFFIXES.get(body)
    if (!quality || slashed.length > 1) continue
    let bass: Root | null = null
    if (slashed.length === 1) {
      bass = ROOT_BY_TEXT.get(slashed[0]) ?? null
      if (!bass) reject('bad bass note')
      if (bass === root) reject('the bass must differ from the root')
    }
    return { root, quality: quality[0], extension: quality[1], bass }
  }
  return reject('not a chord symbol')
}

/** The text after the root: `m7b5`, `maj7`, `7`… (what `chordSymbol` appends to the root). */
export function chordSuffix(chord: Pick<ChordLabel, 'quality' | 'extension'>): string {
  return suffixOf(chord.quality, chord.extension)
}
