import type { ChordLabel } from '../api/types'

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

const QUALITIES: readonly Quality[] = ['major', 'minor', 'dominant', 'diminished', 'suspended']
const EXTENSIONS: readonly Extension[] = [
  'none', 'b5', '#5', 'maj7', 'min7', 'dom7', 'add9', 'b9', 'nat9', '#9', 'nat11', '#11', 'nat13', 'b13', 'alt',
]

const QUALITY_TEXT: Record<Quality, string> = { major: '', minor: 'm', dominant: '', diminished: 'dim', suspended: 'sus' }
const EXTENSION_TEXT: Record<Extension, string> = {
  none: '', b5: 'b5', '#5': 'aug', maj7: 'maj7', min7: '7', dom7: '7', add9: 'add9', b9: '7b9',
  nat9: '9', '#9': '7#9', nat11: '11', '#11': '7#11', nat13: '13', b13: '7b13', alt: '7alt',
}

/** What follows the root. Same text as `chord_symbol` in DE/src/analysis_contract/models.py. */
function suffixOf(quality: Quality, extension: Extension): string {
  if (quality === 'diminished') {
    if (extension === 'min7') return 'm7b5' // half-diminished
    if (extension === 'dom7') return 'dim7'
  }
  if (quality === 'major') {
    if (extension === 'nat9') return 'maj9'
    if (extension === 'nat11') return 'maj11'
    if (extension === 'nat13') return 'maj13'
    if (extension === '#11') return 'maj7#11'
  }
  return QUALITY_TEXT[quality] + EXTENSION_TEXT[extension]
}

export function chordSymbol(chord: Pick<ChordLabel, 'root' | 'quality' | 'extension' | 'bass'>): string {
  const base = `${chord.root}${suffixOf(chord.quality, chord.extension)}`
  return chord.bass ? `${base}/${chord.bass}` : base
}

/**
 * Several labels can share a suffix (`G7` is dominant+dom7 and major+dom7): the canonical one is
 * dominant for any `7…` suffix, `m7` is minor+min7, `sus7` is suspended+dom7, otherwise the first
 * (major before minor…). Same choice as DE/src/analysis_contract/symbols.py.
 */
function suffixTable(): Map<string, [Quality, Extension]> {
  const found = new Map<string, [Quality, Extension][]>()
  for (const quality of QUALITIES) {
    for (const extension of EXTENSIONS) {
      const suffix = suffixOf(quality, extension)
      found.set(suffix, [...(found.get(suffix) ?? []), [quality, extension]])
    }
  }
  const table = new Map<string, [Quality, Extension]>()
  for (const [suffix, options] of found) {
    const dominant = options.find(([q]) => q === 'dominant')
    if (suffix === '7') table.set(suffix, ['dominant', 'dom7'])
    else if (suffix === 'm7') table.set(suffix, ['minor', 'min7'])
    else if (suffix === 'sus7') table.set(suffix, ['suspended', 'dom7'])
    else if (suffix.startsWith('7') && dominant) table.set(suffix, dominant)
    else table.set(suffix, options[0])
  }
  return table
}

const SUFFIXES = suffixTable()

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
