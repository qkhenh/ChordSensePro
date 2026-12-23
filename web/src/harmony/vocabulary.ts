import type { ChordEvent, ChordLabel } from '../api/types'

export type Quality = ChordLabel['quality']
export type Extension = ChordLabel['extension']

export const QUALITIES: readonly Quality[] = ['major', 'minor', 'dominant', 'diminished', 'sus2', 'sus4']
export const EXTENSIONS: readonly Extension[] = [
  'none', 'b5', '#5', 'maj7', 'min7', 'dom7', 'add9', 'b9', 'nat9', '#9', 'nat11', '#11', 'nat13', 'b13', 'alt',
]

const SUFFIX_ROWS: readonly [Quality, Extension, string][] = [
  ['major', 'none', ''], ['major', 'b5', 'b5'], ['major', '#5', 'aug'], ['major', 'maj7', 'maj7'],
  ['major', 'add9', 'add9'], ['major', 'nat9', 'maj9'], ['major', 'nat11', 'maj11'],
  ['major', '#11', 'maj7#11'], ['major', 'nat13', 'maj13'],
  ['minor', 'none', 'm'], ['minor', 'maj7', 'm(maj7)'], ['minor', 'min7', 'm7'], ['minor', 'add9', 'madd9'],
  ['minor', 'b9', 'm7b9'], ['minor', 'nat9', 'm9'], ['minor', 'nat11', 'm11'], ['minor', '#11', 'm7#11'],
  ['minor', 'nat13', 'm13'], ['minor', 'b13', 'm7b13'],
  ['dominant', 'b5', '7b5'], ['dominant', '#5', '7#5'], ['dominant', 'dom7', '7'], ['dominant', 'b9', '7b9'],
  ['dominant', 'nat9', '9'], ['dominant', '#9', '7#9'], ['dominant', 'nat11', '11'], ['dominant', '#11', '7#11'],
  ['dominant', 'nat13', '13'], ['dominant', 'b13', '7b13'], ['dominant', 'alt', '7alt'],
  ['diminished', 'none', 'dim'], ['diminished', 'min7', 'm7b5'], ['diminished', 'dom7', 'dim7'],
  ['sus2', 'none', 'sus2'], ['sus2', 'maj7', 'maj7sus2'], ['sus2', 'dom7', '7sus2'],
  ['sus4', 'none', 'sus4'], ['sus4', 'maj7', 'maj7sus4'], ['sus4', 'dom7', '7sus4'],
  ['sus4', 'nat9', '9sus4'], ['sus4', 'nat13', '13sus4'],
]

const key = (quality: string, extension: string) => `${quality}|${extension}`

/** What follows the root, per real chord. Twin of `CHORD_SUFFIX` in DE/src/shared/domain/value_objects.py. */
export const CHORD_SUFFIX: ReadonlyMap<string, string> = new Map(SUFFIX_ROWS.map(([q, e, s]) => [key(q, e), s]))

export const isValidCombo = (quality: string, extension: string): boolean => CHORD_SUFFIX.has(key(quality, extension))

export const validCombos = (): [Quality, Extension][] => SUFFIX_ROWS.map(([q, e]): [Quality, Extension] => [q, e])

/**
 * The real chord closest to (quality, extension), reading the retired `suspended` as `sus4`.
 * Same rule as `nearest_valid` in DE/src/analysis_contract/legacy.py.
 */
export function nearestValid(quality: string, extension: Extension): [Quality, Extension] {
  const q = (quality === 'suspended' ? 'sus4' : quality) as Quality
  if (isValidCombo(q, extension)) return [q, extension]
  if (q === 'dominant') return [q, 'dom7']
  if (q === 'major' && extension === 'min7') return ['dominant', 'dom7']
  if (q === 'minor' && extension === 'dom7') return [q, 'min7']
  return [q, 'none']
}

/** A stored chord event in 1.2 form (legacy quality, invalid pair, old symbol). Unreadable input comes back as is. */
export function upgradeStoredEvent(raw: unknown): ChordEvent {
  const event = raw as ChordEvent
  const chord = event?.chord as Partial<ChordLabel> | undefined
  if (!chord || typeof chord !== 'object' || typeof chord.quality !== 'string') return event
  const [quality, extension] = nearestValid(chord.quality, chord.extension ?? 'none')
  if (!isValidCombo(quality, extension)) return event
  const symbol = `${chord.root}${CHORD_SUFFIX.get(key(quality, extension))}${chord.bass ? `/${chord.bass}` : ''}`
  if (chord.quality === quality && chord.extension === extension && event.symbol === symbol) return event
  return { ...event, chord: { ...chord, quality, extension } as ChordLabel, symbol }
}
