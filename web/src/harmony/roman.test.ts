import { describe, expect, it } from 'vitest'
import type { ChordLabel } from '../api/types'
import { semitone, SHARP_ROOTS, type KeyRef } from './pitch'
import { romanNumeral } from './roman'
import { parseSymbol } from './symbol'

interface Golden {
  roman: { key: string; symbol: string; roman: string }[]
}

const golden = Object.values(
  import.meta.glob<Golden>('../../../contracts/fixtures/harmony/harmony_golden.json', {
    eager: true,
    import: 'default',
  }),
)[0]

// harmony_golden.json predates schema 1.2 and still spells these chords the old way; they read as
// the 1.2 chord (`sus` is sus4, `sus7` is 7sus4, `mmaj7` is m(maj7)) and number the same way.
const OLD_SPELLING: Record<string, [string, string]> = {
  Gsus: ['Gsus4', 'Vsus4'],
  Gsus7: ['G7sus4', 'V7sus4'],
  Cmmaj7: ['Cm(maj7)', 'i(maj7)'],
}

const keyOf = (text: string): KeyRef => {
  const [tonic, mode] = text.split(' ')
  return { tonic: parseSymbol(tonic).root, mode: mode as KeyRef['mode'] }
}

const QUALITIES: ChordLabel['quality'][] = ['major', 'minor', 'dominant', 'diminished', 'sus2', 'sus4']
const EXTENSIONS: ChordLabel['extension'][] = [
  'none', 'b5', '#5', 'maj7', 'min7', 'dom7', 'add9', 'b9', 'nat9', '#9', 'nat11', '#11', 'nat13', 'b13', 'alt',
]

describe('romanNumeral', () => {
  it.each(golden.roman.map((c) => [`${c.symbol} in ${c.key}`, c] as const))('%s', (_label, c) => {
    const [symbol, roman] = OLD_SPELLING[c.symbol] ?? [c.symbol, c.roman]
    expect(romanNumeral(parseSymbol(symbol), keyOf(c.key))).toBe(roman)
  })

  it('names every root x quality x extension in all 24 keys without throwing', () => {
    for (const tonic of SHARP_ROOTS) {
      for (const mode of ['major', 'minor'] as const) {
        for (const root of SHARP_ROOTS) {
          for (const quality of QUALITIES) {
            for (const extension of EXTENSIONS) {
              expect(romanNumeral({ root, quality, extension, bass: null }, { tonic, mode })).not.toBe('')
            }
          }
        }
      }
    }
  })

  it('keeps the numeral when the key and the chord move by the same interval', () => {
    const chord: ChordLabel = { root: 'D', quality: 'minor', extension: 'min7', bass: 'F' }
    for (const mode of ['major', 'minor'] as const) {
      const base = romanNumeral(chord, { tonic: 'C', mode })
      for (let shift = 0; shift < 12; shift++) {
        const moved = (note: ChordLabel['root']) => SHARP_ROOTS[(semitone(note) + shift) % 12]
        const shifted = { ...chord, root: moved(chord.root), bass: moved('F') }
        expect(romanNumeral(shifted, { tonic: moved('C'), mode })).toBe(base)
      }
    }
  })
})
