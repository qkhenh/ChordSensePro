import { describe, expect, it } from 'vitest'
import type { ChordLabel } from '../api/types'
import { semitone, SHARP_ROOTS, spellChord, spellRoot, type KeyRef } from './spell'

interface Golden {
  spelling: { key: string; root: ChordLabel['root']; spelled: string }[]
}

const golden = Object.values(
  import.meta.glob<Golden>('../../../contracts/fixtures/harmony/harmony_golden.json', {
    eager: true,
    import: 'default',
  }),
)[0]

const keyOf = (text: string): KeyRef => {
  const [tonic, mode] = text.split(' ')
  return { tonic: tonic as KeyRef['tonic'], mode: mode as KeyRef['mode'] }
}

describe('spellRoot', () => {
  it.each(golden.spelling.map((c) => [`${c.root} in ${c.key}`, c] as const))('%s', (_label, c) => {
    expect(spellRoot(c.root, keyOf(c.key))).toBe(c.spelled)
  })

  it('names every root in all 24 keys with one accidental at most, and the right pitch', () => {
    const pitch = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 } as const
    for (const tonic of SHARP_ROOTS) {
      for (const mode of ['major', 'minor'] as const) {
        for (const root of SHARP_ROOTS) {
          const name = spellRoot(root, { tonic, mode })
          expect(name).toMatch(/^[A-G][#b]?$/)
          const drift = name[1] === '#' ? 1 : name[1] === 'b' ? -1 : 0
          expect((((pitch[name[0] as keyof typeof pitch] + drift) % 12) + 12) % 12).toBe(semitone(root))
        }
      }
    }
  })

  it('uses flats throughout the scale of a flat key', () => {
    const flat = ['F', 'A#', 'D#', 'G#', 'C#'] as const
    for (const tonic of flat) {
      for (const step of [0, 2, 4, 5, 7, 9, 11]) {
        const root = SHARP_ROOTS[(semitone(tonic) + step) % 12]
        expect(spellRoot(root, { tonic, mode: 'major' })).not.toContain('#')
      }
    }
  })
})

describe('spellChord', () => {
  it('spells the root and the bass for the key', () => {
    const chord: ChordLabel = { root: 'A#', quality: 'major', extension: 'none', bass: 'D' }
    expect(spellChord(chord, keyOf('F major'))).toEqual({ root: 'Bb', bass: 'D' })
    expect(spellChord({ ...chord, bass: null }, keyOf('B major'))).toEqual({ root: 'A#', bass: null })
  })
})

describe('semitone', () => {
  it('numbers the sharp-canonical roots from C = 0 and back', () => {
    expect(SHARP_ROOTS.map(semitone)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
  })
})
