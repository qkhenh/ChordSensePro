import { describe, expect, it } from 'vitest'
import type { ChordLabel } from '../api/types'
import { SHARP_ROOTS, type KeyRef } from './pitch'
import { scaleFor } from './scales'
import { parseSymbol } from './symbol'

interface Case {
  key: string
  symbol: string
  primary: string
  alt?: string[]
  notes?: string[]
}

const golden = Object.values(
  import.meta.glob<{ scales: Case[] }>('../../../contracts/fixtures/harmony/harmony_golden.json', {
    eager: true,
    import: 'default',
  }),
)[0]

const keyOf = (text: string): KeyRef => {
  const [tonic, mode] = text.split(' ')
  return { tonic: parseSymbol(tonic).root, mode: mode as KeyRef['mode'] }
}

const QUALITIES: ChordLabel['quality'][] = ['major', 'minor', 'dominant', 'diminished', 'sus2', 'sus4']
const EXTENSIONS: ChordLabel['extension'][] = [
  'none', 'b5', '#5', 'maj7', 'min7', 'dom7', 'add9', 'b9', 'nat9', '#9', 'nat11', '#11', 'nat13', 'b13', 'alt',
]

describe('scaleFor', () => {
  it.each(golden.scales.map((c) => [`${c.symbol} in ${c.key}`, c] as const))('%s', (_label, c) => {
    const suggestion = scaleFor(parseSymbol(c.symbol), keyOf(c.key))
    expect(`${suggestion.primary.root} ${suggestion.primary.name}`).toBe(c.primary)
    if (c.alt) {
      const alts = suggestion.alt.map((a) => `${a.root} ${a.name}`)
      for (const wanted of c.alt) expect(alts).toContain(wanted)
    }
    if (c.notes) expect(suggestion.notes).toEqual(c.notes)
  })

  it('gives every chord a primary scale and chord tones, in every key', () => {
    for (const tonic of SHARP_ROOTS) {
      for (const mode of ['major', 'minor'] as const) {
        for (const root of SHARP_ROOTS) {
          for (const quality of QUALITIES) {
            for (const extension of EXTENSIONS) {
              const s = scaleFor({ root, quality, extension, bass: null }, { tonic, mode })
              expect(s.primary.name).toBeTruthy()
              expect(s.primary.root).toMatch(/^[A-G][#b]?$/)
              expect(s.notes.length).toBeGreaterThanOrEqual(3)
            }
          }
        }
      }
    }
  })
})
