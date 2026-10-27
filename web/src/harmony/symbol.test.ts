import { describe, expect, it } from 'vitest'
import type { ChordLabel } from '../api/types'
import { chordSymbol, InvalidSymbol, parseSymbol } from './symbol'

interface Golden {
  valid: { text: string; chord: ChordLabel; symbol: string }[]
  invalid: string[]
}

const golden = Object.values(
  import.meta.glob<Golden>('../../../contracts/fixtures/harmony/symbols_golden.json', {
    eager: true,
    import: 'default',
  }),
)[0]

describe('parseSymbol', () => {
  it.each(golden.valid.map((c) => [c.text, c] as const))('%s parses to its chord and symbol', (_text, c) => {
    expect(parseSymbol(c.text)).toEqual(c.chord)
    expect(chordSymbol(parseSymbol(c.text))).toBe(c.symbol)
  })

  it.each(golden.invalid.map((text) => [JSON.stringify(text.slice(0, 20)), text] as const))(
    'rejects %s',
    (_label, text) => {
      expect(() => parseSymbol(text)).toThrow(InvalidSymbol)
    },
  )

  it('chordSymbol of a parsed label parses back to the same label', () => {
    for (const c of golden.valid) {
      expect(parseSymbol(chordSymbol(parseSymbol(c.text)))).toEqual(parseSymbol(c.text))
    }
  })
})
