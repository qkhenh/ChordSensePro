import { describe, expect, it } from 'vitest'
import { equivalents } from './equivalents'
import { chordSymbol, parseSymbol } from './symbol'

const symbols = (text: string, match?: 'exact' | 'partial') =>
  equivalents(parseSymbol(text))
    .filter((e) => !match || e.match === match)
    .map((e) => chordSymbol(e.chord))

describe('equivalents', () => {
  it('finds Em7/C as an exact equivalent of Cmaj9', () => {
    expect(symbols('Cmaj9', 'exact')).toContain('Em7/C')
  })

  it('finds G/C as a partial of Cmaj9 that lacks the third', () => {
    const found = equivalents(parseSymbol('Cmaj9')).find((e) => chordSymbol(e.chord) === 'G/C')
    expect(found).toMatchObject({ match: 'partial', missing: ['3rd'] })
  })

  it('names the fifth when that is what is left out', () => {
    const found = equivalents(parseSymbol('C9')).find((e) => chordSymbol(e.chord) === 'A#b5/C')
    expect(found).toMatchObject({ match: 'partial', missing: ['5th'] })
  })

  it('never offers the chord itself or one of its inversions', () => {
    const list = symbols('C')
    expect(list).not.toContain('C')
    expect(list).not.toContain('C/E')
    expect(list).not.toContain('C/G')
  })

  it('lists exact matches first and at most twelve', () => {
    const list = equivalents(parseSymbol('Cmaj9'))
    expect(list.length).toBeLessThanOrEqual(12)
    const firstPartial = list.findIndex((e) => e.match === 'partial')
    if (firstPartial >= 0) expect(list.slice(firstPartial).every((e) => e.match === 'partial')).toBe(true)
  })

  it('only offers chords the contract can name: each one parses back to itself', () => {
    for (const text of ['Cmaj9', 'G7', 'Am7', 'Bm7b5', 'F#dim7', 'Dsus', 'C/E']) {
      for (const e of equivalents(parseSymbol(text))) {
        expect(parseSymbol(chordSymbol(e.chord))).toEqual(e.chord)
      }
    }
  })
})
