import { describe, expect, it } from 'vitest'
import type { ChordLabel } from '../api/types'
import { CHORD_SUFFIX, EXTENSIONS, QUALITIES, isValidCombo, nearestValid, upgradeStoredEvent, validCombos } from './vocabulary'

interface Golden {
  valid: { text: string; chord: ChordLabel; symbol: string }[]
}

const golden = Object.values(
  import.meta.glob<Golden>('../../../contracts/fixtures/harmony/symbols_golden.json', { eager: true, import: 'default' }),
)[0]

describe('vocabulary', () => {
  it('has 6 qualities, 15 extensions and 41 real chords', () => {
    expect(QUALITIES).toHaveLength(6)
    expect(EXTENSIONS).toHaveLength(15)
    expect(validCombos()).toHaveLength(41)
    expect(isValidCombo('major', 'min7')).toBe(false)
    expect(isValidCombo('sus4', 'nat9')).toBe(true)
  })

  it('CHORD_SUFFIX matches every bass-less C chord of the golden file', () => {
    const rooted = golden.valid.filter((c) => c.chord.root === 'C' && !c.chord.bass && c.text === c.symbol)
    expect(rooted.length).toBeGreaterThan(0)
    for (const c of rooted) {
      expect(CHORD_SUFFIX.get(`${c.chord.quality}|${c.chord.extension}`)).toBe(c.symbol.slice(1))
    }
  })

  it.each([
    ['dominant', 'none', ['dominant', 'dom7']],
    ['dominant', 'maj7', ['dominant', 'dom7']],
    ['major', 'min7', ['dominant', 'dom7']],
    ['minor', 'dom7', ['minor', 'min7']],
    ['sus4', 'add9', ['sus4', 'none']],
    ['diminished', 'nat9', ['diminished', 'none']],
    ['major', 'nat9', ['major', 'nat9']],
    ['suspended', 'dom7', ['sus4', 'dom7']],
  ] as const)('nearestValid(%s, %s)', (q, e, want) => {
    expect(nearestValid(q, e)).toEqual(want)
  })

  it('nearestValid always lands on a real chord', () => {
    for (const q of QUALITIES) for (const e of EXTENSIONS) expect(isValidCombo(...nearestValid(q, e))).toBe(true)
  })
})

describe('upgradeStoredEvent', () => {
  const base = { event_id: 'e', start_ms: 0, end_ms: 1000, confidence: 0.9 }

  it('reads suspended as sus4 and rewrites the symbol', () => {
    const out = upgradeStoredEvent({ ...base, chord: { root: 'C', quality: 'suspended', extension: 'dom7', bass: null }, symbol: 'Csus7' })
    expect(out.chord.quality).toBe('sus4')
    expect(out.chord.extension).toBe('dom7')
    expect(out.symbol).toBe('C7sus4')
  })

  it('maps an invalid pair and keeps the bass in the symbol', () => {
    const out = upgradeStoredEvent({ ...base, chord: { root: 'C', quality: 'major', extension: 'min7', bass: 'E' }, symbol: 'C[major+min7]/E' })
    expect(out.chord).toMatchObject({ quality: 'dominant', extension: 'dom7' })
    expect(out.symbol).toBe('C7/E')
  })

  it('returns a current event unchanged and an unreadable one as is', () => {
    const ok = { ...base, chord: { root: 'A', quality: 'minor', extension: 'min7', bass: null }, symbol: 'Am7' }
    expect(upgradeStoredEvent(ok)).toBe(ok)
    const weird = { foo: 1 }
    expect(upgradeStoredEvent(weird)).toBe(weird)
  })
})
