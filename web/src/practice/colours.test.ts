import { describe, expect, it } from 'vitest'

// The practice page uses the system colours only (brand purple / cyan, glass panels): see
// docs/superpowers/specs/2026-11-08-practice-header-guitar-pro-design.md §3.
const sources = import.meta.glob<string>(['./*.tsx', '!./*.test.tsx'], { query: '?raw', import: 'default', eager: true })

describe('practice page colours', () => {
  it('reads the practice components', () => {
    expect(Object.keys(sources).length).toBeGreaterThan(10)
  })

  it.each(Object.entries(sources))('no teal classes in practice components: %s', (_file, source) => {
    expect(source).not.toMatch(/\bteal-\d/)
    expect(source).not.toMatch(/#5eead4/i) // the old teal playhead
  })
})
