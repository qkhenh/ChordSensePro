import type { ChordLabel } from '../api/types'
import { SHARP_ROOTS } from './pitch'
import { chordTones } from './scales'
import { parseSymbol, chordSymbol } from './symbol'

export interface Equivalent {
  chord: ChordLabel
  /** `exact`: the same notes; `partial`: the same notes with the third and/or fifth left out. */
  match: 'exact' | 'partial'
  missing: ('3rd' | '5th')[]
}

const MAX_RESULTS = 12
const QUALITIES: ChordLabel['quality'][] = ['major', 'minor', 'dominant', 'diminished', 'suspended']
const EXTENSIONS: ChordLabel['extension'][] = [
  'none', 'b5', '#5', 'maj7', 'min7', 'dom7', 'add9', 'b9', 'nat9', '#9', 'nat11', '#11', 'nat13', 'b13', 'alt',
]

interface Candidate {
  chord: ChordLabel
  symbol: string
  pitches: ReadonlySet<number>
}

/** Pitch classes sounding in a chord (bass included) and the pitches of its third and fifth. */
function describe(chord: ChordLabel): { pitches: Set<number>; third: number | null; fifth: number | null } {
  const rootPitch = SHARP_ROOTS.indexOf(chord.root)
  const tones = chordTones(chord)
  const at = (degree: number) => {
    const tone = tones.find(([, d]) => d === degree)
    return tone ? (rootPitch + tone[0]) % 12 : null
  }
  const pitches = new Set(tones.map(([semitones]) => (rootPitch + semitones) % 12))
  if (chord.bass) pitches.add(SHARP_ROOTS.indexOf(chord.bass))
  return { pitches, third: at(3), fifth: at(5) }
}

let candidates: Candidate[] | null = null

/** Every chord the contract can name, once per symbol (a symbol that cannot be told apart is skipped). */
function allCandidates(): Candidate[] {
  if (candidates) return candidates
  const found: Candidate[] = []
  for (const root of SHARP_ROOTS) {
    for (const quality of QUALITIES) {
      for (const extension of EXTENSIONS) {
        for (const bass of [null, ...SHARP_ROOTS.filter((b) => b !== root)]) {
          const chord: ChordLabel = { root, quality, extension, bass }
          const symbol = chordSymbol(chord)
          const canonical = parseSymbol(symbol)
          if (canonical.quality !== quality || canonical.extension !== extension) continue
          found.push({ chord, symbol, pitches: describe(chord).pitches })
        }
      }
    }
  }
  candidates = found
  return found
}

/** Other ways to write the same sound (exact) or nearly (partial), simplest first. */
export function equivalents(chord: ChordLabel): Equivalent[] {
  const { pitches, third, fifth } = describe(chord)
  const rootPitch = SHARP_ROOTS.indexOf(chord.root)
  const own = chordSymbol(chord)
  const results: (Equivalent & { rank: number; symbol: string })[] = []

  for (const candidate of allCandidates()) {
    const other = candidate.chord
    if (candidate.symbol === own) continue
    if (other.root === chord.root && other.quality === chord.quality && other.extension === chord.extension) continue // an inversion
    const sounds = candidate.pitches
    if (sounds.size === pitches.size && [...sounds].every((p) => pitches.has(p))) {
      results.push({ chord: other, match: 'exact', missing: [], rank: other.bass ? 1 : 0, symbol: candidate.symbol })
      continue
    }
    if (sounds.size >= pitches.size || ![...sounds].every((p) => pitches.has(p)) || !sounds.has(rootPitch)) continue
    const lacking = [...pitches].filter((p) => !sounds.has(p))
    const missing: ('3rd' | '5th')[] = []
    for (const p of lacking) {
      if (p === third) missing.push('3rd')
      else if (p === fifth) missing.push('5th')
    }
    if (missing.length === lacking.length) {
      results.push({ chord: other, match: 'partial', missing, rank: missing.length * 2 + (other.bass ? 1 : 0), symbol: candidate.symbol })
    }
  }
  results.sort((a, b) => (a.match === b.match ? 0 : a.match === 'exact' ? -1 : 1) || a.rank - b.rank || a.symbol.length - b.symbol.length || a.symbol.localeCompare(b.symbol))
  return results.slice(0, MAX_RESULTS).map(({ chord: c, match, missing }) => ({ chord: c, match, missing }))
}
