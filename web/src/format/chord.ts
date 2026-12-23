import type { ChordEvent } from '../api/types'
import type { KeyRef } from '../harmony/pitch'
import { spellChord } from '../harmony/spell'
import { chordSuffix } from '../harmony/symbol'

export type ChordMode = 'basic' | 'precise'
/** Pop writes `Am7`, `Cmaj7`, `Bm7b5`; jazz writes `A-7`, `CΔ7`, `Bø`. */
export type ChordStyle = 'pop' | 'jazz'

type Shown = Pick<ChordEvent, 'chord' | 'symbol'>

function jazzSuffix(suffix: string): string {
  if (suffix === 'm7b5') return 'ø'
  if (suffix === 'm(maj7)') return '-Δ7'
  return suffix.replace(/^dim/, '°').replace(/^m(?!aj)/, '-').replace(/maj/, 'Δ')
}

/**
 * How a chord is written on the grid. Precise is the analysed symbol (`G9sus4`); Basic keeps only
 * the root, minor/diminished and the bass of an inversion (`G`), so a beginner sees the triad.
 * With a `key` the root and bass are spelled for it (`Bb`, not `A#`, in F); without one the
 * sharp-canonical symbol is shown as analysed.
 */
export function formatChord(event: Shown, mode: ChordMode, style: ChordStyle = 'pop', key?: KeyRef): string {
  if (mode === 'precise' && style === 'pop' && !key) return event.symbol
  const { chord } = event
  const { root, bass } = key ? spellChord(chord, key) : { root: chord.root, bass: chord.bass }
  const suffix =
    mode === 'precise'
      ? chordSuffix(chord)
      : chord.quality === 'minor'
        ? 'm'
        : chord.quality === 'diminished'
          ? 'dim'
          : ''
  return `${root}${style === 'jazz' ? jazzSuffix(suffix) : suffix}${bass ? `/${bass}` : ''}`
}
