import { render, screen } from '@testing-library/react'
import { createRef } from 'react'
import { describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata, ChordEvent } from '../api/types'
import { gridFor } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import { dictionaries } from '../i18n/messages'
import { SmartGrid } from './SmartGrid'

const meta: AnalysisMetadata = {
  duration_ms: 8_000,
  key: { tonic: 'C', mode: 'major', confidence: 0.9 },
  beat_grid: {
    tempo_bpm: 120,
    tempo_confidence: 0.9,
    time_signature: { numerator: 4, denominator: 4 },
    beats_per_bar: 4,
    first_beat_offset_ms: 0,
    downbeats_ms: null,
  },
  model_version: 'm',
  pipeline_version: 'p',
  structure: 'unavailable',
  rhythm: null,
  sections: [],
}

const dm7: ChordEvent = {
  event_id: 'a',
  start_ms: 0,
  end_ms: 2000,
  chord: { root: 'D', quality: 'minor', extension: 'min7', bass: null },
  symbol: 'Dm7',
  confidence: null,
  is_user_edited: false,
}
const g7: ChordEvent = {
  event_id: 'b',
  start_ms: 2000,
  end_ms: 4000,
  chord: { root: 'G', quality: 'dominant', extension: 'dom7', bass: null },
  symbol: 'G7',
  confidence: null,
  is_user_edited: false,
}

const key = { tonic: 'C', mode: 'major' } as const
const grid = gridFor(meta, [dm7, g7])

function ui(props: Partial<React.ComponentProps<typeof SmartGrid>> = {}) {
  return (
    <I18nProvider>
      <SmartGrid grid={grid} mode="precise" rootRef={createRef<HTMLDivElement>()} onSeek={() => {}} keyRef={key} {...props} />
    </I18nProvider>
  )
}

describe('harmony on the grid', () => {
  it('shows nothing extra unless asked', () => {
    render(ui())
    expect(screen.queryByText('ii7')).not.toBeInTheDocument()
  })

  it('shows the Roman numeral and the scale under each chord, with its tones in a tooltip', () => {
    render(ui({ showHarmony: true }))
    expect(screen.getByText('ii7')).toBeInTheDocument()
    expect(screen.getByText('D Dorian')).toBeInTheDocument()
    expect(screen.getByText('V7')).toBeInTheDocument()
    expect(screen.getByTitle('D F A C')).toBeInTheDocument()
  })

  it('writes the chords in jazz style', () => {
    render(ui({ style: 'jazz' }))
    expect(screen.getAllByText('D-7').length).toBeGreaterThan(0)
  })

  it('redraws only the bars whose text changes when harmony is switched on or the style changes', () => {
    const label = vi.spyOn(dictionaries.vi.practice, 'bar')
    const { rerender } = render(ui())
    label.mockClear()
    rerender(ui({ style: 'jazz' }))
    expect(new Set(label.mock.calls.map(([n]) => n))).toEqual(new Set([1])) // Dm7 -> D-7; G7 is the same
    label.mockClear()
    rerender(ui({ style: 'jazz', showHarmony: true }))
    expect(new Set(label.mock.calls.map(([n]) => n))).toEqual(new Set([1, 2]))
    label.mockRestore()
  })
})

describe('editing one chord', () => {
  it('redraws only the bar that changed, although the grid is built again', () => {
    const label = vi.spyOn(dictionaries.vi.practice, 'bar')
    const events = [0, 1, 2, 3].map((i): ChordEvent => ({ ...dm7, event_id: `e${i}`, start_ms: i * 2000, end_ms: (i + 1) * 2000 }))
    const first = gridFor(meta, events)
    const { rerender } = render(ui({ grid: first }))
    label.mockClear()
    const edited = events.map((e, i) => (i === 2 ? { ...e, chord: g7.chord, symbol: 'G7' } : e))
    rerender(ui({ grid: gridFor(meta, edited) }))
    // bar 3 changes, and bar 4 stops being "%" of it: those two, nothing else
    expect(new Set(label.mock.calls.map(([n]) => n))).toEqual(new Set([3, 4]))
    label.mockRestore()
  })
})
