import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createRef } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata, ChordEvent } from '../api/types'
import { formatChord } from '../format/chord'
import { gridFor } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import { SmartGrid } from './SmartGrid'

vi.mock('../format/chord', async (original) => {
  const real = await original<typeof import('../format/chord')>()
  return { ...real, formatChord: vi.fn(real.formatChord) }
})

const meta = (duration = 16_000): AnalysisMetadata => ({
  duration_ms: duration,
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
})

const chord = (id: string, start: number, end: number, symbol: string, quality: 'major' | 'minor' | 'sus4', extension: ChordEvent['chord']['extension'] = 'none'): ChordEvent => ({
  event_id: id,
  start_ms: start,
  end_ms: end,
  chord: { root: 'G', quality, extension, bass: null },
  symbol,
  confidence: null,
  is_user_edited: false,
})

const events = [
  chord('a', 0, 2000, 'Gm', 'minor'),
  chord('b', 2000, 3000, 'G9sus4', 'sus4', 'nat9'),
  chord('c', 3000, 6000, 'G', 'major'),
]

function show(props: Partial<Parameters<typeof SmartGrid>[0]> = {}) {
  const grid = props.grid ?? gridFor(meta(), events)
  const onSeek = props.onSeek ?? vi.fn()
  const view = render(<SmartGrid grid={grid} mode="precise" onSeek={onSeek} rootRef={createRef()} {...props} />)
  return { grid, onSeek, ...view }
}

beforeEach(() => {
  vi.mocked(formatChord).mockClear() // braces: a returned function would be run as cleanup
})

describe('layout', () => {
  it('has one button per bar, numbered from 1', () => {
    show()
    const cells = screen.getAllByRole('button')
    expect(cells).toHaveLength(8) // 16 s at 2 s a bar
    expect(cells[0]).toHaveAccessibleName(/^Ô nhịp 1\b/)
    expect(cells[7]).toHaveAccessibleName(/^Ô nhịp 8\b/)
  })

  it('names the grid for screen readers', () => {
    show()
    expect(screen.getByRole('group', { name: 'Lưới hợp âm' })).toBeInTheDocument()
  })

  it('gives every cell a data-bar index the playhead can find', () => {
    show()
    const indexes = screen.getAllByRole('button').map((b) => b.getAttribute('data-bar'))
    expect(indexes).toEqual(['0', '1', '2', '3', '4', '5', '6', '7'])
  })

  it('starts with no bar highlighted', () => {
    show()
    expect(document.querySelector('[data-current="true"]')).toBeNull()
  })
})

describe('chords', () => {
  it('writes the chords of a bar in time order', () => {
    show()
    const first = screen.getAllByRole('button')[0]
    expect(within(first).getByText('Gm')).toBeInTheDocument()
    const second = screen.getAllByRole('button')[1]
    expect(within(second).getByText('G9sus4')).toBeInTheDocument()
    expect(within(second).getByText('G')).toBeInTheDocument()
  })

  it('shows the simplified name in basic mode', () => {
    show({ mode: 'basic' })
    expect(screen.queryByText('G9sus4')).not.toBeInTheDocument()
    expect(within(screen.getAllByRole('button')[1]).getAllByText('G').length).toBeGreaterThan(0)
  })

  it('dims a chord that is only carried over from the bar before', () => {
    show()
    const carried = within(screen.getAllByRole('button')[2]).getByText('G') // 3000-6000 spans bars 1 and 2
    expect(carried).toHaveAttribute('data-carried', 'true')
    const starting = within(screen.getAllByRole('button')[1]).getAllByText('G')[0]
    expect(starting).not.toHaveAttribute('data-carried')
  })

  it('leaves bars without a chord empty but still clickable', () => {
    show()
    const empty = screen.getAllByRole('button')[6]
    expect(empty).toHaveTextContent('7')
    expect(empty).not.toBeDisabled()
  })

  it('mentions the chords in the cell\'s accessible name', () => {
    show()
    expect(screen.getAllByRole('button')[0]).toHaveAccessibleName('Ô nhịp 1: Gm')
  })
})

describe('seeking', () => {
  it('a click on a bar asks to seek to where that bar begins', async () => {
    const { onSeek } = show()
    await userEvent.click(screen.getAllByRole('button')[4])
    expect(onSeek).toHaveBeenCalledWith(8000)
  })

  it('the keyboard works too', async () => {
    const { onSeek } = show()
    screen.getAllByRole('button')[2].focus()
    await userEvent.keyboard('{Enter}')
    expect(onSeek).toHaveBeenCalledWith(4000)
  })
})

describe('lead sheet', () => {
  const detected = (
    duration: number,
    bars: [number, number][], // [start ms, beats] of each bar, beats 500 ms apart
    sections: AnalysisMetadata['sections'] = [],
  ): AnalysisMetadata => {
    const beats = bars.flatMap(([start, n]) => Array.from({ length: n }, (_, i) => start + i * 500))
    const segments: NonNullable<AnalysisMetadata['rhythm']>['segments'] = []
    bars.forEach(([, n], i) => {
      if (i === 0 || n !== bars[i - 1][1]) {
        segments.push({ start_bar: i, time_signature: { numerator: n, denominator: 4 }, beats_per_bar: n, tempo_bpm: 120, accents: [0] })
      }
    })
    return {
      ...meta(duration),
      rhythm: {
        status: 'detected',
        beats_ms: beats,
        downbeat_activation: beats.map(() => 0.5),
        downbeats_ms: bars.map(([start]) => start),
        segments,
        meter_confidence: 0.9,
        alternative: null,
        detector: 'test',
      },
      sections,
    }
  }
  const cells = () => screen.getAllByRole('button')

  it('gives each chord a share of the bar as long as it lasts, never narrower than its name', () => {
    show() // bar 2 (2000-4000 ms): G9sus4 on beat 1, G on beat 3
    const [first, second] = within(cells()[1]).getAllByTestId('chord')
    expect(first.style.flexGrow).toBe('0.5')
    expect(second.style.flexGrow).toBe('0.5')
    // laid out in a row, a long name pushes the next one along instead of being drawn over it
    expect(first.parentElement).toHaveClass('flex')
    expect(first).toHaveClass('min-w-max')
    expect(second).toHaveClass('min-w-max')
  })

  it('does not print again a chord that spills into the next bar for less than a beat', () => {
    // the D of bar 1 ends 300 ms into bar 2, where Bm starts: its name would cover Bm's
    const grid = gridFor(detected(8000, [[0, 4], [2000, 4], [4000, 4], [6000, 4]]), [
      chord('d', 0, 2300, 'D', 'major'),
      chord('bm', 2300, 4000, 'Bm', 'minor'),
    ])
    show({ grid })
    expect(within(cells()[1]).getAllByTestId('chord').map((c) => c.textContent)).toEqual(['Bm'])
  })

  it('draws a faint line on every pulse after the first', () => {
    show()
    expect(cells()[0].querySelectorAll('[data-pulse]')).toHaveLength(3)
    expect((cells()[0].querySelectorAll('[data-pulse]')[1] as HTMLElement).style.left).toBe('50%')
  })

  it('repeated bar shows percent', () => {
    const repeated = [chord('a', 0, 2000, 'Gm', 'minor'), chord('b', 2000, 4000, 'Gm', 'minor'), chord('c', 4000, 6000, 'G', 'major')]
    show({ grid: gridFor(meta(), repeated) })
    expect(within(cells()[0]).getByText('Gm')).toBeInTheDocument()
    expect(within(cells()[1]).queryByText('Gm')).not.toBeInTheDocument()
    expect(within(cells()[1]).getByText('%')).toBeInTheDocument()
    expect(cells()[1]).toHaveAccessibleName('Ô nhịp 2: Gm') // still named in full
    expect(within(cells()[2]).queryByText('%')).not.toBeInTheDocument()
    expect(within(cells()[3]).queryByText('%')).not.toBeInTheDocument() // an empty bar is not a repeat
  })

  it('section starts a new row with its letter and label', () => {
    const m = detected(12_000, [[0, 4], [2000, 4], [4000, 4], [6000, 4], [8000, 4], [10_000, 4]], [
      { start_ms: 0, end_ms: 4000, label: 'verse', number: 1, confidence: null },
      { start_ms: 4000, end_ms: 12_000, label: 'chorus', number: null, confidence: null },
    ])
    show({ grid: gridFor(m, []) })
    const rows = screen.getAllByTestId('grid-row')
    expect(rows.map((r) => r.querySelectorAll('[data-bar]').length)).toEqual([2, 4])
    expect(within(rows[0]).getByRole('heading', { name: '[A] Phiên khúc 1' })).toBeInTheDocument()
    expect(within(rows[1]).getByRole('heading', { name: '[B] Điệp khúc' })).toBeInTheDocument()
  })

  it('rows hold four bars counted from the section start', () => {
    const bars: [number, number][] = Array.from({ length: 7 }, (_, i) => [i * 2000, 4])
    const m = detected(14_000, bars, [{ start_ms: 2000, end_ms: 14_000, label: 'verse', number: null, confidence: null }])
    show({ grid: gridFor(m, []) })
    expect(screen.getAllByTestId('grid-row').map((r) => r.querySelectorAll('[data-bar]').length)).toEqual([1, 4, 2])
  })

  it('meter change printed on the bar', () => {
    show({ grid: gridFor(detected(5500, [[0, 4], [2000, 3], [3500, 4]]), []) })
    expect(within(cells()[0]).queryByTestId('meter')).not.toBeInTheDocument()
    expect(within(cells()[1]).getByTestId('meter')).toHaveTextContent('3/4')
    expect(within(cells()[2]).getByTestId('meter')).toHaveTextContent('4/4')
    expect(cells()[1].querySelectorAll('[data-pulse]')).toHaveLength(2)
  })

  it('unknown rhythm shows free cells', () => {
    const unknown: AnalysisMetadata = {
      ...meta(),
      rhythm: {
        status: 'unknown',
        beats_ms: [],
        downbeat_activation: [],
        downbeats_ms: [],
        segments: [],
        meter_confidence: 0,
        alternative: null,
        detector: 'test',
      },
    }
    const { onSeek } = show({ grid: gridFor(unknown, events) })
    expect(cells()).toHaveLength(3) // one per chord
    expect(cells()[1]).toHaveAttribute('data-free', 'true')
    expect(cells()[1].querySelectorAll('[data-pulse]')).toHaveLength(0)
    expect(within(cells()[1]).queryByText('2')).not.toBeInTheDocument() // no bar number
    expect(within(cells()[1]).getByText('G9sus4')).toBeInTheDocument()
    expect(screen.queryAllByTestId('grid-row')).toHaveLength(0)
    cells()[2].click()
    expect(onSeek).toHaveBeenCalledWith(3000)
  })

  it('every cell has a playhead line for the playhead to move', () => {
    show()
    expect(cells()[0].querySelector('[data-playhead]')).not.toBeNull()
  })
})

describe('staying cheap', () => {
  it('does not write the chord names again when the parent redraws with the same props', () => {
    const grid = gridFor(meta(), events)
    const onSeek = vi.fn()
    const ref = createRef<HTMLDivElement>()
    const { rerender } = render(<SmartGrid grid={grid} mode="precise" onSeek={onSeek} rootRef={ref} />)
    const calls = vi.mocked(formatChord).mock.calls.length
    rerender(<SmartGrid grid={grid} mode="precise" onSeek={onSeek} rootRef={ref} />)
    expect(vi.mocked(formatChord).mock.calls.length).toBe(calls)
  })

  it('writes the names again only when the mode changes', () => {
    const grid = gridFor(meta(), events)
    const onSeek = vi.fn()
    const ref = createRef<HTMLDivElement>()
    const { rerender } = render(<SmartGrid grid={grid} mode="precise" onSeek={onSeek} rootRef={ref} />)
    const calls = vi.mocked(formatChord).mock.calls.length
    rerender(<SmartGrid grid={grid} mode="basic" onSeek={onSeek} rootRef={ref} />)
    expect(vi.mocked(formatChord).mock.calls.length).toBeGreaterThan(calls)
  })

  it('draws a 400-bar chart in full (its speed is measured in a real browser: e2e/sync.perf)', () => {
    const grid = gridFor(meta(800_000), [])
    expect(grid.bars.length).toBeGreaterThanOrEqual(400)
    show({ grid })
    expect(screen.getAllByRole('button').length).toBe(grid.bars.length)
  })
})

describe('language', () => {
  it('speaks English when asked', () => {
    localStorage.setItem('chordsense.lang', 'en')
    render(
      <I18nProvider>
        <SmartGrid grid={gridFor(meta(), events)} mode="precise" onSeek={vi.fn()} rootRef={createRef()} />
      </I18nProvider>,
    )
    expect(screen.getByRole('group', { name: 'Chord grid' })).toBeInTheDocument()
    expect(screen.getAllByRole('button')[0]).toHaveAccessibleName('Bar 1: Gm')
  })
})
