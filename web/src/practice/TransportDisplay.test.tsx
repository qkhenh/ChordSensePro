import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createRef, Profiler } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Chart, RhythmEdits } from '../api/types'
import { buildGrid } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import { rhythmMap } from '../rhythm/map'
import type { Transport } from '../transport/types'
import { TransportDisplay } from './TransportDisplay'
import type { BeatLightsHandle } from './useMetronome'

const fixtures = import.meta.glob<Chart>('../../../contracts/fixtures/charts/autumn_leaves_gm.chart.json', {
  eager: true,
  import: 'default',
})
const detected: Chart = Object.values(fixtures)[0]
const EMPTY: RhythmEdits = { meter: null, tempo_scale: 1, shift_beats: 0, meter_changes: [], manual_grid: null, sections: null }
const withAlternative: Chart = {
  ...detected,
  metadata: { ...detected.metadata, rhythm: { ...detected.metadata.rhythm!, alternative: { numerator: 12, denominator: 8 }, meter_confidence: 0.4 } },
}
const unknown: Chart = {
  ...detected,
  metadata: {
    ...detected.metadata,
    rhythm: { status: 'unknown', beats_ms: [], downbeat_activation: [], downbeats_ms: [], segments: [], meter_confidence: 0, alternative: null, detector: 'test' },
  },
}

const transport = { pos: 0, currentTimeMs() { return this.pos } }
const rhythm = { update: vi.fn<(change: (e: RhythmEdits) => RhythmEdits) => void>(), reset: vi.fn() }
let commits = 0

function show(chart: Chart = detected, edits: RhythmEdits | null = null, durationMs = 125_000) {
  const grid = buildGrid(rhythmMap(chart.metadata, edits), chart.metadata.duration_ms, [])
  return render(
    <I18nProvider>
      <Profiler id="display" onRender={() => (commits += 1)}>
        <TransportDisplay
          chart={chart}
          edits={edits}
          grid={grid}
          transport={transport as unknown as Transport}
          durationMs={durationMs}
          rhythm={rhythm}
          lights={createRef<BeatLightsHandle>()}
          pulses={4}
          accents={[0]}
        />
      </Profiler>
    </I18nProvider>,
  )
}

beforeEach(() => {
  commits = 0
  transport.pos = 0
  rhythm.update.mockClear()
  rhythm.reset.mockClear()
})
afterEach(() => vi.useRealTimers())

describe('TransportDisplay', () => {
  it('shows the title, the key and the bar being played out of the total', () => {
    transport.pos = 3000 // Autumn Leaves: bar 2 of 8 (downbeats 480, 2662, …)
    show()
    expect(screen.getByText(detected.title)).toBeInTheDocument()
    expect(screen.getByText('G minor')).toBeInTheDocument()
    expect(screen.getByTestId('display-bar')).toHaveTextContent('2/8')
  })

  it('shows the meter of the song', () => {
    show()
    expect(screen.getByTestId('display-meter')).toHaveTextContent('4/4')
  })

  it('time, bar and meter refresh four times a second without re-rendering', () => {
    vi.useFakeTimers()
    show()
    const before = commits
    transport.pos = 10_000
    act(() => {
      vi.advanceTimersByTime(250)
    })
    expect(screen.getByTestId('display-bar')).toHaveTextContent('5/8')
    expect(screen.getByTestId('clock')).toHaveTextContent('0:10 / 2:05')
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(commits).toBe(before)
  })

  it('alternative is offered and one click saves it', async () => {
    show(withAlternative)
    await userEvent.click(screen.getByRole('button', { name: 'hoặc 12/8?' }))
    expect(rhythm.update.mock.calls[0][0](EMPTY).meter).toEqual({ numerator: 12, denominator: 8 })
  })

  it('no alternative after the person chose', () => {
    show(withAlternative, { ...EMPTY, meter: { numerator: 4, denominator: 4 } })
    expect(screen.queryByRole('button', { name: /hoặc/ })).not.toBeInTheDocument()
  })

  it('its menu offers every meter, ×2 / ÷2 and the AI rhythm', async () => {
    show()
    await userEvent.click(screen.getByRole('button', { name: 'Sửa nhịp của bài' }))
    await userEvent.click(screen.getByRole('button', { name: '3/4' }))
    expect(rhythm.update.mock.calls[0][0](EMPTY).meter).toEqual({ numerator: 3, denominator: 4 })
    await userEvent.click(screen.getByRole('button', { name: 'Sửa nhịp của bài' }))
    await userEvent.click(screen.getByRole('button', { name: 'Tempo gấp đôi' }))
    expect(rhythm.update.mock.calls[1][0](EMPTY).tempo_scale).toBe(2)
    await userEvent.click(screen.getByRole('button', { name: 'Sửa nhịp của bài' }))
    await userEvent.click(screen.getByRole('button', { name: 'Về bản của AI (nhịp)' }))
    expect(rhythm.reset).toHaveBeenCalledTimes(1)
  })

  it('shows nothing to correct while the rhythm is unknown', () => {
    show(unknown)
    expect(screen.getByTestId('display-meter')).toHaveTextContent('?')
    expect(screen.getByTestId('display-bar')).toHaveTextContent('–/–')
    expect(screen.getByRole('button', { name: 'Sửa nhịp của bài' })).toBeDisabled()
  })

  it('holds the beat lights', () => {
    show()
    expect(screen.getByTestId('beat-lights')).toBeInTheDocument()
  })
})

describe('clock', () => {
  beforeEach(() => vi.useFakeTimers())

  it('shows position and length, refreshed four times a second without re-rendering', () => {
    show()
    const clock = screen.getByTestId('clock')
    expect(clock).toHaveTextContent('0:00 / 2:05')
    const before = commits
    transport.pos = 65_900
    act(() => {
      vi.advanceTimersByTime(250)
    })
    expect(clock).toHaveTextContent('1:05 / 2:05')
    expect(commits).toBe(before)
  })

  it('writes to the page at most four times a second', () => {
    show()
    const clock = screen.getByTestId('clock')
    const write = vi.spyOn(clock, 'textContent', 'set')
    for (let i = 1; i <= 8; i++) {
      transport.pos = i * 1000
      act(() => {
        vi.advanceTimersByTime(125)
      })
    }
    expect(write.mock.calls.length).toBeLessThanOrEqual(4)
  })

  it('stops when the display goes away', () => {
    const { unmount } = show()
    unmount()
    expect(vi.getTimerCount()).toBe(0)
  })
})

