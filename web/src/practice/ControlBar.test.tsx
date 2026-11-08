import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Profiler } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata, RhythmEdits } from '../api/types'
import { gridFor, type Grid } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import type { BeatSource } from '../metronome/beats'
import { scheduleClick } from '../metronome/click'
import type { PlaybackClock, SchedulerOptions } from '../metronome/scheduler'
import type { Rate, Transport } from '../transport/types'
import { resetAudioContext } from './audio'
import { ControlBar, type RhythmControl } from './ControlBar'
import { PracticeController } from './controller'
import type { Entitlements, Feature } from './entitlements'
import { useChordMode } from './useChordMode'
import { useHarmonyView } from './useHarmonyView'
import { useMetronome } from './useMetronome'

interface FakeScheduler {
  ctx: unknown
  source: BeatSource
  clock: PlaybackClock
  opts: SchedulerOptions
  start: ReturnType<typeof vi.fn>
  stop: ReturnType<typeof vi.fn>
  reset: ReturnType<typeof vi.fn>
  setTimbre: ReturnType<typeof vi.fn>
  setVolume: ReturnType<typeof vi.fn>
}
const made = vi.hoisted(() => ({ schedulers: [] as unknown[] }))
vi.mock('../metronome/scheduler', () => ({
  MetronomeScheduler: class {
    start = vi.fn()
    stop = vi.fn()
    reset = vi.fn()
    setTimbre = vi.fn()
    setVolume = vi.fn()
    constructor(ctx: unknown, source: unknown, clock: unknown, opts: unknown) {
      Object.assign(this, { ctx, source, clock, opts })
      made.schedulers.push(this)
    }
  },
}))
vi.mock('../metronome/click', () => ({ scheduleClick: vi.fn(() => () => {}) }))

const schedulers = () => made.schedulers as FakeScheduler[]
const latest = () => schedulers()[schedulers().length - 1]

const meta: AnalysisMetadata = {
  duration_ms: 40_000,
  key: { tonic: 'C', mode: 'major', confidence: 0.9 },
  beat_grid: {
    tempo_bpm: 120,
    tempo_confidence: 0.9,
    time_signature: { numerator: 4, denominator: 4 },
    beats_per_bar: 4,
    first_beat_offset_ms: 500,
    downbeats_ms: null,
  },
  model_version: 'm',
  pipeline_version: 'p',
  rhythm: null,
  sections: [],
}
const grid = gridFor(meta, [])

const ctx = { currentTime: 12.5, state: 'suspended', resume: vi.fn(async () => {}), close: vi.fn(async () => {}) }
const transport = {
  state: 'paused',
  pos: 4321,
  capabilities: { rate: true },
  currentTimeMs() {
    return this.pos
  },
  play: vi.fn(async () => {}),
}
const seeks: number[] = []
const controller = new PracticeController(
  { seek: (ms) => seeks.push(ms), currentTimeMs: () => transport.pos },
  grid,
)

const ALL: Entitlements = { speed: true, songSyncMetronome: true, countIn: true, loopSpeed: true, editCloud: true }
const FREE: Entitlements = { speed: false, songSyncMetronome: false, countIn: false, loopSpeed: true, editCloud: false }
const EMPTY_EDITS: RhythmEdits = {
  meter: null,
  tempo_scale: 1,
  shift_beats: 0,
  meter_changes: [],
  manual_grid: null,
  sections: null,
}

interface HarnessProps {
  grid?: Grid
  rate?: Rate
  songSync?: boolean
  playing?: boolean
  canPlay?: boolean
  noTransport?: boolean
  loop?: { from: number; to: number } | null
  entitlements?: Entitlements
  rhythm?: RhythmControl
  volume?: number
  speedLocked?: boolean
  withVolume?: boolean
}

const calls = {
  toggle: vi.fn(),
  rate: vi.fn(),
  volume: vi.fn(),
  clearLoop: vi.fn(),
  restart: vi.fn(),
  locked: vi.fn<(f: Feature) => void>(),
}
let commits = 0

function Harness(p: HarnessProps) {
  const metronome = useMetronome({
    transport: transport as unknown as Transport,
    grid: p.grid ?? grid,
    controller,
    rate: p.rate ?? 1,
    songSync: p.songSync ?? false,
  })
  const [mode, setMode] = useChordMode()
  const harmony = useHarmonyView()
  return (
    <I18nProvider>
      <Profiler id="bar" onRender={() => (commits += 1)}>
        <ControlBar
          transport={p.noTransport ? null : (transport as unknown as Transport)}
          playing={p.playing ?? false}
          canPlay={p.canPlay ?? true}
          durationMs={125_000}
          rate={p.rate ?? 1}
          onToggle={calls.toggle}
          onRate={calls.rate}
          onRestart={calls.restart}
          volume={p.volume ?? 1}
          onVolume={p.withVolume ? calls.volume : undefined}
          speedLocked={p.speedLocked ?? false}
          loop={p.loop ?? null}
          onClearLoop={calls.clearLoop}
          chordMode={mode}
          onChordMode={setMode}
          harmony={harmony}
          metronome={metronome}
          entitlements={p.entitlements ?? ALL}
          onLocked={calls.locked}
          keyLabel="C"
          meterChip={<span data-testid="chip">4/4</span>}
          rhythm={p.rhythm}
        />
      </Profiler>
      <output data-testid="mode">{mode}</output>
      <output data-testid="harmony">{`${harmony.style}/${harmony.showHarmony}`}</output>
      <button
        type="button"
        onClick={() => {
          void metronome.runCountIn().then((go) => {
            if (go) void transport.play()
          })
        }}
      >
        go
      </button>
    </I18nProvider>
  )
}

beforeEach(() => {
  made.schedulers.length = 0
  localStorage.clear()
  commits = 0
  transport.state = 'paused'
  transport.pos = 4321
  transport.capabilities.rate = true
  transport.play.mockClear()
  Object.values(calls).forEach((fn) => fn.mockClear())
  ctx.currentTime = 12.5
  ctx.resume.mockClear()
  vi.mocked(scheduleClick).mockClear()
  vi.stubGlobal('AudioContext', class { constructor() { return ctx } })
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
  vi.restoreAllMocks()
  resetAudioContext()
})

const enable = () => userEvent.click(screen.getByRole('switch', { name: 'Metronome' }))
const openMore = () => userEvent.click(screen.getByRole('button', { name: 'Thêm tuỳ chọn metronome' }))
const bpm = () => screen.getByRole('textbox', { name: 'BPM' })

// --- layout -------------------------------------------------------------------------

describe('layout', () => {
  it('expanded row is a row under the bar and remembers being open', async () => {
    const first = render(<Harness />)
    expect(screen.queryByTestId('control-row-2')).not.toBeInTheDocument()
    await openMore()
    const row2 = screen.getByTestId('control-row-2')
    const main = screen.getByTestId('control-row-1')
    expect(main.nextElementSibling).toBe(row2) // directly under the bar, not a popover
    expect(row2.closest('[role="dialog"], [role="menu"]')).toBeNull()
    expect(screen.getByRole('button', { name: 'Thêm tuỳ chọn metronome' })).toHaveAttribute('aria-expanded', 'true')
    expect(localStorage.getItem('chordsense.controlBarOpen')).toBe('1')
    first.unmount()
    render(<Harness />)
    expect(screen.getByTestId('control-row-2')).toBeInTheDocument()
  })

  it('still opens when storage is blocked', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    render(<Harness />)
    await openMore()
    expect(screen.getByTestId('control-row-2')).toBeInTheDocument()
  })

  it('shows the key and the meter chip it is given', () => {
    render(<Harness />)
    expect(within(screen.getByTestId('control-row-1')).getByText('C')).toBeInTheDocument()
    expect(screen.getByTestId('chip')).toBeInTheDocument()
  })
})

// --- transport (was TransportBar) ---------------------------------------------------

describe('play button', () => {
  it('offers Play, or Pause while playing, and calls back on click', async () => {
    const { rerender } = render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Phát' }))
    expect(calls.toggle).toHaveBeenCalledTimes(1)
    rerender(<Harness playing />)
    expect(screen.getByRole('button', { name: 'Tạm dừng' })).toBeInTheDocument()
  })

  it('is disabled until the song can be played', () => {
    render(<Harness canPlay={false} />)
    expect(screen.getByRole('button', { name: 'Phát' })).toBeDisabled()
  })

  it('goes back to the start', async () => {
    render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Về đầu bài' }))
    expect(calls.restart).toHaveBeenCalledTimes(1)
  })
})

describe('clock', () => {
  beforeEach(() => vi.useFakeTimers())

  it('shows position and length, refreshed four times a second without re-rendering', () => {
    transport.pos = 0
    render(<Harness />)
    const clock = screen.getByTestId('clock')
    expect(clock).toHaveTextContent('0:00 / 2:05')
    const before = commits
    transport.pos = 65_900
    act(() => {
      vi.advanceTimersByTime(250)
    })
    expect(clock).toHaveTextContent('1:05 / 2:05')
    act(() => {
      vi.advanceTimersByTime(2000)
    })
    expect(commits).toBe(before)
  })

  it('writes to the page at most four times a second', () => {
    render(<Harness />)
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

  it('stops when the bar goes away', () => {
    const { unmount } = render(<Harness />)
    unmount()
    expect(vi.getTimerCount()).toBe(0)
  })
})

describe('speed', () => {
  it('lists 0.5×, 0.75× and 1× with the current one pressed', async () => {
    render(<Harness rate={0.75} />)
    expect(screen.getByRole('button', { name: '0.75×' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: '1×' })).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(screen.getByRole('button', { name: '0.5×' }))
    expect(calls.rate).toHaveBeenCalledWith(0.5)
  })

  it('is switched off, with the reason, for a source that cannot change speed', () => {
    transport.capabilities.rate = false
    render(<Harness />)
    for (const name of ['0.5×', '0.75×', '1×']) expect(screen.getByRole('button', { name })).toBeDisabled()
    expect(screen.getByRole('group', { name: 'Tốc độ' })).toHaveAttribute('title', expect.stringMatching(/không hỗ trợ đổi tốc độ/i))
  })

  it('marks the slower speeds as Pro on the Free plan', () => {
    render(<Harness speedLocked />)
    expect(screen.getByRole('button', { name: /0\.5×/ })).toHaveTextContent('Pro')
    expect(screen.getByRole('button', { name: '1×' })).not.toHaveTextContent('Pro')
  })
})

describe('song volume', () => {
  it('has a slider for how loud the song is, and reports the new level', () => {
    render(<Harness withVolume volume={0.8} />)
    const slider = screen.getByRole('slider', { name: 'Âm lượng bài hát' })
    expect(slider).toHaveValue('0.8')
    fireEvent.change(slider, { target: { value: '0.3' } })
    expect(calls.volume).toHaveBeenCalledWith(0.3)
  })

  it('shows no slider when nothing handles it', () => {
    render(<Harness />)
    expect(screen.queryByRole('slider', { name: 'Âm lượng bài hát' })).not.toBeInTheDocument()
  })
})

// --- loop (was LoopControls) ----------------------------------------------------------

describe('loop', () => {
  it('names the looped bars counting from 1 and clears on request', async () => {
    render(<Harness loop={{ from: 8, to: 15 }} />)
    expect(screen.getByText('ô 9–16')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Xoá loop' }))
    expect(calls.clearLoop).toHaveBeenCalledTimes(1)
  })

  it('explains how to choose a loop when there is none', () => {
    render(<Harness />)
    expect(screen.queryByRole('button', { name: 'Xoá loop' })).not.toBeInTheDocument()
    expect(screen.getByText('Loop')).toHaveAttribute('title', expect.stringMatching(/kéo/i))
  })
})

// --- chord display (was ChordModeToggle, HarmonyToggle) --------------------------------

describe('chord mode', () => {
  it('starts on Precise and marks the active choice', () => {
    render(<Harness />)
    expect(screen.getByTestId('mode')).toHaveTextContent('precise')
    expect(screen.getByRole('button', { name: 'Chi tiết' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Cơ bản' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('switches on click and remembers the choice after a reload', async () => {
    const first = render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Cơ bản' }))
    expect(screen.getByTestId('mode')).toHaveTextContent('basic')
    expect(localStorage.getItem('chordsense.chordMode')).toBe('basic')
    first.unmount()
    render(<Harness />)
    expect(screen.getByTestId('mode')).toHaveTextContent('basic')
  })

  it('ignores a stored value it does not know', () => {
    localStorage.setItem('chordsense.chordMode', 'jazz')
    render(<Harness />)
    expect(screen.getByTestId('mode')).toHaveTextContent('precise')
  })

  it('still works when storage is blocked', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Cơ bản' }))
    expect(screen.getByTestId('mode')).toHaveTextContent('basic')
  })
})

describe('harmony view', () => {
  it('starts on pop with the harmony line off', () => {
    render(<Harness />)
    expect(screen.getByTestId('harmony')).toHaveTextContent('pop/false')
    expect(screen.getByRole('button', { name: 'Pop' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Hòa âm' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('remembers both choices after a reload', async () => {
    const first = render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Jazz' }))
    await userEvent.click(screen.getByRole('button', { name: 'Hòa âm' }))
    first.unmount()
    render(<Harness />)
    expect(screen.getByTestId('harmony')).toHaveTextContent('jazz/true')
  })

  it('still works when storage is blocked', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Jazz' }))
    expect(screen.getByTestId('harmony')).toHaveTextContent('jazz/false')
  })
})

// --- metronome (was MetronomePanel) ---------------------------------------------------

describe('switching on', () => {
  it('starts a scheduler on the shared audio context after resuming it', async () => {
    render(<Harness />)
    expect(schedulers()).toHaveLength(0)
    await enable()
    expect(ctx.resume).toHaveBeenCalled()
    expect(schedulers()).toHaveLength(1)
    expect(latest().ctx).toBe(ctx)
    expect(latest().start).toHaveBeenCalled()
    expect(screen.getByRole('switch', { name: 'Metronome' })).toHaveAttribute('aria-checked', 'true')
  })

  it('is silent while the song is not playing, even when switched on', async () => {
    render(<Harness />)
    await enable()
    expect(latest().clock.sample().playing).toBe(false)
    transport.state = 'playing'
    expect(latest().clock.sample().playing).toBe(true)
  })

  it('manual mode counts from where the song starts playing, so beat 1 is the start', async () => {
    render(<Harness />)
    await enable()
    transport.state = 'playing'
    transport.pos = 4321
    expect(latest().clock.sample()).toMatchObject({ songMs: 0, rate: 1, playing: true })
    transport.pos = 4921
    expect(latest().clock.sample().songMs).toBe(600)
  })

  it('manual mode starts counting again from wherever the person jumps to', async () => {
    render(<Harness />)
    await enable()
    transport.state = 'playing'
    transport.pos = 4321
    latest().clock.sample()
    act(() => controller.seek(20_000))
    transport.pos = 20_000
    expect(latest().clock.sample().songMs).toBe(0)
    transport.pos = 20_750
    expect(latest().clock.sample().songMs).toBe(750)
    expect(latest().reset).toHaveBeenCalled()
  })

  it('manual mode counts again after a pause, from where the song resumes', async () => {
    render(<Harness />)
    await enable()
    transport.state = 'playing'
    transport.pos = 1000
    latest().clock.sample()
    transport.state = 'paused'
    latest().clock.sample()
    transport.pos = 7000
    transport.state = 'playing'
    expect(latest().clock.sample().songMs).toBe(0)
  })

  it('manual mode clicks at the song tempo to begin with', async () => {
    render(<Harness />)
    await enable()
    expect(bpm()).toHaveValue('120')
    const beats = latest().source.beatsBetween(0, 1100)
    expect(beats.map((b) => b.ms)).toEqual([0, 500, 1000])
    expect(beats.map((b) => b.accent)).toEqual([true, false, false])
  })
})

describe('beat lights', () => {
  it('beat lights follow pulses without re-rendering', async () => {
    render(<Harness />)
    await enable()
    const lights = screen.getByTestId('beat-lights')
    expect(lights.children).toHaveLength(4) // the 4/4 the song starts in
    const before = commits
    const onBeat = latest().opts.onBeat!
    onBeat({ ms: 0, accent: true, pulse: 0, pulses: 6, accents: [0, 3] })
    expect(lights.children).toHaveLength(6)
    expect([...lights.children].map((l) => l.getAttribute('data-accent'))).toEqual(['true', 'false', 'false', 'true', 'false', 'false'])
    expect(lights.children[0]).toHaveAttribute('data-current', 'true')
    onBeat({ ms: 250, accent: false, pulse: 1, pulses: 6, accents: [0, 3] })
    expect(lights.children[0]).toHaveAttribute('data-current', 'false')
    expect(lights.children[1]).toHaveAttribute('data-current', 'true')
    expect(commits).toBe(before)
  })
})

describe('song sync', () => {
  it('is the starting mode for a person who has it, Manual for one who has not', async () => {
    const first = render(<Harness songSync />)
    await openMore()
    expect(screen.getByRole('radio', { name: /Theo bài/ })).toBeChecked()
    first.unmount()
    render(<Harness />)
    expect(screen.getByRole('radio', { name: 'Tự đặt' })).toBeChecked()
  })

  it('follows the beats of the grid, with the first beat of each bar accented', async () => {
    render(<Harness />)
    await enable()
    await openMore()
    await userEvent.click(screen.getByRole('radio', { name: 'Theo bài' }))
    const beats = latest().source.beatsBetween(0, 3000)
    expect(beats[0]).toMatchObject({ ms: 500, accent: true })
    expect(beats.slice(0, 5).map((b) => b.accent)).toEqual([true, false, false, false, true])
    expect(beats.map((b) => b.ms)).toEqual(grid.bars.flatMap((bar) => bar.pulsesMs).filter((ms) => ms < 3000))
  })

  it('joins the song position, the audio clock and the current speed', async () => {
    const { rerender } = render(<Harness rate={0.75} />)
    await enable()
    await openMore()
    await userEvent.click(screen.getByRole('radio', { name: 'Theo bài' }))
    expect(latest().clock.sample()).toEqual({ songMs: 4321, ctxTime: 12.5, rate: 0.75, playing: false })
    transport.state = 'playing'
    transport.pos = 9000
    ctx.currentTime = 13
    rerender(<Harness rate={0.5} />)
    expect(latest().clock.sample()).toEqual({ songMs: 9000, ctxTime: 13, rate: 0.5, playing: true })
  })

  it('on the Free plan asks to upgrade instead of following the song', async () => {
    render(<Harness entitlements={FREE} />)
    await openMore()
    await userEvent.click(screen.getByRole('radio', { name: /Theo bài/ }))
    expect(calls.locked).toHaveBeenCalledWith('songSync')
    expect(screen.getByRole('radio', { name: 'Tự đặt' })).toBeChecked()
  })
})

describe('following the rhythm map', () => {
  const beats = Array.from({ length: 11 }, (_, i) => i * 500)
  const changing = gridFor(
    {
      ...meta,
      duration_ms: 5500,
      rhythm: {
        status: 'detected',
        beats_ms: beats,
        downbeat_activation: beats.map(() => 0.5),
        downbeats_ms: [0, 2000, 3500],
        segments: [
          { start_bar: 0, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4, tempo_bpm: 120, accents: [0] },
          { start_bar: 1, time_signature: { numerator: 3, denominator: 4 }, beats_per_bar: 3, tempo_bpm: 120, accents: [0] },
          { start_bar: 2, time_signature: { numerator: 4, denominator: 4 }, beats_per_bar: 4, tempo_bpm: 120, accents: [0] },
        ],
        meter_confidence: 0.9,
        alternative: null,
        detector: 'test',
      },
    },
    [],
  )
  const unknownGrid = gridFor(
    {
      ...meta,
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
    },
    [],
  )

  it('count-in uses the meter of the starting bar', async () => {
    transport.pos = 2500 // inside the 3/4 bar
    render(<Harness grid={changing} songSync />)
    fireEvent.click(screen.getByRole('button', { name: /Đếm nhịp vào bài/ }))
    vi.useFakeTimers()
    fireEvent.click(screen.getByRole('button', { name: 'go' }))
    await act(async () => {})
    const clicks = vi.mocked(scheduleClick).mock.calls
    expect(clicks).toHaveLength(3)
    expect(clicks.map(([, when]) => Number((when - clicks[0][1]).toFixed(3)))).toEqual([0, 0.5, 1])
  })

  it('song mode shows the meter of the bar being played, and changes it only when a bar changes it', async () => {
    transport.pos = 0
    render(<Harness grid={changing} songSync />)
    const meterSelect = screen.getByRole('combobox', { name: 'Loại nhịp' })
    expect(meterSelect).toHaveValue('4/4')
    await enable()
    const onBeat = latest().opts.onBeat!
    const before = commits
    act(() => onBeat({ ms: 1000, accent: false, pulse: 2, pulses: 4, accents: [0] }))
    expect(commits).toBe(before) // not a downbeat: nothing to re-render
    act(() => onBeat({ ms: 2000, accent: true, pulse: 0, pulses: 3, accents: [0] }))
    expect(meterSelect).toHaveValue('3/4')
    const after = commits
    act(() => onBeat({ ms: 3500, accent: true, pulse: 0, pulses: 4, accents: [0] }))
    expect(meterSelect).toHaveValue('4/4')
    act(() => onBeat({ ms: 5500, accent: true, pulse: 0, pulses: 4, accents: [0] }))
    expect(commits).toBe(after + 1) // a second 4/4 bar re-renders nothing
  })

  it('song sync is unavailable while rhythm is unknown', async () => {
    render(<Harness grid={unknownGrid} songSync />)
    await openMore()
    const song = screen.getByRole('radio', { name: /Theo bài/ })
    expect(song).toBeDisabled()
    expect(song).toHaveAttribute('title', expect.stringMatching(/Chưa biết nhịp/))
    expect(screen.getByRole('radio', { name: 'Tự đặt' })).toBeChecked()
    await enable() // the manual metronome still works
    expect(latest().source.beatsBetween(0, 1100).map((b) => b.ms)).toEqual([0, 500, 1000])
  })
})

describe('aligning the clicks by ear', () => {
  // fireEvent: a dozen userEvent clicks per test is slow enough to time out when the suite runs in parallel
  const later = async () => void fireEvent.click(screen.getByRole('button', { name: 'Gõ muộn hơn' }))
  const earlier = async () => void fireEvent.click(screen.getByRole('button', { name: 'Gõ sớm hơn' }))
  const shown = () => screen.getByRole('status', { name: 'Căn chỉnh nhịp (ms)' })

  it('delays the clicks by the chosen milliseconds, in song sync', async () => {
    render(<Harness songSync />)
    await enable()
    await openMore()
    transport.state = 'playing'
    transport.pos = 9000
    for (let i = 0; i < 12; i++) await later() // 12 × 5 ms
    expect(shown()).toHaveTextContent('+60 ms')
    expect(latest().clock.sample().songMs).toBe(8940) // the beat at 9000 now sounds 60 ms later
    expect(latest().reset).toHaveBeenCalled() // clicks already queued were for the old alignment
  })

  it('advances them for a negative value, and follows the speed', async () => {
    render(<Harness songSync rate={0.5} />)
    await enable()
    await openMore()
    transport.state = 'playing'
    transport.pos = 9000
    for (let i = 0; i < 8; i++) await earlier()
    expect(shown()).toHaveTextContent('-40 ms')
    expect(latest().clock.sample().songMs).toBe(9020) // 40 ms of real time is 20 ms of song at half speed
  })

  it('also moves the manual metronome', async () => {
    render(<Harness />)
    await enable()
    await openMore()
    transport.state = 'playing'
    transport.pos = 4321
    for (let i = 0; i < 20; i++) await later()
    latest().clock.sample()
    transport.pos = 5321
    expect(latest().clock.sample().songMs).toBe(900)
  })

  it('is remembered on this device and can be put back to zero', async () => {
    const first = render(<Harness />)
    await openMore()
    for (let i = 0; i < 16; i++) await later()
    expect(localStorage.getItem('chordsense.metronomeOffsetMs')).toBe('80')
    first.unmount()
    render(<Harness />)
    expect(shown()).toHaveTextContent('+80 ms')
    await userEvent.click(screen.getByRole('button', { name: 'Đặt lại căn chỉnh' }))
    expect(shown()).toHaveTextContent(/^0 ms$/)
  })

  it('stops at ±250 ms', async () => {
    localStorage.setItem('chordsense.metronomeOffsetMs', '250')
    render(<Harness />)
    await openMore()
    await later()
    expect(shown()).toHaveTextContent('+250 ms')
  })
})

describe('keeping in step', () => {
  it('forgets its schedule when the speed changes', async () => {
    const { rerender } = render(<Harness />)
    await enable()
    const scheduler = latest()
    rerender(<Harness rate={0.75} />)
    expect(scheduler.reset).toHaveBeenCalled()
  })

  it('forgets its schedule on a seek and on a loop wrap', async () => {
    render(<Harness />)
    await enable()
    const scheduler = latest()
    act(() => controller.seek(8000))
    expect(scheduler.reset).toHaveBeenCalledTimes(1)
    controller.loop.setFromBars(grid, 2, 3)
    act(() => {
      controller.frame(grid.barEndMs(3) - 10)
      controller.frame(grid.barEndMs(3) + 10)
    })
    expect(scheduler.reset.mock.calls.length).toBeGreaterThanOrEqual(2)
    controller.loop.clear()
  })

  it('stops when switched off and when the page is left', async () => {
    const { unmount } = render(<Harness />)
    await enable()
    const scheduler = latest()
    await enable()
    expect(scheduler.stop).toHaveBeenCalledTimes(1)
    await enable()
    const second = latest()
    unmount()
    expect(second.stop).toHaveBeenCalled()
  })
})

describe('tempo', () => {
  const typeBpm = async (text: string) => {
    await userEvent.clear(bpm())
    await userEvent.type(bpm(), text)
    await userEvent.tab()
  }

  it.each([
    ['10', '30'],
    ['999', '280'],
    ['90', '90'],
    ['abc', '120'],
  ])('turns %s into %s', async (typed, shown) => {
    render(<Harness />)
    await typeBpm(typed)
    expect(bpm()).toHaveValue(shown)
  })

  it('bpm plus minus shift wheel drag and typing', async () => {
    render(<Harness />)
    const up = screen.getByRole('button', { name: 'Tăng BPM' })
    const down = screen.getByRole('button', { name: 'Giảm BPM' })
    fireEvent.click(up)
    expect(bpm()).toHaveValue('121')
    fireEvent.click(up, { shiftKey: true })
    expect(bpm()).toHaveValue('121.1')
    fireEvent.click(down, { shiftKey: true })
    fireEvent.click(down)
    expect(bpm()).toHaveValue('120')
    fireEvent.wheel(bpm(), { deltaY: -100 })
    expect(bpm()).toHaveValue('121')
    fireEvent.wheel(bpm(), { deltaY: 100, shiftKey: true })
    expect(bpm()).toHaveValue('120.9')
    const handle = screen.getByLabelText('Kéo lên xuống để đổi BPM')
    fireEvent.pointerDown(handle, { clientY: 200, pointerId: 1 })
    fireEvent.pointerMove(handle, { clientY: 180, pointerId: 1 }) // 20 px up = +5
    expect(bpm()).toHaveValue('125.9')
    fireEvent.pointerMove(handle, { clientY: 212, pointerId: 1 }) // 12 px below the start = -3
    expect(bpm()).toHaveValue('117.9')
    fireEvent.pointerUp(handle, { clientY: 212, pointerId: 1 })
    fireEvent.pointerMove(handle, { clientY: 100, pointerId: 1 }) // not dragging any more
    expect(bpm()).toHaveValue('117.9')
    await typeBpm('96,5')
    expect(bpm()).toHaveValue('96.5')
  })

  it('tap sets bpm', async () => {
    render(<Harness />)
    const now = vi.spyOn(performance, 'now')
    const tap = screen.getByRole('button', { name: 'Tap' })
    for (const t of [1000, 1500, 2000]) {
      now.mockReturnValue(t)
      fireEvent.click(tap)
    }
    expect(bpm()).toHaveValue('120')
  })

  it('rebuilds the clicks when the tempo changes while running', async () => {
    render(<Harness />)
    await enable()
    await typeBpm('60')
    expect(latest().source.beatsBetween(0, 1100).map((b) => b.ms)).toEqual([0, 1000])
  })

  it('in song mode shows the song tempo, read-only, and explains why', async () => {
    render(<Harness songSync />)
    expect(bpm()).toHaveValue('120')
    expect(bpm()).toHaveAttribute('readonly')
    expect(bpm()).toHaveAttribute('title', expect.stringMatching(/Tempo lấy theo bài/))
    expect(screen.getByRole('button', { name: 'Tăng BPM' })).toBeDisabled()
    fireEvent.wheel(bpm(), { deltaY: -100 })
    expect(bpm()).toHaveValue('120')
  })

  it('×2 and ÷2 save the tempo scale as a rhythm edit in song mode', async () => {
    const update = vi.fn<RhythmControl['update']>()
    render(<Harness songSync rhythm={{ update }} />)
    await userEvent.click(screen.getByRole('button', { name: 'Tempo gấp đôi' }))
    expect(update.mock.calls[0][0](EMPTY_EDITS).tempo_scale).toBe(2)
    expect(update.mock.calls[0][0]({ ...EMPTY_EDITS, tempo_scale: 2 }).tempo_scale).toBe(2)
    await userEvent.click(screen.getByRole('button', { name: 'Tempo giảm nửa' }))
    expect(update.mock.calls[1][0]({ ...EMPTY_EDITS, tempo_scale: 2 }).tempo_scale).toBe(1)
    expect(update.mock.calls[1][0](EMPTY_EDITS).tempo_scale).toBe(0.5)
  })

  it('×2 and ÷2 wait for rhythm edits to be available', () => {
    render(<Harness songSync />)
    expect(screen.getByRole('button', { name: 'Tempo gấp đôi' })).toBeDisabled()
  })
})

describe('meter', () => {
  const meter = () => screen.getByRole('combobox', { name: 'Loại nhịp' })

  it('offers the common meters', () => {
    render(<Harness />)
    const options = within(meter()).getAllByRole('option').map((o) => o.textContent)
    expect(options).toEqual(['2/4', '3/4', '4/4', '5/4', '6/8', '7/8', '12/8'])
    expect(meter()).toHaveValue('4/4')
  })

  it('meter select in manual mode changes only the click', async () => {
    const update = vi.fn<RhythmControl['update']>()
    render(<Harness rhythm={{ update }} />)
    await enable()
    await userEvent.selectOptions(meter(), '3/4')
    expect(latest().source.beatsBetween(0, 3000).map((b) => b.accent)).toEqual([true, false, false, true, false, false])
    expect(update).not.toHaveBeenCalled()
    expect(screen.getByTestId('beat-lights').children).toHaveLength(3)
  })

  it('meter select in song mode saves a rhythm edit', async () => {
    const update = vi.fn<RhythmControl['update']>()
    render(<Harness songSync rhythm={{ update }} />)
    await enable()
    const running = latest()
    await userEvent.selectOptions(meter(), '6/8')
    expect(update).toHaveBeenCalledTimes(1)
    expect(update.mock.calls[0][0](EMPTY_EDITS)).toEqual({ ...EMPTY_EDITS, meter: { numerator: 6, denominator: 8 } })
    expect(latest()).toBe(running) // the click keeps following the song until the edit lands
  })

  it('in song mode waits for rhythm edits to be available', () => {
    render(<Harness songSync />)
    expect(meter()).toBeDisabled()
    expect(meter()).toHaveAttribute('title', expect.stringMatching(/sửa được/))
  })
})

describe('sound', () => {
  it('passes the timbre and the volume to the running scheduler', async () => {
    render(<Harness />)
    await enable()
    await openMore()
    const scheduler = latest()
    const timbre = screen.getByRole('group', { name: 'Âm sắc' })
    expect(within(timbre).getByRole('button', { name: 'Gỗ' })).toHaveAttribute('aria-pressed', 'true')
    await userEvent.click(within(timbre).getByRole('button', { name: 'Beep' }))
    expect(scheduler.setTimbre).toHaveBeenLastCalledWith('beep')
    await userEvent.click(within(timbre).getByRole('button', { name: 'Hi-hat' }))
    expect(scheduler.setTimbre).toHaveBeenLastCalledWith('hihat')
    fireEvent.change(screen.getByRole('slider', { name: 'Âm lượng' }), { target: { value: '0.3' } })
    expect(scheduler.setVolume).toHaveBeenLastCalledWith(0.3)
  })
})

describe('count-in', () => {
  const countIn = () => screen.getByRole('button', { name: /Đếm nhịp vào bài/ })

  it('is off by default: playing starts at once', async () => {
    render(<Harness />)
    expect(countIn()).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(screen.getByRole('button', { name: 'go' }))
    expect(scheduleClick).not.toHaveBeenCalled()
    expect(transport.play).toHaveBeenCalledTimes(1)
  })

  it('plays one bar of clicks, the first accented, then starts the song', async () => {
    render(<Harness />)
    fireEvent.click(countIn())
    expect(countIn()).toHaveAttribute('aria-pressed', 'true')
    vi.useFakeTimers()
    fireEvent.click(screen.getByRole('button', { name: 'go' }))
    await act(async () => {})
    const clicks = vi.mocked(scheduleClick).mock.calls
    expect(clicks).toHaveLength(4)
    expect(clicks.map(([, when]) => Number((when - clicks[0][1]).toFixed(3)))).toEqual([0, 0.5, 1, 1.5])
    expect(clicks.map(([, , opts]) => opts.accent)).toEqual([true, false, false, false])
    expect(transport.play).not.toHaveBeenCalled()
    await act(async () => {
      vi.advanceTimersByTime(1900)
    })
    expect(transport.play).not.toHaveBeenCalled()
    await act(async () => {
      vi.advanceTimersByTime(300)
    })
    expect(transport.play).toHaveBeenCalledTimes(1)
  })

  it('counts in the chosen meter, with its accents', async () => {
    render(<Harness />)
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Loại nhịp' }), '6/8')
    fireEvent.click(countIn())
    vi.useFakeTimers()
    fireEvent.click(screen.getByRole('button', { name: 'go' }))
    await act(async () => {})
    const clicks = vi.mocked(scheduleClick).mock.calls
    expect(clicks.map(([, , opts]) => opts.accent)).toEqual([true, false, false, true, false, false])
  })

  it('is not played if the page is left first', async () => {
    const { unmount } = render(<Harness />)
    fireEvent.click(countIn())
    vi.useFakeTimers()
    fireEvent.click(screen.getByRole('button', { name: 'go' }))
    await act(async () => {})
    unmount()
    await act(async () => {
      vi.advanceTimersByTime(5000)
    })
    expect(transport.play).not.toHaveBeenCalled()
  })

  it('on the Free plan asks to upgrade', async () => {
    render(<Harness entitlements={FREE} />)
    expect(countIn()).toHaveTextContent('Pro')
    fireEvent.click(countIn())
    expect(calls.locked).toHaveBeenCalledWith('countIn')
    expect(countIn()).toHaveAttribute('aria-pressed', 'false')
  })
})
