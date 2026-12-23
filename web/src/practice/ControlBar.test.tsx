import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Profiler } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { AnalysisMetadata } from '../api/types'
import { gridFor, type Grid } from '../grid/grid'
import { I18nProvider } from '../i18n/I18nProvider'
import type { BeatSource } from '../metronome/beats'
import { scheduleClick } from '../metronome/click'
import type { PlaybackClock, SchedulerOptions } from '../metronome/scheduler'
import type { Rate, Transport } from '../transport/types'
import { resetAudioContext } from './audio'
import { BeatLights } from './BeatLights'
import { ControlBar } from './ControlBar'
import { PracticeController } from './controller'
import type { Entitlements, Feature } from './entitlements'
import { useChordMode } from './useChordMode'
import { useHarmonyView } from './useHarmonyView'
import { meterName } from './meters'
import type { LoopRegion } from './useLoopRegion'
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
  structure: 'unavailable',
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

interface HarnessProps {
  grid?: Grid
  rate?: Rate
  songSync?: boolean
  playing?: boolean
  canPlay?: boolean
  noTransport?: boolean
  loop?: Partial<LoopRegion>
  entitlements?: Entitlements
  pianoOpen?: boolean
  volume?: number
  speedLocked?: boolean
  withVolume?: boolean
}

const calls = {
  toggle: vi.fn(),
  rate: vi.fn(),
  volume: vi.fn(),
  restart: vi.fn(),
  step: vi.fn(),
  piano: vi.fn(),
  loopToggle: vi.fn(),
  loopSet: vi.fn(),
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
  const loop: LoopRegion = { range: null, enabled: false, setRange: calls.loopSet, toggle: calls.loopToggle, clear: vi.fn(), ...p.loop }
  const shown = metronome.mode === 'song' ? metronome.songMeter : metronome.meter
  return (
    <I18nProvider>
      <Profiler id="bar" onRender={() => (commits += 1)}>
        <ControlBar
          transport={p.noTransport ? null : (transport as unknown as Transport)}
          playing={p.playing ?? false}
          canPlay={p.canPlay ?? true}
          rate={p.rate ?? 1}
          onToggle={calls.toggle}
          onRate={calls.rate}
          onRestart={calls.restart}
          onStep={calls.step}
          volume={p.volume ?? 1}
          onVolume={p.withVolume ? calls.volume : undefined}
          speedLocked={p.speedLocked ?? false}
          loop={loop}
          chordMode={mode}
          onChordMode={setMode}
          harmony={harmony}
          metronome={metronome}
          entitlements={p.entitlements ?? ALL}
          onLocked={calls.locked}
          display={<BeatLights pulses={shown.numerator} accents={[0]} label="Đèn phách" handle={metronome.lightsRef} />}
          pianoOpen={p.pianoOpen ?? false}
          onPiano={calls.piano}
        />
      </Profiler>
      <output data-testid="mode">{mode}</output>
      <output data-testid="song-meter">{meterName(metronome.songMeter)}</output>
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
const openMore = () => userEvent.click(screen.getByRole('button', { name: 'Cài đặt metronome' }))
const openChords = () => userEvent.click(screen.getByRole('button', { name: 'Hiển thị hợp âm' }))
const openSpeed = () => userEvent.click(screen.getByRole('button', { name: 'Tốc độ' }))
const bpm = () => screen.getByRole('textbox', { name: 'BPM' })

// --- layout -------------------------------------------------------------------------

describe('layout', () => {
  it('one row of icon buttons, each with a label, in the system colours', () => {
    render(<Harness withVolume />)
    const row = screen.getByTestId('control-row-1')
    for (const button of within(row).getAllByRole('button')) expect(button).toHaveAccessibleName()
    expect(row.innerHTML).not.toMatch(/teal-/)
    expect(row.querySelectorAll('svg.lucide').length).toBeGreaterThanOrEqual(8)
  })

  it('settings live in popovers, not on the bar', () => {
    render(<Harness />)
    expect(screen.queryByRole('button', { name: 'Cơ bản' })).not.toBeInTheDocument()
    expect(screen.queryByRole('radio', { name: 'Tự đặt' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '0.75×' })).not.toBeInTheDocument()
  })

  it('piano button reports open/closed', async () => {
    const { rerender } = render(<Harness />)
    const piano = screen.getByRole('button', { name: 'Khung piano' })
    expect(piano).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(piano)
    expect(calls.piano).toHaveBeenCalledTimes(1)
    rerender(<Harness pianoOpen />)
    expect(screen.getByRole('button', { name: 'Khung piano' })).toHaveAttribute('aria-pressed', 'true')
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

  it('step buttons move one bar', async () => {
    render(<Harness />)
    await userEvent.click(screen.getByRole('button', { name: 'Lùi một ô' }))
    await userEvent.click(screen.getByRole('button', { name: 'Tới một ô' }))
    expect(calls.step.mock.calls).toEqual([[-1], [1]])
  })
})

describe('speed', () => {
  it('lists 0.5×, 0.75× and 1× with the current one pressed', async () => {
    render(<Harness rate={0.75} />)
    expect(screen.getByRole('button', { name: 'Tốc độ' })).toHaveTextContent('0.75×')
    await openSpeed()
    expect(screen.getByRole('button', { name: '0.75×' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: '1×' })).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(screen.getByRole('button', { name: '0.5×' }))
    expect(calls.rate).toHaveBeenCalledWith(0.5)
  })

  it('is switched off, with the reason, for a source that cannot change speed', async () => {
    transport.capabilities.rate = false
    render(<Harness />)
    await openSpeed()
    for (const name of ['0.5×', '0.75×', '1×']) expect(screen.getByRole('button', { name })).toBeDisabled()
    expect(screen.getByText(/không hỗ trợ đổi tốc độ/i)).toBeInTheDocument()
  })

  it('marks the slower speeds as Pro on the Free plan', async () => {
    render(<Harness speedLocked />)
    await openSpeed()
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

// --- loop ---------------------------------------------------------------------------

describe('loop', () => {
  it('loop button toggles the region and shows its bars', async () => {
    transport.pos = 7000
    const { rerender } = render(<Harness />)
    const button = screen.getByRole('button', { name: 'Vòng lặp' })
    expect(button).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(button)
    expect(calls.loopToggle).toHaveBeenCalledWith(7000)
    rerender(<Harness loop={{ range: { from: 8, to: 16 }, enabled: true }} />)
    expect(screen.getByRole('button', { name: 'Vòng lặp' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('ô 9–17')).toBeInTheDocument()
  })

  it('keeps showing the range, dimmed, while the loop is off', () => {
    render(<Harness loop={{ range: { from: 8, to: 16 }, enabled: false }} />)
    expect(screen.getByText('ô 9–17')).toHaveClass('text-slate-500')
  })

  it('explains how to choose a loop when there is none', () => {
    render(<Harness />)
    expect(screen.getByRole('button', { name: 'Vòng lặp' })).toHaveAttribute('title', expect.stringMatching(/kéo/i))
  })
})

// --- chord display (was ChordModeToggle, HarmonyToggle) --------------------------------

describe('chord mode', async () => {
  it('starts on Precise and marks the active choice', async () => {
    render(<Harness />)
    await openChords()
    expect(screen.getByTestId('mode')).toHaveTextContent('precise')
    expect(screen.getByRole('button', { name: 'Chi tiết' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Cơ bản' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('switches on click and remembers the choice after a reload', async () => {
    const first = render(<Harness />)
    await openChords()
    await userEvent.click(screen.getByRole('button', { name: 'Cơ bản' }))
    expect(screen.getByTestId('mode')).toHaveTextContent('basic')
    expect(localStorage.getItem('chordsense.chordMode')).toBe('basic')
    first.unmount()
    render(<Harness />)
    await openChords()
    expect(screen.getByTestId('mode')).toHaveTextContent('basic')
  })

  it('ignores a stored value it does not know', async () => {
    localStorage.setItem('chordsense.chordMode', 'jazz')
    render(<Harness />)
    await openChords()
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
    await openChords()
    await userEvent.click(screen.getByRole('button', { name: 'Cơ bản' }))
    expect(screen.getByTestId('mode')).toHaveTextContent('basic')
  })
})

describe('harmony view', async () => {
  it('starts on pop with the harmony line off', async () => {
    render(<Harness />)
    await openChords()
    expect(screen.getByTestId('harmony')).toHaveTextContent('pop/false')
    expect(screen.getByRole('button', { name: 'Pop' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Hòa âm' })).toHaveAttribute('aria-pressed', 'false')
  })

  it('remembers both choices after a reload', async () => {
    const first = render(<Harness />)
    await openChords()
    await userEvent.click(screen.getByRole('button', { name: 'Jazz' }))
    await userEvent.click(screen.getByRole('button', { name: 'Hòa âm' }))
    first.unmount()
    render(<Harness />)
    await openChords()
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
    await openChords()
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

  it("manual mode counts from the song's bar line, so beat 1 is the bar the song is in", async () => {
    render(<Harness />)
    await enable()
    transport.state = 'playing'
    transport.pos = 4321 // inside the bar that starts at 2500 ms
    expect(latest().clock.sample()).toMatchObject({ songMs: 1821, rate: 1, playing: true })
    transport.pos = 4921
    expect(latest().clock.sample().songMs).toBe(2421)
  })

  it('manual mode counts again from the bar the person jumps to', async () => {
    render(<Harness />)
    await enable()
    transport.state = 'playing'
    transport.pos = 4321
    latest().clock.sample()
    act(() => controller.seek(20_000))
    transport.pos = 20_000 // inside the bar that starts at 18 500 ms
    expect(latest().clock.sample().songMs).toBe(1500)
    transport.pos = 20_750
    expect(latest().clock.sample().songMs).toBe(2250)
    expect(latest().reset).toHaveBeenCalled()
  })

  it('manual mode counts again after a pause, from the bar where the song resumes', async () => {
    render(<Harness />)
    await enable()
    transport.state = 'playing'
    transport.pos = 1000
    latest().clock.sample()
    transport.state = 'paused'
    latest().clock.sample()
    transport.pos = 7000 // inside the bar that starts at 6500 ms
    transport.state = 'playing'
    expect(latest().clock.sample().songMs).toBe(500)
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
    await openMore()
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
    const meterSelect = screen.getByTestId('song-meter')
    expect(meterSelect).toHaveTextContent('4/4')
    await enable()
    const onBeat = latest().opts.onBeat!
    const before = commits
    act(() => onBeat({ ms: 1000, accent: false, pulse: 2, pulses: 4, accents: [0] }))
    expect(commits).toBe(before) // not a downbeat: nothing to re-render
    act(() => onBeat({ ms: 2000, accent: true, pulse: 0, pulses: 3, accents: [0] }))
    expect(meterSelect).toHaveTextContent('3/4')
    const after = commits
    act(() => onBeat({ ms: 3500, accent: true, pulse: 0, pulses: 4, accents: [0] }))
    expect(meterSelect).toHaveTextContent('4/4')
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
    transport.pos = 5321 // 2821 ms into the count from the bar line at 2500 ms, less the 100 ms
    expect(latest().clock.sample().songMs).toBe(2721)
  })

  it('is remembered on this device and can be put back to zero', async () => {
    const first = render(<Harness />)
    await openMore()
    for (let i = 0; i < 16; i++) await later()
    expect(localStorage.getItem('chordsense.metronomeOffsetMs')).toBe('80')
    first.unmount()
    render(<Harness />)
    await openMore()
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

  it('bpm arrow keys, wheel, drag and typing', async () => {
    render(<Harness />)
    fireEvent.keyDown(bpm(), { key: 'ArrowUp' })
    expect(bpm()).toHaveValue('121')
    fireEvent.keyDown(bpm(), { key: 'ArrowUp', shiftKey: true })
    expect(bpm()).toHaveValue('121.1')
    fireEvent.keyDown(bpm(), { key: 'ArrowDown', shiftKey: true })
    fireEvent.keyDown(bpm(), { key: 'ArrowDown' })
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

  it('has no − / + buttons on the bar', () => {
    render(<Harness />)
    expect(screen.queryByRole('button', { name: 'Tăng BPM' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Giảm BPM' })).not.toBeInTheDocument()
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
    fireEvent.wheel(bpm(), { deltaY: -100 })
    fireEvent.keyDown(bpm(), { key: 'ArrowUp' })
    expect(bpm()).toHaveValue('120')
  })

})

describe('meter', () => {
  const meter = () => screen.getByRole('combobox', { name: 'Loại nhịp' })

  it('offers the common meters in the metronome settings', async () => {
    render(<Harness />)
    await openMore()
    const options = within(meter()).getAllByRole('option').map((o) => o.textContent)
    expect(options).toEqual(['2/4', '3/4', '4/4', '5/4', '6/8', '7/8', '12/8'])
    expect(meter()).toHaveValue('4/4')
  })

  it('meter select in manual mode changes only the click', async () => {
    render(<Harness />)
    await enable()
    await openMore()
    await userEvent.selectOptions(meter(), '3/4')
    expect(latest().source.beatsBetween(0, 3000).map((b) => b.accent)).toEqual([true, false, false, true, false, false])
    expect(screen.getByTestId('beat-lights').children).toHaveLength(3)
  })

  it('in song mode the meter is the song\'s: the settings have no meter select', async () => {
    render(<Harness songSync />)
    await openMore()
    expect(screen.queryByRole('combobox', { name: 'Loại nhịp' })).not.toBeInTheDocument()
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
    await openMore()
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
