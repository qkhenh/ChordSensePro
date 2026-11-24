import { useCallback, useEffect, useRef, useState } from 'react'
import type { TimeSignature } from '../api/types'
import type { Grid } from '../grid/grid'
import { clampBpm, manualBeats, songBeats, subdivided, type Beat, type Subdivision } from '../metronome/beats'
import { scheduleClick, type Timbre } from '../metronome/click'
import { MetronomeScheduler, type PlaybackClock } from '../metronome/scheduler'
import { TapTempo } from '../metronome/tap'
import { defaultAccents, feltBeatsPerBar } from '../rhythm/map'
import type { Rate, Transport } from '../transport/types'
import { ensureAudioContext } from './audio'
import type { PracticeController } from './controller'

export type MetronomeMode = 'manual' | 'song'

const OFFSET_KEY = 'chordsense.metronomeOffsetMs'
export const MAX_OFFSET_MS = 250

function readOffset(): number {
  try {
    const stored = Number(localStorage.getItem(OFFSET_KEY))
    return Number.isFinite(stored) ? Math.min(Math.max(Math.round(stored), -MAX_OFFSET_MS), MAX_OFFSET_MS) : 0
  } catch {
    return 0 // storage blocked: the alignment just will not survive a reload
  }
}

export interface MetronomeOptions {
  transport: Transport | null
  grid: Grid
  controller: PracticeController | null
  rate: Rate
  /** The person may use Song Sync, so it is where the metronome starts. */
  songSync?: boolean
}

/** Meter and tempo of one bar of the song. */
interface BarInfo {
  meter: TimeSignature
  tempoBpm: number
}

// Where Manual mode starts when the song gives nothing to start from (its rhythm is unknown):
// the person's own metronome, never shown as the song's rhythm.
const MANUAL_START: BarInfo = { meter: { numerator: 4, denominator: 4 }, tempoBpm: 120 }

/** The bar at `ms` (the first bar before it); null for a free cell or a song with no bars. */
function barInfo(grid: Grid, ms: number): BarInfo | null {
  const bar = grid.bars[Math.max(grid.barAtMs(ms), 0)]
  if (!bar || bar.free || !bar.meter || bar.tempoBpm === null) return null
  return { meter: bar.meter, tempoBpm: bar.tempoBpm }
}

const sameBar = (a: BarInfo | null, b: BarInfo | null) =>
  a === b ||
  (a !== null &&
    b !== null &&
    a.meter.numerator === b.meter.numerator &&
    a.meter.denominator === b.meter.denominator &&
    Math.round(a.tempoBpm * 10) === Math.round(b.tempoBpm * 10))

/** Lights one pulse of the bar being clicked; written to the DOM, never through React state. */
export interface BeatLightsHandle {
  light(beat: Pick<Beat, 'pulse' | 'pulses' | 'accents'>): void
}

const COUNT_IN_LEAD_S = 0.05 // so the first click is not scheduled in the past
// Starting to play within this of where a jump landed keeps that landing as beat 1.
const RESTART_TOLERANCE_MS = 100

export function useMetronome({ transport, grid, controller, rate, songSync = false }: MetronomeOptions) {
  const songAvailable = grid.rhythm !== 'unknown' && grid.bars.length > 0
  const [enabled, setEnabledState] = useState(false)
  const [chosenMode, setMode] = useState<MetronomeMode>(songSync ? 'song' : 'manual')
  // Song Sync needs a known rhythm: a song whose rhythm is unknown has no bars to click.
  const mode: MetronomeMode = songAvailable ? chosenMode : 'manual'
  const initialBar = barInfo(grid, 0) ?? MANUAL_START
  const defaultBpm = Math.round(clampBpm(initialBar.tempoBpm))
  const defaultMeterNum = initialBar.meter.numerator
  const defaultMeterDen = initialBar.meter.denominator
  const [bpm, setBpmState] = useState(() => defaultBpm)
  const [meter, setMeterState] = useState<TimeSignature>(() => initialBar.meter)
  /** Meter and tempo of the bar being played, for the control bar in song mode. */
  const [songBar, setSongBarState] = useState<BarInfo | null>(() => barInfo(grid, 0))
  const gridRef = useRef(grid)
  // Where Manual mode's beat 1 goes when the song (re)starts at `posMs`: the bar line of the song
  // at or before it (bar 1 during the lead-in), so the person's own tempo still counts the
  // song's bars and its pickup. A song with no bars counts from where it starts.
  const manualOrigin = useCallback((posMs: number) => {
    const g = gridRef.current
    if (g.bars.length === 0) return posMs
    return g.bars[Math.max(g.barAtMs(posMs), 0)].startMs
  }, [])
  const setSongBarAt = useCallback((ms: number) => {
    const next = barInfo(gridRef.current, ms)
    setSongBarState((prev) => (sameBar(prev, next) ? prev : next)) // no render while it stays the same
  }, [])
  const lightsRef = useRef<BeatLightsHandle | null>(null)
  const [timbre, setTimbre] = useState<Timbre>('woodblock')
  const [volume, setVolume] = useState(0.8)
  const [countInOn, setCountInOn] = useState(false)
  const [subdivision, setSubdivision] = useState<Subdivision>(1)
  // Milliseconds the clicks are held back (negative: brought forward) to match what this person
  // hears; the speakers, headphones and browser each add their own delay to the song.
  const [offsetMs, setOffsetState] = useState(readOffset)
  const offsetRef = useRef(offsetMs)

  const schedulerRef = useRef<MetronomeScheduler | null>(null)
  const rateRef = useRef(rate)
  const tap = useRef(new TapTempo())
  const sound = useRef({ timbre, volume })
  /** Where Manual mode's beat 1 is: the song position it last (re)started from. */
  const origin = useRef<number | null>(null)
  const countIn = useRef<{ timer: ReturnType<typeof setTimeout>; done: (go: boolean) => void } | null>(null)

  // A new grid (after a redetect or a halve/double) resets the tempo and meter: adjusted during
  // render, which React applies before painting, instead of in an effect.
  const defaultsKey = `${defaultBpm}|${defaultMeterNum}/${defaultMeterDen}`
  const [seenDefaults, setSeenDefaults] = useState(defaultsKey)
  if (seenDefaults !== defaultsKey) {
    setSeenDefaults(defaultsKey)
    setBpmState(defaultBpm)
    setMeterState({ numerator: defaultMeterNum, denominator: defaultMeterDen })
  }

  useEffect(() => {
    gridRef.current = grid
    setSongBarAt(transport?.currentTimeMs() ?? 0)
  }, [grid, transport, setSongBarAt])

  useEffect(() => {
    rateRef.current = rate
    schedulerRef.current?.reset() // a new speed moves every upcoming beat
  }, [rate])

  useEffect(() => {
    offsetRef.current = offsetMs
    schedulerRef.current?.reset() // clicks already queued were for the old alignment
  }, [offsetMs])

  useEffect(() => {
    sound.current = { timbre, volume }
    schedulerRef.current?.setTimbre(timbre)
    schedulerRef.current?.setVolume(volume)
  }, [timbre, volume])

  // Anything that moves the playhead other than playing makes the queued clicks wrong.
  useEffect(
    () =>
      controller?.onJump((positionMs) => {
        origin.current = manualOrigin(positionMs) // Manual mode counts "1" from the bar the person went to
        schedulerRef.current?.reset()
        setSongBarAt(positionMs)
      }),
    [controller, manualOrigin, setSongBarAt],
  )

  useEffect(() => {
    if (!enabled) return
    const ctx = ensureAudioContext()
    if (!ctx) return
    let clock: PlaybackClock
    if (mode === 'song' && transport) {
      clock = {
        sample: () => ({
          songMs: transport.currentTimeMs() - offsetRef.current * rateRef.current,
          ctxTime: ctx.currentTime,
          rate: rateRef.current,
          playing: transport.state === 'playing',
        }),
      }
    } else if (transport) {
      // Manual tempo, but still the song's metronome: silent while it is not playing, and
      // beat 1 is where the song starts (or restarts after a pause or a jump).
      let wasPlaying = false
      origin.current = null
      clock = {
        sample: () => {
          const playing = transport.state === 'playing'
          const position = transport.currentTimeMs()
          const targetOrigin = manualOrigin(position)
          if (origin.current === null || (playing && !wasPlaying && Math.abs(targetOrigin - origin.current) > RESTART_TOLERANCE_MS)) {
            origin.current = targetOrigin
          }
          wasPlaying = playing
          return {
            songMs: position - origin.current - offsetRef.current * rateRef.current,
            ctxTime: ctx.currentTime,
            rate: rateRef.current,
            playing,
          }
        },
      }
    } else {
      const start = ctx.currentTime
      clock = {
        sample: () => ({ songMs: (ctx.currentTime - start) * 1000, ctxTime: ctx.currentTime, rate: 1, playing: true }),
      }
    }
    const source = subdivided(mode === 'song' ? songBeats(grid) : manualBeats(bpm, meter), subdivision)
    const scheduler = new MetronomeScheduler(ctx, source, clock, {
      ...sound.current,
      onBeat: (beat) => {
        lightsRef.current?.light(beat)
        if (mode === 'song' && beat.pulse === 0) setSongBarAt(beat.ms)
      },
    })
    schedulerRef.current = scheduler
    scheduler.start()
    return () => {
      scheduler.stop()
      if (schedulerRef.current === scheduler) schedulerRef.current = null
    }
  }, [enabled, mode, bpm, meter, subdivision, grid, transport, setSongBarAt, manualOrigin])

  // Leaving the page cancels a count-in that is still running.
  useEffect(
    () => () => {
      const pending = countIn.current
      if (pending) {
        clearTimeout(pending.timer)
        pending.done(false)
      }
    },
    [],
  )

  /** Needs a user gesture: the audio context is created and resumed here. */
  const setEnabled = useCallback(async (on: boolean) => {
    if (on) {
      const ctx = ensureAudioContext()
      if (!ctx) return
      await ctx.resume().catch(() => {})
    }
    setEnabledState(on)
  }, [])

  const setOffsetMs = useCallback((value: number) => {
    const next = Number.isFinite(value) ? Math.min(Math.max(Math.round(value), -MAX_OFFSET_MS), MAX_OFFSET_MS) : 0
    setOffsetState(next)
    try {
      localStorage.setItem(OFFSET_KEY, String(next))
    } catch {
      /* see above */
    }
  }, [])

  const setBpm = useCallback((value: number) => setBpmState(Math.round(clampBpm(value) * 10) / 10), [])
  const setMeter = useCallback((value: TimeSignature) => setMeterState(value), [])

  const tapTempo = useCallback(() => {
    const estimate = tap.current.tap(performance.now())
    if (estimate !== null) setBpm(estimate)
  }, [setBpm])

  /** One bar of clicks before the song starts; resolves true when it is time to play, false if cancelled. */
  const runCountIn = useCallback(async (): Promise<boolean> => {
    if (!countInOn) return true
    const ctx = ensureAudioContext()
    if (!ctx) return true
    await ctx.resume().catch(() => {})
    // Song mode: one bar like the one the song starts from; Manual: one bar of the chosen meter.
    let perBar = meter.numerator
    let accents: readonly number[] = defaultAccents(meter)
    let beatS = ((60 / clampBpm(bpm)) * feltBeatsPerBar(meter)) / meter.numerator / rateRef.current
    if (mode === 'song') {
      const bar = grid.bars[Math.max(grid.barAtMs(transport?.currentTimeMs() ?? 0), 0)]
      const pulses = bar?.pulsesMs ?? []
      if (pulses.length === 0) return true
      const gapMs = pulses.length > 1 ? (pulses[pulses.length - 1] - pulses[0]) / (pulses.length - 1) : bar.endMs - bar.startMs
      perBar = pulses.length
      accents = bar.accents
      beatS = gapMs / 1000 / rateRef.current
    }
    const first = ctx.currentTime + COUNT_IN_LEAD_S
    for (let i = 0; i < perBar; i++) {
      scheduleClick(ctx, first + i * beatS, { accent: accents.includes(i), timbre: sound.current.timbre, volume: sound.current.volume })
    }
    return new Promise<boolean>((resolve) => {
      const done = (go: boolean) => {
        countIn.current = null
        resolve(go)
      }
      const timer = setTimeout(() => done(true), (COUNT_IN_LEAD_S + perBar * beatS) * 1000)
      countIn.current = { timer, done }
    })
  }, [countInOn, mode, bpm, meter, grid, transport])

  return {
    enabled,
    setEnabled,
    mode,
    setMode,
    bpm,
    setBpm,
    meter,
    setMeter,
    songAvailable,
    songMeter: songBar?.meter ?? meter,
    songTempoBpm: songBar?.tempoBpm ?? bpm,
    lightsRef,
    timbre,
    setTimbre,
    volume,
    setVolume,
    offsetMs,
    setOffsetMs,
    tapTempo,
    countInOn,
    setCountInOn,
    subdivision,
    setSubdivision,
    runCountIn,
  }
}

export type MetronomeState = ReturnType<typeof useMetronome>
