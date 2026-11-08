import { useCallback, useEffect, useRef, useState } from 'react'
import type { TimeSignature } from '../api/types'
import type { Grid } from '../grid/grid'
import { clampBpm, manualBeats, songBeats, type Beat } from '../metronome/beats'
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
  /** Tempo, beats per bar and meter of the analysed song: where Manual mode starts from. */
  tempoBpm: number
  beatsPerBar: number
  meter: TimeSignature
}

/** Lights one pulse of the bar being clicked; written to the DOM, never through React state. */
export interface BeatLightsHandle {
  light(beat: Pick<Beat, 'pulse' | 'pulses' | 'accents'>): void
}

const COUNT_IN_LEAD_S = 0.05 // so the first click is not scheduled in the past
// Starting to play within this of where a jump landed keeps that landing as beat 1.
const RESTART_TOLERANCE_MS = 100

export function useMetronome({ transport, grid, controller, rate, tempoBpm, beatsPerBar: songBeatsPerBar, meter: songMeter, songSync = false }: MetronomeOptions) {
  const [enabled, setEnabledState] = useState(false)
  const [mode, setMode] = useState<MetronomeMode>(songSync ? 'song' : 'manual')
  const [bpm, setBpmState] = useState(() => Math.round(clampBpm(tempoBpm)))
  const [meter, setMeterState] = useState<TimeSignature>(songMeter)
  const lightsRef = useRef<BeatLightsHandle | null>(null)
  const [timbre, setTimbre] = useState<Timbre>('woodblock')
  const [volume, setVolume] = useState(0.8)
  const [countInOn, setCountInOn] = useState(false)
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
        origin.current = positionMs // Manual mode counts "1" from wherever the person went
        schedulerRef.current?.reset()
      }),
    [controller],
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
          if (origin.current === null || (playing && !wasPlaying && Math.abs(position - origin.current) > RESTART_TOLERANCE_MS)) {
            origin.current = position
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
    const source = mode === 'song' ? songBeats(grid) : manualBeats(bpm, meter)
    const scheduler = new MetronomeScheduler(ctx, source, clock, {
      ...sound.current,
      onBeat: (beat) => lightsRef.current?.light(beat),
    })
    schedulerRef.current = scheduler
    scheduler.start()
    return () => {
      scheduler.stop()
      if (schedulerRef.current === scheduler) schedulerRef.current = null
    }
  }, [enabled, mode, bpm, meter, grid, transport])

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
    // Song mode: one bar of the song's tracked beats; Manual: one bar of the chosen meter's pulses.
    const perBar = mode === 'song' ? songBeatsPerBar : meter.numerator
    const accents = mode === 'song' ? [0] : defaultAccents(meter)
    const beatS =
      mode === 'song'
        ? 60 / tempoBpm / rateRef.current
        : ((60 / clampBpm(bpm)) * feltBeatsPerBar(meter)) / meter.numerator / rateRef.current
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
  }, [countInOn, mode, bpm, meter, tempoBpm, songBeatsPerBar])

  return {
    enabled,
    setEnabled,
    mode,
    setMode,
    bpm,
    setBpm,
    meter,
    setMeter,
    songMeter,
    songTempoBpm: tempoBpm,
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
    runCountIn,
  }
}

export type MetronomeState = ReturnType<typeof useMetronome>
