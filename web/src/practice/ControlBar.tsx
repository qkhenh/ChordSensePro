import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { RhythmEdits, TimeSignature } from '../api/types'
import type { ChordMode, ChordStyle } from '../format/chord'
import { minutesAndSeconds } from '../format/duration'
import { useI18n } from '../i18n/context'
import type { Timbre } from '../metronome/click'
import { defaultAccents } from '../rhythm/map'
import { RATES, type Rate, type Transport } from '../transport/types'
import { BeatLights } from './BeatLights'
import { BpmField } from './BpmField'
import type { Entitlements, Feature } from './entitlements'
import { MeterSelect } from './MeterSelect'
import type { HarmonyView } from './useHarmonyView'
import { MAX_OFFSET_MS, type MetronomeMode, type MetronomeState } from './useMetronome'

const CLOCK_MS = 250 // 4 Hz is plenty for a read-out
const OPEN_KEY = 'chordsense.controlBarOpen'
const OFFSET_STEP_MS = 5
const MODES: readonly MetronomeMode[] = ['song', 'manual']
const TIMBRES: readonly Timbre[] = ['woodblock', 'beep', 'hihat']
const CHORD_MODES: readonly ChordMode[] = ['basic', 'precise']
const STYLES: readonly ChordStyle[] = ['pop', 'jazz']

const GROUP = 'flex items-center gap-1.5 border-r border-slate-700 px-2 last:border-r-0'
const BUTTON =
  'rounded-md bg-slate-700 px-2 py-0.5 text-sm text-slate-100 hover:bg-slate-600 disabled:opacity-40 aria-pressed:bg-teal-500 aria-pressed:font-semibold aria-pressed:text-teal-950 aria-checked:bg-teal-500 aria-checked:font-semibold aria-checked:text-teal-950'

/** Where the person's rhythm corrections are saved (Task 12); until then, song-mode edits wait. */
export interface RhythmControl {
  update(change: (edits: RhythmEdits) => RhythmEdits): void
}

interface Props {
  transport: Transport | null
  playing: boolean
  canPlay: boolean
  durationMs: number
  rate: Rate
  onToggle: () => void
  onRate: (rate: Rate) => void
  onRestart: () => void
  /** How loud the song plays (0 to 1); the slider shows only when something handles `onVolume`. */
  volume?: number
  onVolume?: (volume: number) => void
  /** Free plan: 0.5× and 0.75× are marked as Pro (choosing one is up to the page to refuse). */
  speedLocked?: boolean
  /** 0-based bar indexes of the loop, both ends included. */
  loop: { from: number; to: number } | null
  onClearLoop: () => void
  chordMode: ChordMode
  onChordMode: (mode: ChordMode) => void
  harmony: HarmonyView
  metronome: MetronomeState
  entitlements: Entitlements
  onLocked: (feature: Feature) => void
  keyLabel: string
  /** The song's meter with its "or 6/8?" question (Task 18). */
  meterChip?: ReactNode
  rhythm?: RhythmControl
}

function readOpen(): boolean {
  try {
    return localStorage.getItem(OPEN_KEY) === '1'
  } catch {
    return false
  }
}

/** `m:ss / m:ss`, written straight into the element: the clock never re-renders React. */
function useClock(transport: Transport | null, durationMs: number) {
  const ref = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const total = minutesAndSeconds(durationMs)
    const write = () => {
      const text = `${minutesAndSeconds(transport?.currentTimeMs() ?? 0)} / ${total}`
      if (element.textContent !== text) element.textContent = text
    }
    write()
    const timer = setInterval(write, CLOCK_MS)
    return () => clearInterval(timer)
  }, [transport, durationMs])
  return ref
}

function ProBadge() {
  const { t } = useI18n()
  return (
    <span aria-hidden="true" className="ml-1 rounded bg-amber-400/20 px-1 text-xs text-amber-200">
      {t.practice.upgrade.badge}
    </span>
  )
}

const scaled = (scale: RhythmEdits['tempo_scale'], by: 2 | 0.5): RhythmEdits['tempo_scale'] =>
  Math.min(2, Math.max(0.5, scale * by)) as RhythmEdits['tempo_scale']

/**
 * The practice page's one control bar (Ableton-style): transport, the metronome with its tempo
 * and meter, speed, loop, key and chord display on one row; ▾ opens a second row of metronome
 * settings directly under it.
 */
export function ControlBar(p: Props) {
  const { t } = useI18n()
  const m = p.metronome
  const mt = t.practice.metronome
  const clock = useClock(p.transport, p.durationMs)
  const canChangeRate = p.transport?.capabilities.rate ?? false
  const [open, setOpenState] = useState(readOpen)
  const setOpen = (next: boolean) => {
    setOpenState(next)
    try {
      localStorage.setItem(OPEN_KEY, next ? '1' : '0')
    } catch {
      /* storage blocked: the row just will not stay open after a reload */
    }
  }

  const song = m.mode === 'song'
  const meter: TimeSignature = song ? m.songMeter : m.meter
  const changeMeter = (next: TimeSignature) => {
    if (!song) m.setMeter(next)
    else p.rhythm?.update((edits) => ({ ...edits, meter: next }))
  }
  const chooseMode = (mode: MetronomeMode) => {
    if (mode === 'song' && !p.entitlements.songSyncMetronome) p.onLocked('songSync')
    else m.setMode(mode)
  }
  const offset = m.offsetMs > 0 ? `+${m.offsetMs}` : String(m.offsetMs)

  return (
    <div role="toolbar" aria-label={t.practice.controls} className="text-sm text-slate-200">
      <div data-testid="control-row-1" className={`flex flex-wrap items-center gap-y-1.5 bg-slate-800 px-2 py-2 ${open ? 'rounded-t-lg' : 'rounded-lg'}`}>
        <div className={GROUP}>
          <button type="button" aria-label={mt.restart} onClick={p.onRestart} className={BUTTON}>
            ⏮
          </button>
          <button
            type="button"
            aria-label={p.playing ? t.practice.pause : t.practice.play}
            disabled={!p.canPlay}
            onClick={p.onToggle}
            className="flex h-7 w-7 items-center justify-center rounded-full bg-teal-300 font-bold text-teal-950 hover:bg-teal-200 disabled:opacity-40"
          >
            {p.playing ? '❚❚' : '▶'}
          </button>
          <span ref={clock} data-testid="clock" className="font-mono text-slate-300 tabular-nums" />
        </div>

        <div className={GROUP}>
          <button
            type="button"
            role="switch"
            aria-label={mt.title}
            aria-checked={m.enabled}
            onClick={() => void m.setEnabled(!m.enabled)}
            className={BUTTON}
          >
            ◉ {mt.click}
          </button>
          <BeatLights pulses={meter.numerator} accents={defaultAccents(meter)} label={mt.lights} handle={m.lightsRef} />
        </div>

        <div className={GROUP}>
          <BpmField
            value={song ? Math.round(m.songTempoBpm * 10) / 10 : m.bpm}
            onChange={m.setBpm}
            onTap={m.tapTempo}
            readOnly={song}
            readOnlyHint={mt.bpmFromSong}
          />
          {song && (
            <>
              <button
                type="button"
                aria-label={mt.halfLabel}
                disabled={!p.rhythm}
                onClick={() => p.rhythm?.update((e) => ({ ...e, tempo_scale: scaled(e.tempo_scale ?? 1, 0.5) }))}
                className={BUTTON}
              >
                {mt.half}
              </button>
              <button
                type="button"
                aria-label={mt.doubleLabel}
                disabled={!p.rhythm}
                onClick={() => p.rhythm?.update((e) => ({ ...e, tempo_scale: scaled(e.tempo_scale ?? 1, 2) }))}
                className={BUTTON}
              >
                {mt.double}
              </button>
            </>
          )}
        </div>

        <div className={GROUP}>
          <MeterSelect
            value={meter}
            onChange={changeMeter}
            disabled={song && !p.rhythm}
            title={song && !p.rhythm ? mt.meterFromSong : undefined}
          />
        </div>

        <div className={GROUP}>
          <button
            type="button"
            aria-label={mt.countIn}
            aria-pressed={m.countInOn}
            onClick={() => {
              if (!m.countInOn && !p.entitlements.countIn) p.onLocked('countIn')
              else m.setCountInOn(!m.countInOn)
            }}
            className={BUTTON}
          >
            {mt.countInShort}
            {!p.entitlements.countIn && <ProBadge />}
          </button>
        </div>

        <div className={GROUP}>
          <div
            role="group"
            aria-label={t.practice.speed}
            title={p.transport && !canChangeRate ? t.practice.rateUnsupported : undefined}
            className="flex items-center gap-1"
          >
            {RATES.map((r) => (
              <button
                key={r}
                type="button"
                disabled={!canChangeRate}
                aria-pressed={r === p.rate}
                onClick={() => p.onRate(r)}
                className={BUTTON}
              >
                {r}×{p.speedLocked && r !== 1 && <ProBadge />}
              </button>
            ))}
          </div>
          {p.onVolume && (
            <input
              type="range"
              aria-label={t.practice.songVolume}
              title={t.practice.songVolume}
              min={0}
              max={1}
              step={0.05}
              value={p.volume ?? 1}
              onChange={(event) => p.onVolume?.(Number(event.target.value))}
              className="w-16"
            />
          )}
        </div>

        <div className={GROUP}>
          <span title={p.loop ? undefined : t.practice.loopHint} className="text-slate-400">
            {mt.loop}
          </span>
          {p.loop && (
            <>
              <span className="font-medium">{mt.loopShort(p.loop.from + 1, p.loop.to + 1)}</span>
              <button type="button" onClick={p.onClearLoop} className={BUTTON}>
                {t.practice.clearLoop}
              </button>
            </>
          )}
        </div>

        <div className={GROUP}>
          <span className="text-slate-400">{t.chart.key}</span>
          <b className="text-white">{p.keyLabel}</b>
          {p.meterChip}
        </div>

        <div className={GROUP}>
          <div role="group" aria-label={t.practice.chordMode} className="flex items-center gap-1">
            {CHORD_MODES.map((cm) => (
              <button key={cm} type="button" aria-pressed={cm === p.chordMode} onClick={() => p.onChordMode(cm)} className={BUTTON}>
                {t.practice[cm]}
              </button>
            ))}
          </div>
          <div role="group" aria-label={t.practice.chordStyle} className="flex items-center gap-1">
            {STYLES.map((s) => (
              <button key={s} type="button" aria-pressed={s === p.harmony.style} onClick={() => p.harmony.setStyle(s)} className={BUTTON}>
                {t.practice[s]}
              </button>
            ))}
          </div>
          <button
            type="button"
            aria-pressed={p.harmony.showHarmony}
            onClick={() => p.harmony.setShowHarmony(!p.harmony.showHarmony)}
            className={BUTTON}
          >
            {t.practice.harmony}
          </button>
        </div>

        <div className={GROUP}>
          <button type="button" aria-label={mt.more} aria-expanded={open} onClick={() => setOpen(!open)} className={BUTTON}>
            {open ? '▴' : '▾'}
          </button>
        </div>
      </div>

      {open && (
        <div
          data-testid="control-row-2"
          title={mt.hint}
          className="flex flex-wrap items-center gap-y-1.5 rounded-b-lg border-t border-slate-700 bg-slate-900 px-2 py-2"
        >
          <div role="radiogroup" aria-label={mt.mode} className={GROUP}>
            {MODES.map((mode) => (
              <label key={mode} className="flex cursor-pointer items-center gap-1">
                <input
                  type="radio"
                  name="metronome-mode"
                  checked={m.mode === mode}
                  disabled={mode === 'song' && !m.songAvailable}
                  title={mode === 'song' && !m.songAvailable ? mt.songUnknown : undefined}
                  onChange={() => chooseMode(mode)}
                  className="accent-teal-400"
                />
                {mt[mode]}
                {mode === 'song' && !p.entitlements.songSyncMetronome && <ProBadge />}
              </label>
            ))}
          </div>

          <div role="group" aria-label={mt.timbre} className={GROUP}>
            {TIMBRES.map((timbre) => (
              <button
                key={timbre}
                type="button"
                aria-pressed={m.timbre === timbre}
                onClick={() => m.setTimbre(timbre)}
                className={BUTTON}
              >
                {mt[timbre]}
              </button>
            ))}
          </div>

          <div className={GROUP}>
            <label className="flex items-center gap-1.5 text-slate-400">
              {mt.volume}
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={m.volume}
                onChange={(event) => m.setVolume(Number(event.target.value))}
                className="w-20"
              />
            </label>
          </div>

          <div className={GROUP}>
            <button
              type="button"
              aria-label={mt.alignEarlier}
              disabled={m.offsetMs <= -MAX_OFFSET_MS}
              onClick={() => m.setOffsetMs(m.offsetMs - OFFSET_STEP_MS)}
              className={BUTTON}
            >
              −
            </button>
            <output aria-label={mt.align} className="w-16 text-center font-mono tabular-nums">
              {offset} ms
            </output>
            <button
              type="button"
              aria-label={mt.alignLater}
              disabled={m.offsetMs >= MAX_OFFSET_MS}
              onClick={() => m.setOffsetMs(m.offsetMs + OFFSET_STEP_MS)}
              className={BUTTON}
            >
              +
            </button>
            <button type="button" aria-label={mt.alignReset} onClick={() => m.setOffsetMs(0)} className={BUTTON}>
              ↺
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
