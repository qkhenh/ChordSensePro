import { useLayoutEffect, useRef, useState, type Ref } from 'react'
import type { Chart, RhythmEdits } from '../api/types'
import { minutesAndSeconds } from '../format/duration'
import type { Grid } from '../grid/grid'
import { useI18n } from '../i18n/context'
import type { Transport } from '../transport/types'
import { BeatLights } from './BeatLights'
import { METERS, meterName } from './meters'
import type { BeatLightsHandle } from './useMetronome'

const READ_MS = 250 // four times a second is plenty for a read-out

const ITEM = 'rounded px-1.5 py-0.5 text-xs text-slate-100 hover:bg-white/10'

interface Props {
  chart: Chart
  edits: RhythmEdits | null
  grid: Grid
  transport: Transport | null
  durationMs: number
  rhythm: { update(change: (edits: RhythmEdits) => RhythmEdits): unknown; reset(): unknown }
  /** Lit by the metronome straight in the DOM. */
  lights: Ref<BeatLightsHandle | null>
  /** Lights shown before the first click. */
  pulses: number
  accents: readonly number[]
}

const scaled = (scale: RhythmEdits['tempo_scale'], by: 2 | 0.5): RhythmEdits['tempo_scale'] =>
  Math.min(2, Math.max(0.5, scale * by)) as RhythmEdits['tempo_scale']

/**
 * The header's read-out, Guitar Pro style: title and key, then the bar being played out of the
 * total, its meter, the time and the beat lights. Bar, meter and time are written to the DOM four
 * times a second — never a React render. The meter opens the song's rhythm menu (any meter, ×2 /
 * ÷2, back to the AI rhythm) and offers the detector's "or 6/8?" when it was unsure.
 */
export function TransportDisplay({ chart, edits, grid, transport, durationMs, rhythm, lights, pulses, accents }: Props) {
  const { t } = useI18n()
  const bar = useRef<HTMLSpanElement>(null)
  const meter = useRef<HTMLSpanElement>(null)
  const clock = useRef<HTMLSpanElement>(null)
  const [open, setOpen] = useState(false)

  useLayoutEffect(() => {
    const total = minutesAndSeconds(durationMs)
    const set = (element: HTMLElement | null, text: string) => {
      if (element && element.textContent !== text) element.textContent = text
    }
    const write = () => {
      const now = transport?.currentTimeMs() ?? 0
      const index = Math.max(grid.barAtMs(now), 0)
      const current = grid.bars[index]
      const measured = grid.rhythm !== 'unknown' && grid.bars.length > 0
      set(bar.current, measured ? `${index + 1}/${grid.bars.length}` : '–/–')
      set(meter.current, current?.meter ? meterName(current.meter) : '?')
      set(clock.current, `${minutesAndSeconds(now)} / ${total}`)
    }
    write()
    const timer = setInterval(write, READ_MS)
    return () => clearInterval(timer)
  }, [grid, transport, durationMs])

  const detected = chart.metadata.rhythm?.status === 'detected'
  const alternative = detected && !edits?.meter ? (chart.metadata.rhythm?.alternative ?? null) : null
  const choose = (change: (e: RhythmEdits) => RhythmEdits) => {
    setOpen(false)
    rhythm.update(change)
  }
  const { key } = chart.metadata

  return (
    <div
      role="group"
      aria-label={t.practice.display}
      className="relative grid min-w-0 grid-cols-[auto_auto_auto_auto] items-center gap-x-4 rounded-lg border border-brand-purple-light/35 bg-[#0b0b1a] px-3 py-1 font-mono text-xs text-slate-300"
    >
      <span className="col-span-3 truncate font-display text-sm font-semibold text-white">{chart.title}</span>
      <span className="text-right font-sans text-xs font-semibold text-brand-purple-light">{`${key.tonic} ${key.mode}`}</span>
      <span>
        {t.practice.displayBar} <span ref={bar} data-testid="display-bar" className="font-semibold text-brand-cyan-light" />
      </span>
      <span className="flex items-center gap-1">
        <button
          type="button"
          aria-label={t.practice.rhythm.chipMenu}
          aria-expanded={open}
          disabled={!detected}
          onClick={() => setOpen(!open)}
          className="rounded px-1 font-semibold text-brand-cyan-light hover:bg-white/10 disabled:text-slate-400"
        >
          <span ref={meter} data-testid="display-meter" />
        </button>
        {alternative && (
          <button
            type="button"
            aria-label={t.practice.rhythm.or(meterName(alternative))}
            onClick={() => choose((e) => ({ ...e, meter: alternative }))}
            className="rounded px-1 font-sans text-[11px] text-brand-purple-light underline decoration-dotted hover:bg-white/10"
          >
            {t.practice.rhythm.or(meterName(alternative))}
          </button>
        )}
      </span>
      <span ref={clock} data-testid="clock" className="tabular-nums" />
      <BeatLights pulses={pulses} accents={accents} label={t.practice.metronome.lights} handle={lights} />

      {open && (
        <span className="absolute top-full left-1/3 z-30 mt-1 flex w-44 flex-wrap gap-1 rounded-lg border border-brand-purple-light/35 bg-[#11112a] p-2 font-sans shadow-xl">
          {METERS.map((m) => (
            <button key={meterName(m)} type="button" onClick={() => choose((e) => ({ ...e, meter: m }))} className={ITEM}>
              {meterName(m)}
            </button>
          ))}
          <button
            type="button"
            aria-label={t.practice.metronome.halfLabel}
            onClick={() => choose((e) => ({ ...e, tempo_scale: scaled(e.tempo_scale ?? 1, 0.5) }))}
            className={ITEM}
          >
            {t.practice.metronome.half}
          </button>
          <button
            type="button"
            aria-label={t.practice.metronome.doubleLabel}
            onClick={() => choose((e) => ({ ...e, tempo_scale: scaled(e.tempo_scale ?? 1, 2) }))}
            className={ITEM}
          >
            {t.practice.metronome.double}
          </button>
          <button
            type="button"
            onClick={() => {
              setOpen(false)
              rhythm.reset()
            }}
            className={`${ITEM} w-full text-left`}
          >
            {t.practice.menu.resetRhythm}
          </button>
        </span>
      )}
    </div>
  )
}
