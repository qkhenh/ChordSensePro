import { useLayoutEffect, useRef, useState } from 'react'
import type { Chart, RhythmEdits } from '../api/types'
import type { Grid } from '../grid/grid'
import { useI18n } from '../i18n/context'
import type { Transport } from '../transport/types'
import { METERS, meterName } from './meters'

const READ_MS = 250 // like the clock: four times a second is plenty

const BUTTON = 'rounded px-1.5 py-0.5 text-xs text-slate-100 hover:bg-white/10'

interface Props {
  chart: Chart
  edits: RhythmEdits | null
  grid: Pick<Grid, 'bars' | 'barAtMs'>
  transport: Transport | null
  rhythm: { update(change: (edits: RhythmEdits) => RhythmEdits): unknown; reset(): unknown }
}

const scaled = (scale: RhythmEdits['tempo_scale'], by: 2 | 0.5): RhythmEdits['tempo_scale'] =>
  Math.min(2, Math.max(0.5, scale * by)) as RhythmEdits['tempo_scale']

/**
 * The song's meter next to its key — the meter of the bar being played, written into the DOM
 * four times a second (never a React render). When the detector was unsure it asks
 * "or 6/8?" and one click saves that; its menu offers every meter, ×2 / ÷2 and the AI rhythm.
 */
export function MeterChip({ chart, edits, grid, transport, rhythm }: Props) {
  const { t } = useI18n()
  const text = useRef<HTMLSpanElement>(null)
  const [open, setOpen] = useState(false)

  useLayoutEffect(() => {
    const element = text.current
    if (!element) return
    const write = () => {
      const bar = grid.bars[Math.max(grid.barAtMs(transport?.currentTimeMs() ?? 0), 0)]
      const shown = bar?.meter ? meterName(bar.meter) : '?'
      if (element.textContent !== shown) element.textContent = shown
    }
    write()
    const timer = setInterval(write, READ_MS)
    return () => clearInterval(timer)
  }, [grid, transport])

  const detected = chart.metadata.rhythm?.status === 'detected'
  const alternative = detected && !edits?.meter ? (chart.metadata.rhythm?.alternative ?? null) : null
  const choose = (change: (e: RhythmEdits) => RhythmEdits) => {
    setOpen(false)
    rhythm.update(change)
  }

  return (
    <span className="relative inline-flex items-center gap-1">
      <span ref={text} data-testid="meter-chip" className="rounded bg-slate-700 px-1.5 py-0.5 font-mono text-xs font-semibold text-white" />
      {alternative && (
        <button
          type="button"
          aria-label={t.practice.rhythm.or(meterName(alternative))}
          onClick={() => choose((e) => ({ ...e, meter: alternative }))}
          className="rounded px-1 text-xs text-amber-200 underline decoration-dotted hover:bg-white/10"
        >
          · {t.practice.rhythm.or(meterName(alternative))}
        </button>
      )}
      {detected && (
        <button
          type="button"
          aria-label={t.practice.rhythm.chipMenu}
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className="rounded px-1 text-xs text-slate-300 hover:bg-white/10"
        >
          ▾
        </button>
      )}
      {open && (
        <span className="absolute top-full right-0 z-30 mt-1 flex w-44 flex-wrap gap-1 rounded-lg border border-white/10 bg-slate-800 p-2 shadow-xl">
          {METERS.map((m) => (
            <button key={meterName(m)} type="button" onClick={() => choose((e) => ({ ...e, meter: m }))} className={BUTTON}>
              {meterName(m)}
            </button>
          ))}
          <button
            type="button"
            aria-label={t.practice.metronome.halfLabel}
            onClick={() => choose((e) => ({ ...e, tempo_scale: scaled(e.tempo_scale ?? 1, 0.5) }))}
            className={BUTTON}
          >
            {t.practice.metronome.half}
          </button>
          <button
            type="button"
            aria-label={t.practice.metronome.doubleLabel}
            onClick={() => choose((e) => ({ ...e, tempo_scale: scaled(e.tempo_scale ?? 1, 2) }))}
            className={BUTTON}
          >
            {t.practice.metronome.double}
          </button>
          <button
            type="button"
            onClick={() => {
              setOpen(false)
              rhythm.reset()
            }}
            className={`${BUTTON} w-full text-left`}
          >
            {t.practice.menu.resetRhythm}
          </button>
        </span>
      )}
    </span>
  )
}
