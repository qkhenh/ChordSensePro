import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react'
import type { Grid } from '../grid/grid'
import { useI18n } from '../i18n/context'
import type { Transport } from '../transport/types'
import { useBraceDrag } from './useBraceDrag'
import type { LoopRegion } from './useLoopRegion'

const LABEL_GAP_PX = 28
const LABEL_STEPS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
const MIN_BRACE_PX = 8

/** Every how many bars a number fits, at least LABEL_GAP_PX apart. */
function labelStep(barCount: number, widthPx: number): number {
  const perBar = barCount > 0 ? widthPx / barCount : widthPx
  return LABEL_STEPS.find((step) => step * perBar >= LABEL_GAP_PX) ?? LABEL_STEPS[LABEL_STEPS.length - 1]
}

interface Props {
  grid: Grid
  transport: Transport | null
  loop: LoopRegion
  onSeek: (ms: number) => void
  raf?: (callback: FrameRequestCallback) => number
  cancel?: (handle: number) => void
}

const defaultRaf = (callback: FrameRequestCallback) => requestAnimationFrame(callback)
const defaultCancel = (handle: number) => cancelAnimationFrame(handle)

/**
 * The whole song on one thin bar (Ableton's overview): numbered bars, a cyan line where the song
 * is, and the loop brace. Drag to make a loop, drag its ends or body to change it, click to seek.
 * The playhead moves in a requestAnimationFrame loop, never through React state (NFR-01).
 */
export function LoopOverview({ grid, transport, loop, onSeek, raf = defaultRaf, cancel = defaultCancel }: Props) {
  const { t } = useI18n()
  const track = useRef<HTMLDivElement | null>(null)
  const head = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const duration = Math.max(grid.durationMs, 1)
  const last = grid.bars.length - 1

  // measured once on mount and again on every resize (a ref callback, not an effect)
  const observer = useRef<ResizeObserver | null>(null)
  const attach = useCallback((element: HTMLDivElement | null) => {
    observer.current?.disconnect()
    track.current = element
    if (!element) return
    setWidth(element.getBoundingClientRect().width)
    if (typeof ResizeObserver === 'undefined') return
    observer.current = new ResizeObserver((entries) => setWidth(entries[0]?.contentRect.width ?? 0))
    observer.current.observe(element)
  }, [])

  const msAt = (clientX: number) => {
    const rect = track.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0) return 0
    return Math.round(Math.min(Math.max((clientX - rect.left) / rect.width, 0), 1) * duration)
  }
  const barAt = (clientX: number) => Math.min(Math.max(grid.barAtMs(msAt(clientX)), 0), Math.max(last, 0))

  const { preview, handlers } = useBraceDrag({
    barAt,
    msAt,
    range: loop.range,
    lastBar: Math.max(last, 0),
    onRange: loop.setRange,
    onClick: onSeek,
  })

  useEffect(() => {
    let handle = 0
    let stopped = false
    let shown = ''
    const frame: FrameRequestCallback = () => {
      if (stopped) return
      handle = raf(frame)
      const element = head.current
      if (!element) return
      const at = `${Math.round(((transport?.currentTimeMs() ?? 0) / duration) * 1000) / 10}%`
      if (at !== shown) {
        element.style.left = at
        shown = at
      }
    }
    handle = raf(frame)
    return () => {
      stopped = true
      cancel(handle)
    }
  }, [transport, duration, raf, cancel])

  const x = (ms: number) => (ms / duration) * width
  const shown = preview ?? loop.range
  const brace =
    shown && grid.bars.length > 0
      ? (() => {
          const left = x(grid.barStartMs(shown.from))
          return { left, width: Math.max(x(grid.barEndMs(shown.to)) - left, MIN_BRACE_PX) }
        })()
      : null

  const nudge = (end: 'start' | 'end') => (event: KeyboardEvent) => {
    if (!loop.range || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return
    event.preventDefault()
    const by = event.key === 'ArrowLeft' ? -1 : 1
    const clamp = (bar: number) => Math.min(Math.max(bar, 0), Math.max(last, 0))
    if (end === 'start') loop.setRange(clamp(loop.range.from + by), loop.range.to)
    else loop.setRange(loop.range.from, clamp(loop.range.to + by))
  }

  const step = labelStep(grid.bars.length, width)
  const free = grid.rhythm === 'unknown'

  return (
    <div role="group" aria-label={t.practice.overview.label} className="select-none">
      <div
        ref={attach}
        data-testid="overview-track"
        {...handlers('create')}
        className="relative h-7 cursor-crosshair touch-none overflow-hidden rounded-lg border border-white/10 bg-white/5"
      >
        {free
          ? grid.bars.map((bar) => (
              <span
                key={bar.index}
                data-testid="overview-cell"
                aria-hidden="true"
                style={{ left: x(bar.startMs) }}
                className="absolute top-0 bottom-0 w-px bg-white/15"
              />
            ))
          : grid.bars
              .filter((bar) => bar.index % step === 0)
              .map((bar) => (
                <span
                  key={bar.index}
                  data-testid="overview-label"
                  aria-hidden="true"
                  style={{ left: x(bar.startMs) }}
                  className="absolute top-0 border-l border-white/15 pl-0.5 font-mono text-[10px] leading-3 text-slate-500"
                >
                  {bar.index + 1}
                </span>
              ))}
        {brace && (
          <div
            data-testid="loop-brace"
            data-enabled={loop.enabled ? 'true' : 'false'}
            {...handlers('move')}
            style={{ left: brace.left, width: brace.width }}
            className="absolute top-3 bottom-1 cursor-grab rounded-sm border border-brand-purple-light bg-brand-purple/35 data-[enabled=false]:opacity-40"
          >
            <span
              role="slider"
              tabIndex={0}
              aria-label={t.practice.overview.start}
              aria-valuemin={1}
              aria-valuemax={last + 1}
              aria-valuenow={(shown?.from ?? 0) + 1}
              {...handlers('start')}
              onKeyDown={nudge('start')}
              className="absolute -top-1 -bottom-1 -left-1 w-2 cursor-ew-resize rounded-sm bg-brand-purple-light outline-none focus-visible:ring-2 focus-visible:ring-brand-cyan-light"
            />
            <span
              role="slider"
              tabIndex={0}
              aria-label={t.practice.overview.end}
              aria-valuemin={1}
              aria-valuemax={last + 1}
              aria-valuenow={(shown?.to ?? 0) + 1}
              {...handlers('end')}
              onKeyDown={nudge('end')}
              className="absolute -top-1 -right-1 -bottom-1 w-2 cursor-ew-resize rounded-sm bg-brand-purple-light outline-none focus-visible:ring-2 focus-visible:ring-brand-cyan-light"
            />
          </div>
        )}
        <div ref={head} data-testid="overview-playhead" aria-hidden="true" className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-brand-cyan-light" />
      </div>
    </div>
  )
}
