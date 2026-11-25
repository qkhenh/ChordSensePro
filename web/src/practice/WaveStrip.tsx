import { useEffect, useRef } from 'react'
import type { ChordEvent, WaveformPeaks } from '../api/types'
import { formatChord, type ChordMode, type ChordStyle } from '../format/chord'
import { minutesAndSeconds } from '../format/duration'
import type { Grid } from '../grid/grid'
import type { KeyRef } from '../harmony/pitch'
import { useI18n } from '../i18n/context'
import type { Transport } from '../transport/types'
import { useTheme } from '../theme/context'
import { useWaveDrag } from './useWaveDrag'
import { DARK_WAVE_COLORS, readWaveColors, type WaveColors } from './waveColors'

export const WINDOW_MS = 6000
/** Width used before the strip has been laid out (and in tests, where nothing is). */
export const FALLBACK_WIDTH = 720
const HEIGHT = 128
const RULER = 18
const BAR_STEP_PX = 3
const SEEK_MS = 1000
const SEEK_FAR_MS = 5000

export const WAVE_COLOR = DARK_WAVE_COLORS.wave

interface Props {
  transport: Transport | null
  grid: Grid
  effectiveEvents: readonly ChordEvent[]
  mode: ChordMode
  style: ChordStyle
  keyRef?: KeyRef
  /** null: no stored audio (YouTube/SoundCloud) — ruler and chords only. */
  peaks: WaveformPeaks | null
  onSeek: (ms: number) => void
  raf?: (callback: FrameRequestCallback) => number
  cancel?: (handle: number) => void
}

interface Scene {
  grid: Grid
  events: readonly ChordEvent[]
  peaks: WaveformPeaks | null
  label: (event: ChordEvent) => string
  colors: WaveColors
}

function draw(ctx: CanvasRenderingContext2D, width: number, centerMs: number, scene: Scene): void {
  const c = scene.colors
  const pxPerMs = width / WINDOW_MS
  const startMs = centerMs - WINDOW_MS / 2
  const endMs = startMs + WINDOW_MS
  const x = (ms: number) => (ms - startMs) * pxPerMs
  const mid = RULER + (HEIGHT - RULER) / 2

  ctx.fillStyle = c.background
  ctx.fillRect(0, 0, width, HEIGHT)

  // the wave: one bar per few pixels, as tall as the loudest sample under it
  const { peaks } = scene
  if (peaks && peaks.peaks.length > 0) {
    ctx.fillStyle = c.wave
    const perPeakMs = 1000 / peaks.rate_hz
    for (let px = 0; px < width; px += BAR_STEP_PX) {
      const from = Math.max(0, Math.floor((startMs + px / pxPerMs) / perPeakMs))
      const to = Math.min(peaks.peaks.length, Math.ceil((startMs + (px + BAR_STEP_PX) / pxPerMs) / perPeakMs))
      let loudest = -1
      for (let i = from; i < to; i++) if (peaks.peaks[i] > loudest) loudest = peaks.peaks[i]
      if (loudest < 0) continue
      const h = Math.max(1, (loudest / 255) * (HEIGHT - RULER - 8))
      ctx.fillRect(px, mid - h / 2, BAR_STEP_PX - 1, h)
    }
  }

  // faint bar and beat lines
  for (let b = Math.max(0, scene.grid.barAtMs(startMs)); b < scene.grid.bars.length; b++) {
    const bar = scene.grid.bars[b]
    if (bar.endMs < startMs) continue
    if (bar.startMs > endMs) break
    ctx.fillStyle = c.pulseLine
    for (const beat of bar.pulsesMs.slice(1)) if (beat >= startMs && beat <= endMs) ctx.fillRect(x(beat), RULER, 1, HEIGHT - RULER)
    ctx.fillStyle = c.barLine
    if (bar.startMs >= startMs) ctx.fillRect(x(bar.startMs), RULER, 1, HEIGHT - RULER)
  }

  // the ruler: a tick and a label every second
  ctx.fillStyle = c.rulerText
  ctx.font = '11px ui-monospace, monospace'
  for (let s = Math.max(0, Math.ceil(startMs / 1000)); s * 1000 <= endMs; s++) {
    const at = x(s * 1000)
    ctx.fillRect(at, RULER - 5, 1, 5)
    ctx.fillText(minutesAndSeconds(s * 1000), at + 3, 11)
  }

  // large chord labels where each chord starts
  ctx.font = '600 20px system-ui, sans-serif'
  const events = scene.events
  let lo = 0
  let hi = events.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (events[mid].start_ms < startMs - 200) lo = mid + 1
    else hi = mid
  }
  for (let e = lo; e < events.length; e++) {
    const event = events[e]
    if (event.start_ms > endMs) break
    const text = scene.label(event)
    const at = x(event.start_ms)
    const w = ctx.measureText(text).width + 12
    ctx.fillStyle = c.labelBg
    ctx.fillRect(at, RULER + 4, w, 28)
    ctx.fillStyle = c.labelText
    ctx.fillText(text, at + 6, RULER + 25)
  }

  // the playhead stays in the middle; the music moves under it
  ctx.fillStyle = c.playhead
  ctx.fillRect(width / 2 - 1, 0, 2, HEIGHT)
}

const defaultRaf = (callback: FrameRequestCallback) => requestAnimationFrame(callback)
const defaultCancel = (handle: number) => cancelAnimationFrame(handle)

/**
 * A close-up of the song (ChordAI-style): six seconds of wave scrolling under a fixed playhead,
 * a time ruler, faint bar/beat lines and the chord names. Drawn on a canvas from a
 * requestAnimationFrame loop — React does not render per frame (NFR-01).
 */
export function WaveStrip({ transport, grid, effectiveEvents, mode, style, keyRef, peaks, onSeek, raf = defaultRaf, cancel = defaultCancel }: Props) {
  const { t } = useI18n()
  const { theme } = useTheme()
  const canvas = useRef<HTMLCanvasElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const scene = useRef<Scene>({ grid, events: effectiveEvents, peaks, label: () => '', colors: DARK_WAVE_COLORS })
  const colors = useRef<WaveColors>(DARK_WAVE_COLORS)
  const dirty = useRef(true)
  // Measured by a ResizeObserver, never read in the frame loop: reading clientWidth there forces a
  // layout of the whole page on every frame after the grid changes (400 bars: hundreds of ms).
  const width = useRef(0)
  const widthNow = () => width.current || FALLBACK_WIDTH
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    width.current = element.clientWidth
    if (typeof ResizeObserver === 'undefined') return
    const watch = new ResizeObserver((entries) => {
      width.current = entries[0]?.contentRect.width ?? width.current
      dirty.current = true
    })
    watch.observe(element)
    return () => watch.disconnect()
  }, [])
  const { handlers, draggingAt } = useWaveDrag({
    transport,
    durationMs: grid.durationMs,
    pxPerMs: () => widthNow() / WINDOW_MS,
    onSeek,
  })
  const dragAt = useRef(draggingAt)

  // The canvas cannot follow CSS: after a theme change the next frame reads the wave colours again
  // (in the frame, not here: the provider sets data-theme in its own effect, which runs after this one).
  const staleColors = useRef(true)
  useEffect(() => {
    staleColors.current = true
    dirty.current = true
  }, [theme])

  useEffect(() => {
    scene.current = {
      grid,
      events: [...effectiveEvents].sort((a, b) => a.start_ms - b.start_ms), // sorted once, searched every frame
      peaks,
      label: (event) => formatChord(event, mode, style, keyRef),
      colors: colors.current,
    }
    dragAt.current = draggingAt
    dirty.current = true
  })

  useEffect(() => {
    const element = canvas.current
    const ctx = element?.getContext('2d')
    if (!element || !ctx) return
    let handle = 0
    let stopped = false
    let shownMs = Number.NaN
    let shownWidth = 0
    let shownSecond = -1
    const frame: FrameRequestCallback = () => {
      if (stopped) return
      handle = raf(frame)
      const at = dragAt.current() ?? transport?.currentTimeMs() ?? 0
      const width = widthNow()
      if (at === shownMs && width === shownWidth && !dirty.current) return
      if (width !== shownWidth) {
        const dpr = window.devicePixelRatio || 1
        element.width = Math.round(width * dpr)
        element.height = Math.round(HEIGHT * dpr)
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      }
      shownMs = at
      shownWidth = width
      dirty.current = false
      if (staleColors.current && box.current) {
        staleColors.current = false
        colors.current = readWaveColors(box.current)
        scene.current = { ...scene.current, colors: colors.current }
      }
      draw(ctx, width, at, scene.current)
      const second = Math.floor(at / 1000)
      if (second !== shownSecond && box.current) {
        shownSecond = second
        box.current.setAttribute('aria-valuenow', String(Math.round(at)))
        box.current.setAttribute('aria-valuetext', minutesAndSeconds(at))
      }
    }
    handle = raf(frame)
    return () => {
      stopped = true
      cancel(handle)
    }
    // the scene is read from refs: only a new transport restarts the loop
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [transport, raf, cancel])

  const seekBy = (deltaMs: number) => {
    const now = transport?.currentTimeMs() ?? 0
    onSeek(Math.round(Math.min(Math.max(now + deltaMs, 0), grid.durationMs)))
  }

  return (
    <div
      ref={box}
      role="slider"
      tabIndex={0}
      aria-label={t.practice.wave}
      aria-valuemin={0}
      aria-valuemax={grid.durationMs}
      aria-valuenow={0}
      {...handlers}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
        event.preventDefault()
        event.stopPropagation() // the page's arrows step whole bars; here they move by seconds
        const direction = event.key === 'ArrowRight' ? 1 : -1
        seekBy(direction * (event.shiftKey ? SEEK_FAR_MS : SEEK_MS))
      }}
      className="cursor-grab touch-none overflow-hidden rounded-xl border border-white/10 bg-panel outline-none focus-visible:ring-2 focus-visible:ring-brand-cyan-light active:cursor-grabbing"
    >
      <canvas ref={canvas} data-testid="wave-canvas" style={{ width: '100%', height: HEIGHT }} className="block" />
    </div>
  )
}
