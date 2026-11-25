import { useEffect, useRef, type RefObject } from 'react'
import type { Grid } from '../grid/grid'
import type { Transport } from '../transport/types'

export interface PlayheadOptions {
  raf?: (callback: FrameRequestCallback) => number
  cancel?: (handle: number) => void
  /** Called with the playback position on every frame, including those painting skips. */
  onFrame?: (positionMs: number) => void
}

const WINDOW = 30 // frames the speed estimate looks back over
const MIN_SAMPLES = 5
const SLOW_MS = 34 // slower than ~30 fps: paint every 2nd frame
const VERY_SLOW_MS = 60 // slower than ~16 fps: paint every 4th frame
const RECOVERED_MS = 24 // back above ~40 fps: paint every frame again
const IDLE_MS = 150 // no frame for this long: keep the loop going from a timer
const IDLE_CHECK_MS = 100

const defaultRaf = (callback: FrameRequestCallback) => requestAnimationFrame(callback)
const defaultCancel = (handle: number) => cancelAnimationFrame(handle)

/**
 * Lights the bar being played by writing `data-current` on its element, once per change, and
 * moves that bar's playhead line across it (and keeps its row on screen).
 * Everything happens in a requestAnimationFrame loop outside React: no state, no re-render,
 * and nothing at all is written while the bar stays the same.
 *
 * On a slow machine it paints less often (UC2 7a) so audio and input keep priority, and when the
 * tab comes back from the background it shows the right bar at once instead of waiting a frame.
 */
export function usePlayhead(
  transport: Transport | null,
  grid: Grid,
  root: RefObject<HTMLElement | null>,
  options: PlayheadOptions = {},
): void {
  const raf = options.raf ?? defaultRaf
  const cancel = options.cancel ?? defaultCancel
  const frameHook = useRef(options.onFrame)
  /** The row on screen, by its number: kept across grid rebuilds so a rebuilt grid does not scroll. */
  const shownRow = useRef<string | null>(null)
  useEffect(() => {
    frameHook.current = options.onFrame
  })

  useEffect(() => {
    const container = root.current
    if (!transport || !container) return
    for (const lit of container.querySelectorAll('[data-current]')) lit.removeAttribute('data-current')

    let shown = -1
    let line: HTMLElement | null = null // the playhead line of the bar being played
    let lineLeft = ''
    let handle = 0
    let last: number | null = null
    let stride = 1
    let skipped = 0
    const gaps: number[] = []

    const paint = () => {
      const ms = transport.currentTimeMs()
      const index = grid.barAtMs(ms)
      if (index !== shown) {
        if (shown >= 0) container.querySelector(`[data-bar="${shown}"]`)?.removeAttribute('data-current')
        const cell = index >= 0 ? container.querySelector<HTMLElement>(`[data-bar="${index}"]`) : null
        cell?.setAttribute('data-current', 'true')
        if (line) line.hidden = true
        line = cell?.querySelector<HTMLElement>('[data-playhead]') ?? null
        if (line) line.hidden = false
        lineLeft = ''
        // When the row changes, bring the row being played to the top of the view (just under the
        // sticky header: the page's scroll padding is the header's height), so the rows that come
        // next are on screen. Only on a row change, never per frame.
        const nextRow = cell?.closest<HTMLElement>('[data-row]') ?? null
        const rowKey = nextRow?.dataset.row ?? null
        if (nextRow && rowKey !== shownRow.current) nextRow.scrollIntoView?.({ block: 'start' })
        if (rowKey !== null) shownRow.current = rowKey
        shown = index
      }
      if (line && index >= 0) {
        const start = grid.barStartMs(index)
        const span = grid.barEndMs(index) - start
        const fraction = span > 0 ? Math.min(Math.max((ms - start) / span, 0), 1) : 0
        const left = `${Math.round(fraction * 1000) / 10}%`
        if (left !== lineLeft) {
          line.style.left = left // the line moves across the bar; nothing else is written
          lineLeft = left
        }
      }
    }

    const adapt = (now: number) => {
      if (last !== null) {
        gaps.push(now - last)
        if (gaps.length > WINDOW) gaps.shift()
      }
      last = now
      if (gaps.length < MIN_SAMPLES) return
      const average = gaps.reduce((sum, gap) => sum + gap, 0) / gaps.length
      if (average > VERY_SLOW_MS) stride = 4
      else if (average > SLOW_MS) stride = 2
      else if (average < RECOVERED_MS) stride = 1
    }

    let lastFrameAt = performance.now()
    const frame: FrameRequestCallback = (now) => {
      lastFrameAt = performance.now()
      handle = raf(frame)
      adapt(now)
      frameHook.current?.(transport.currentTimeMs())
      skipped += 1
      if (skipped < stride) return
      skipped = 0
      paint()
    }

    const onVisible = () => paint()
    // A hidden or fully covered window gets no animation frames; the loop must still wrap.
    const idle = setInterval(() => {
      if (performance.now() - lastFrameAt > IDLE_MS) frameHook.current?.(transport.currentTimeMs())
    }, IDLE_CHECK_MS)
    document.addEventListener('visibilitychange', onVisible)
    handle = raf(frame)
    return () => {
      document.removeEventListener('visibilitychange', onVisible)
      cancel(handle)
      clearInterval(idle)
    }
  }, [transport, grid, root, raf, cancel])
}
