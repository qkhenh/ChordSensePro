import { useCallback, useEffect, useState } from 'react'
import type { Grid } from '../grid/grid'
import type { PracticeController } from './controller'

export interface LoopRegion {
  /** 0-based bars, both ends included; kept while the loop is off. */
  range: { from: number; to: number } | null
  enabled: boolean
  /** Set A–B (any order); turns the loop on. */
  setRange(a: number, b: number): void
  /** On/off. On with no range: loop the bar at `positionMs` (bar 0 in the pre-roll). */
  toggle(positionMs: number): void
  clear(): void
}

/**
 * The practice page's A–B loop, Ableton style: a bar range plus an on/off switch. Turning it off
 * keeps the range; a rebuilt grid (a rhythm edit) keeps it too, clamped to the bars that exist.
 * The page's `controller.loop` is kept in step: it is what actually wraps playback.
 */
export function useLoopRegion(grid: Grid, controller: PracticeController | null): LoopRegion {
  const [chosen, setChosen] = useState<{ from: number; to: number } | null>(null)
  const [enabled, setEnabled] = useState(false)

  const last = grid.bars.length - 1
  const range =
    chosen && last >= 0 ? { from: Math.min(chosen.from, last), to: Math.min(chosen.to, last) } : null
  const from = range?.from
  const to = range?.to

  useEffect(() => {
    if (!controller) return
    if (enabled && from !== undefined && to !== undefined) controller.loop.setFromBars(grid, from, to)
    else controller.loop.clear()
  }, [controller, grid, enabled, from, to])

  const setRange = useCallback((a: number, b: number) => {
    setChosen({ from: Math.max(Math.min(a, b), 0), to: Math.max(a, b, 0) })
    setEnabled(true)
  }, [])

  const toggle = useCallback(
    (positionMs: number) => {
      if (enabled) {
        setEnabled(false)
        return
      }
      if (grid.bars.length === 0) return
      if (!chosen) {
        const bar = Math.max(grid.barAtMs(positionMs), 0)
        setChosen({ from: bar, to: bar })
      }
      setEnabled(true)
    },
    [enabled, chosen, grid],
  )

  const clear = useCallback(() => {
    setChosen(null)
    setEnabled(false)
  }, [])

  return { range, enabled, setRange, toggle, clear }
}
