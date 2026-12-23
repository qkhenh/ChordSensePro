import { useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'

export type BraceMode = 'create' | 'start' | 'end' | 'move'

/** Below this many pixels a press is a click (seek), not a drag. */
const DRAG_PX = 4

interface Options {
  /** Bar index under a viewport x (clamped to the song). */
  barAt: (clientX: number) => number
  /** Song position under a viewport x. */
  msAt: (clientX: number) => number
  range: { from: number; to: number } | null
  lastBar: number
  onRange: (from: number, to: number) => void
  onClick: (ms: number) => void
}

interface Drag {
  mode: BraceMode
  pointer: number
  startX: number
  startBar: number
  moved: boolean
}

/**
 * Pointer logic of the loop brace: drag on the track to make one, drag an end to move it, drag
 * the brace to slide it (keeping its length); a press that does not move is a click. While
 * dragging, `preview` holds the range to draw; the range is reported once, on release.
 */
export function useBraceDrag({ barAt, msAt, range, lastBar, onRange, onClick }: Options) {
  const drag = useRef<Drag | null>(null)
  const [preview, setPreview] = useState<{ from: number; to: number } | null>(null)

  const rangeFor = (d: Drag, clientX: number): { from: number; to: number } | null => {
    const bar = barAt(clientX)
    if (d.mode === 'create') return { from: Math.min(d.startBar, bar), to: Math.max(d.startBar, bar) }
    if (!range) return null
    if (d.mode === 'start') return { from: Math.min(bar, range.to), to: Math.max(bar, range.to) }
    if (d.mode === 'end') return { from: Math.min(range.from, bar), to: Math.max(range.from, bar) }
    const length = range.to - range.from
    const from = Math.min(Math.max(range.from + bar - d.startBar, 0), lastBar - length)
    return { from, to: from + length }
  }

  const begin = (mode: BraceMode) => (event: ReactPointerEvent<HTMLElement>) => {
    if (event.button > 0) return
    event.stopPropagation()
    drag.current = { mode, pointer: event.pointerId, startX: event.clientX, startBar: barAt(event.clientX), moved: false }
    event.currentTarget.setPointerCapture?.(event.pointerId)
  }

  const move = (event: ReactPointerEvent<HTMLElement>) => {
    const d = drag.current
    if (!d || d.pointer !== event.pointerId) return
    if (Math.abs(event.clientX - d.startX) >= DRAG_PX) d.moved = true
    if (d.moved) setPreview(rangeFor(d, event.clientX))
  }

  const end = (event: ReactPointerEvent<HTMLElement>) => {
    const d = drag.current
    if (!d || d.pointer !== event.pointerId) return
    drag.current = null
    setPreview(null)
    const moved = d.moved || Math.abs(event.clientX - d.startX) >= DRAG_PX
    if (!moved) {
      if (d.mode === 'create') onClick(msAt(d.startX))
      return
    }
    const next = rangeFor(d, event.clientX)
    if (next) onRange(next.from, next.to)
  }

  const handlers = (mode: BraceMode) => ({
    onPointerDown: begin(mode),
    onPointerMove: move,
    onPointerUp: end,
    onPointerCancel: () => {
      drag.current = null
      setPreview(null)
    },
  })

  return { preview, handlers }
}
