import { useRef, type PointerEvent as ReactPointerEvent } from 'react'
import type { Transport } from '../transport/types'

interface Drag {
  pointer: number
  startX: number
  startMs: number
  /** Where the view is centred now; the strip draws this instead of the song position. */
  atMs: number
  wasPlaying: boolean
}

interface Options {
  transport: Transport | null
  durationMs: number
  /** Pixels per millisecond of the strip as drawn now. */
  pxPerMs: () => number
  onSeek: (ms: number) => void
}

/**
 * Drag the strip sideways to scrub: the song pauses while the view follows the pointer, and on
 * release it seeks there and plays on if it was playing. Nothing here renders React.
 */
export function useWaveDrag({ transport, durationMs, pxPerMs, onSeek }: Options) {
  const drag = useRef<Drag | null>(null)
  const clamp = (ms: number) => Math.round(Math.min(Math.max(ms, 0), durationMs))

  const onPointerDown = (event: ReactPointerEvent<HTMLElement>) => {
    if (!transport || event.button > 0) return
    const wasPlaying = transport.state === 'playing'
    if (wasPlaying) transport.pause()
    const at = transport.currentTimeMs()
    drag.current = { pointer: event.pointerId, startX: event.clientX, startMs: at, atMs: at, wasPlaying }
    event.currentTarget.setPointerCapture?.(event.pointerId)
  }

  const onPointerMove = (event: ReactPointerEvent<HTMLElement>) => {
    const d = drag.current
    if (!d || d.pointer !== event.pointerId) return
    // dragging the wave to the right brings earlier music under the playhead
    d.atMs = clamp(d.startMs - (event.clientX - d.startX) / pxPerMs())
  }

  const finish = (event: ReactPointerEvent<HTMLElement>, seek: boolean) => {
    const d = drag.current
    if (!d || d.pointer !== event.pointerId) return
    drag.current = null
    if (seek) onSeek(d.atMs)
    if (d.wasPlaying) void transport?.play().catch(() => {})
  }

  return {
    /** The view's centre while dragging, else null (follow the song). */
    draggingAt: () => drag.current?.atMs ?? null,
    handlers: {
      onPointerDown,
      onPointerMove,
      onPointerUp: (event: ReactPointerEvent<HTMLElement>) => finish(event, true),
      onPointerCancel: (event: ReactPointerEvent<HTMLElement>) => finish(event, false),
    },
  }
}
