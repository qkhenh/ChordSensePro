import { useImperativeHandle, useLayoutEffect, useRef, type Ref } from 'react'
import type { BeatLightsHandle } from './useMetronome'

const LIGHT = 'h-2 w-2 rounded-full bg-white/15 data-[accent=true]:bg-brand-purple-light/70 data-[current=true]:bg-brand-cyan-light'

interface Props {
  /** Lights shown before the first click: the pulses of the meter in use. */
  pulses: number
  accents: readonly number[]
  label: string
  handle: Ref<BeatLightsHandle | null>
}

/**
 * One light per pulse of the bar being clicked, accents purple and the current pulse cyan. The
 * metronome lights them through `handle` straight in the DOM: React never renders per beat, and
 * it never owns the lights (so a re-render cannot undo what the metronome lit).
 */
export function BeatLights({ pulses, accents, label, handle }: Props) {
  const box = useRef<HTMLSpanElement>(null)
  const shape = useRef('')

  const layout = (count: number, accented: readonly number[]) => {
    const element = box.current
    if (!element) return
    const key = `${count}:${accented.join(',')}`
    if (key === shape.current) return
    shape.current = key
    element.replaceChildren(
      ...Array.from({ length: count }, (_, i) => {
        const light = document.createElement('i')
        light.className = LIGHT
        light.dataset.accent = String(accented.includes(i))
        light.dataset.current = 'false'
        return light
      }),
    )
  }

  useLayoutEffect(() => layout(pulses, accents)) // every render: a no-op unless the meter changed

  useImperativeHandle(
    handle,
    () => ({
      light({ pulse, pulses: count, accents: accented }) {
        layout(count, accented)
        const lights = box.current?.children
        if (!lights) return
        for (let i = 0; i < lights.length; i++) {
          ;(lights[i] as HTMLElement).dataset.current = String(i === pulse)
        }
      },
    }),
    [],
  )

  return <span ref={box} role="img" aria-label={label} data-testid="beat-lights" className="flex items-center gap-1" />
}
