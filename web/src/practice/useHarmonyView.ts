import { useState } from 'react'
import type { ChordStyle } from '../format/chord'

const STYLE_KEY = 'chordsense.chordStyle'
const HARMONY_KEY = 'chordsense.showHarmony'

function read<T>(key: string, parse: (stored: string | null) => T): T {
  try {
    return parse(localStorage.getItem(key))
  } catch {
    return parse(null) // storage blocked: the choice just will not survive a reload
  }
}

function write(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    /* see above */
  }
}

export interface HarmonyView {
  style: ChordStyle
  showHarmony: boolean
  setStyle: (style: ChordStyle) => void
  setShowHarmony: (show: boolean) => void
}

/** Pop / jazz notation and the Roman-numeral line (4.3), remembered on this device. Display only. */
export function useHarmonyView(): HarmonyView {
  const [style, setStyleState] = useState<ChordStyle>(() => read(STYLE_KEY, (s) => (s === 'jazz' ? 'jazz' : 'pop')))
  const [showHarmony, setShowState] = useState(() => read(HARMONY_KEY, (s) => s === 'true'))
  return {
    style,
    showHarmony,
    setStyle: (next) => {
      setStyleState(next)
      write(STYLE_KEY, next)
    },
    setShowHarmony: (next) => {
      setShowState(next)
      write(HARMONY_KEY, String(next))
    },
  }
}
