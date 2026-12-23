/** Colours of the waveform canvas. A canvas cannot use CSS classes, so the theme passes them as CSS variables. */
export interface WaveColors {
  background: string
  wave: string
  rulerText: string
  barLine: string
  pulseLine: string
  labelBg: string
  labelText: string
  playhead: string
}

export const DARK_WAVE_COLORS: WaveColors = {
  background: '#0b0b1a',
  wave: '#cbd5e1',
  rulerText: '#94a3b8',
  barLine: 'rgba(148, 163, 184, 0.45)',
  pulseLine: 'rgba(148, 163, 184, 0.14)',
  labelBg: 'rgba(124, 58, 237, 0.85)', // brand purple
  labelText: '#ffffff',
  playhead: '#67e8f9', // brand cyan light: now playing
}

const VARIABLES: Record<keyof WaveColors, string> = {
  background: '--wave-bg',
  wave: '--wave-fg',
  rulerText: '--wave-ruler',
  barLine: '--wave-bar-line',
  pulseLine: '--wave-pulse-line',
  labelBg: '--wave-label-bg',
  labelText: '--wave-label-text',
  playhead: '--wave-playhead',
}

/** The wave colours in effect for `element`; a variable the theme does not define keeps the dark colour. */
export function readWaveColors(element: Element): WaveColors {
  const style = getComputedStyle(element)
  const colors = { ...DARK_WAVE_COLORS }
  for (const name of Object.keys(VARIABLES) as (keyof WaveColors)[]) {
    const value = style.getPropertyValue(VARIABLES[name]).trim()
    if (value) colors[name] = value
  }
  return colors
}
