import { afterEach, describe, expect, it } from 'vitest'
import { DARK_WAVE_COLORS, readWaveColors } from './waveColors'

afterEach(() => {
  document.body.innerHTML = ''
})

describe('readWaveColors', () => {
  it('uses the dark palette when the page defines no wave colours', () => {
    const element = document.createElement('div')
    document.body.append(element)
    expect(readWaveColors(element)).toEqual(DARK_WAVE_COLORS)
  })

  it('takes every colour the theme defines as a CSS variable', () => {
    const element = document.createElement('div')
    element.style.setProperty('--wave-bg', '#f8fafc')
    element.style.setProperty('--wave-fg', '#334155')
    element.style.setProperty('--wave-playhead', '#0e7490')
    document.body.append(element)
    const colors = readWaveColors(element)
    expect(colors.background).toBe('#f8fafc')
    expect(colors.wave).toBe('#334155')
    expect(colors.playhead).toBe('#0e7490')
    expect(colors.rulerText).toBe(DARK_WAVE_COLORS.rulerText) // not defined: the default stays
  })
})
