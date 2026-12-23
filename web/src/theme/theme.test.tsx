import { act, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useTheme } from './context'
import { ThemeProvider } from './ThemeProvider'

function Probe() {
  const { theme, toggle } = useTheme()
  return (
    <button type="button" onClick={toggle}>
      {theme}
    </button>
  )
}

function stubSystemTheme(light: boolean) {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: query === '(prefers-color-scheme: light)' ? light : false,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }))
}

afterEach(() => {
  vi.unstubAllGlobals()
  delete document.documentElement.dataset.theme
})

describe('ThemeProvider', () => {
  it('starts dark when nothing is stored and the system does not ask for light', () => {
    render(<ThemeProvider><Probe /></ThemeProvider>)
    expect(screen.getByRole('button')).toHaveTextContent('dark')
    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('follows a light system preference when nothing is stored', () => {
    stubSystemTheme(true)
    render(<ThemeProvider><Probe /></ThemeProvider>)
    expect(document.documentElement.dataset.theme).toBe('light')
  })

  it('prefers the stored choice over the system preference', () => {
    stubSystemTheme(true)
    localStorage.setItem('chordsense.theme', 'dark')
    render(<ThemeProvider><Probe /></ThemeProvider>)
    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('ignores an unknown stored value', () => {
    localStorage.setItem('chordsense.theme', 'sepia')
    render(<ThemeProvider><Probe /></ThemeProvider>)
    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('toggles, stores the choice and tells the browser which colour scheme the page uses', () => {
    render(<ThemeProvider><Probe /></ThemeProvider>)
    act(() => screen.getByRole('button').click())
    expect(document.documentElement.dataset.theme).toBe('light')
    expect(document.documentElement.style.colorScheme).toBe('light')
    expect(localStorage.getItem('chordsense.theme')).toBe('light')
  })

  it('still toggles when the storage throws', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    render(<ThemeProvider><Probe /></ThemeProvider>)
    act(() => screen.getByRole('button').click())
    expect(document.documentElement.dataset.theme).toBe('light')
    vi.restoreAllMocks()
  })
})
