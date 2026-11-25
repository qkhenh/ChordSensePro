import { createContext, useContext } from 'react'

export type Theme = 'dark' | 'light'
export const THEMES: readonly Theme[] = ['dark', 'light']

export interface ThemeValue {
  theme: Theme
  setTheme(theme: Theme): void
  toggle(): void
}

// Dark without a provider, so a component rendered alone (unit tests) keeps the original look.
export const ThemeContext = createContext<ThemeValue>({ theme: 'dark', setTheme: () => {}, toggle: () => {} })

export const useTheme = () => useContext(ThemeContext)
