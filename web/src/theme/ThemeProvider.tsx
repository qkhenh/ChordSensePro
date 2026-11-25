import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { ThemeContext, THEMES, type Theme, type ThemeValue } from './context'

/** Also read by the inline script in index.html, which applies the theme before the first paint. */
export const THEME_STORAGE_KEY = 'chordsense.theme'

function systemTheme(): Theme {
  try {
    return typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

// localStorage can be missing or throw (private mode, blocked site data).
function readStored(): Theme {
  try {
    const stored = localStorage.getItem(THEME_STORAGE_KEY)
    return THEMES.find((t) => t === stored) ?? systemTheme()
  } catch {
    return systemTheme()
  }
}

function store(theme: Theme) {
  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme)
  } catch {
    /* the choice simply will not survive a reload */
  }
}

/** The colour theme of the whole app: `data-theme` on <html> switches the CSS tokens in index.css. */
export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>(readStored)

  useEffect(() => {
    const root = document.documentElement
    root.dataset.theme = theme
    root.style.colorScheme = theme // native controls and scrollbars follow
  }, [theme])

  const value = useMemo<ThemeValue>(() => {
    const setTheme = (next: Theme) => {
      store(next)
      setThemeState(next)
    }
    return { theme, setTheme, toggle: () => setTheme(theme === 'dark' ? 'light' : 'dark') }
  }, [theme])
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}
