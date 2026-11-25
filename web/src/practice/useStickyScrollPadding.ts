import { useEffect, type RefObject } from 'react'

/**
 * While `header` is a sticky header, the page's scroll padding equals its height, so that
 * scrollIntoView (the grid keeps the row being played on screen) never hides a row under it.
 */
export function useStickyScrollPadding(header: RefObject<HTMLElement | null>, gapPx = 8) {
  useEffect(() => {
    const element = header.current
    if (!element) return
    const root = document.documentElement
    const update = () => {
      const sticky = getComputedStyle(element).position === 'sticky'
      root.style.scrollPaddingTop = sticky ? `${Math.ceil(element.getBoundingClientRect().height) + gapPx}px` : ''
    }
    update()
    const watch = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(update)
    watch?.observe(element)
    window.addEventListener('resize', update) // the header becomes sticky only from the md breakpoint
    return () => {
      watch?.disconnect()
      window.removeEventListener('resize', update)
      root.style.scrollPaddingTop = ''
    }
  }, [header, gapPx])
}
