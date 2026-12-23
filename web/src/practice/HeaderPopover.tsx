import { useEffect, useId, useRef, type ReactNode } from 'react'
import { ICON_BUTTON } from './headerStyles'

interface Props {
  /** A Lucide icon element, or short text where no icon says it plainly. */
  icon: ReactNode
  label: string
  open: boolean
  onOpenChange: (open: boolean) => void
  children: ReactNode
  /** Shown beside the icon on the button (e.g. the current speed "1×"). */
  badge?: ReactNode
}

/**
 * An icon button in the header that opens a small panel under it. Esc or a press outside closes
 * it and gives focus back to the button; the header keeps at most one open.
 */
export function HeaderPopover({ icon, label, open, onOpenChange, children, badge }: Props) {
  const id = useId()
  const box = useRef<HTMLSpanElement>(null)
  const button = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const outside = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) onOpenChange(false)
    }
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open, onOpenChange])

  return (
    <span
      ref={box}
      className="relative inline-flex"
      onKeyDown={(event) => {
        // on the icon or anywhere inside the panel
        if (event.key !== 'Escape' || !open) return
        event.stopPropagation()
        onOpenChange(false)
        button.current?.focus()
      }}
    >
      <button
        ref={button}
        type="button"
        aria-label={label}
        title={label}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => onOpenChange(!open)}
        className={ICON_BUTTON}
      >
        {icon}
        {badge}
      </button>
      {open && (
        <div
          id={id}
          role="dialog"
          aria-label={label}
          className="absolute top-full right-0 z-40 mt-2 w-64 rounded-xl border border-brand-purple-light/35 bg-panel-raised p-3 text-sm text-slate-200 shadow-2xl"
        >
          {children}
        </div>
      )}
    </span>
  )
}
