/** Shared looks of the practice header (system colours: purple = on, cyan = now playing). */

/** A square icon button; `aria-pressed` / `aria-checked` / `aria-expanded` light it purple. */
export const ICON_BUTTON =
  'inline-flex h-8 min-w-8 items-center justify-center gap-1 rounded-lg border border-transparent px-1.5 text-xs font-semibold text-slate-300 hover:bg-white/10 hover:text-white disabled:opacity-40 aria-pressed:border-brand-purple-light/60 aria-pressed:bg-brand-purple/25 aria-pressed:text-white aria-checked:border-brand-purple-light/60 aria-checked:bg-brand-purple/25 aria-checked:text-white aria-expanded:bg-white/10 [&>svg]:size-[18px]'

/** A text choice inside a popover (Cơ bản / Chi tiết, 0.75×…); `aria-pressed` = chosen. */
export const CHOICE =
  'rounded-md border border-white/10 bg-white/5 px-2 py-1 text-xs text-slate-200 hover:bg-white/10 disabled:opacity-40 aria-pressed:border-brand-purple-light aria-pressed:bg-brand-purple aria-pressed:text-white'

/** A heading inside a popover. */
export const POPOVER_HEADING = 'mb-1.5 text-[11px] font-semibold tracking-wider text-brand-purple-light uppercase'
