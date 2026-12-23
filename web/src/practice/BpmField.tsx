import { useRef, useState } from 'react'
import { useI18n } from '../i18n/context'

const PX_PER_BPM = 4

interface Props {
  value: number
  onChange: (bpm: number) => void
  onTap: () => void
  /** Song mode: the tempo comes from the song; the field explains why it cannot be typed in. */
  readOnly?: boolean
  readOnlyHint?: string
}

const BUTTON =
  'inline-flex h-8 items-center rounded-lg border border-white/10 bg-white/5 px-2 text-xs font-semibold text-slate-200 hover:bg-white/10 disabled:opacity-40'

/** BPM by ↑/↓ or the wheel (Shift: 0.1), a vertical drag (1 BPM per 4 px), typing or Tap. */
export function BpmField({ value, onChange, onTap, readOnly = false, readOnlyHint }: Props) {
  const { t } = useI18n()
  const [draft, setDraft] = useState<string | null>(null)
  const drag = useRef<{ pointer: number; startY: number; startValue: number } | null>(null)

  const step = (direction: 1 | -1, fine: boolean) => {
    if (!readOnly) onChange(Math.round((value + direction * (fine ? 0.1 : 1)) * 10) / 10)
  }
  const commit = () => {
    if (draft === null) return
    const parsed = Number.parseFloat(draft.replace(',', '.'))
    if (Number.isFinite(parsed)) onChange(parsed)
    setDraft(null)
  }
  const m = t.practice.metronome

  return (
    <span className="flex items-center gap-1">
      <input
        type="text"
        inputMode="decimal"
        aria-label="BPM"
        readOnly={readOnly}
        title={readOnly ? readOnlyHint : undefined}
        value={draft ?? String(value)}
        onChange={(event) => !readOnly && setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === 'Enter') commit()
          else if (event.key === 'ArrowUp' || event.key === 'ArrowDown') {
            event.preventDefault()
            setDraft(null)
            step(event.key === 'ArrowUp' ? 1 : -1, event.shiftKey)
          }
        }}
        onWheel={(event) => {
          if (event.deltaY !== 0) step(event.deltaY < 0 ? 1 : -1, event.shiftKey)
        }}
        className="w-12 bg-transparent text-center font-mono text-sm font-semibold text-white outline-none read-only:text-slate-300"
      />
      <span
        aria-label={m.bpmDrag}
        title={m.bpmDrag}
        className="cursor-ns-resize select-none px-0.5 text-slate-400"
        onPointerDown={(event) => {
          if (readOnly) return
          drag.current = { pointer: event.pointerId, startY: event.clientY, startValue: value }
          event.currentTarget.setPointerCapture?.(event.pointerId)
        }}
        onPointerMove={(event) => {
          const d = drag.current
          if (!d || d.pointer !== event.pointerId) return
          const delta = Math.trunc((d.startY - event.clientY) / PX_PER_BPM)
          onChange(Math.round((d.startValue + delta) * 10) / 10)
        }}
        onPointerUp={() => {
          drag.current = null
        }}
        onPointerCancel={() => {
          drag.current = null
        }}
      >
        ⇕
      </span>
      {!readOnly && (
        <button type="button" onClick={onTap} className={BUTTON}>
          {m.tap}
        </button>
      )}
    </span>
  )
}
