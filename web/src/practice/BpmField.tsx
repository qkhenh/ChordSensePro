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

const BUTTON = 'rounded-md bg-slate-700 px-2 py-0.5 text-slate-100 hover:bg-slate-600 disabled:opacity-40'

/** BPM by −/+ (Shift: 0.1), the wheel, a vertical drag (1 BPM per 4 px), typing or Tap. */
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
      <button type="button" aria-label={m.bpmDown} disabled={readOnly} onClick={(e) => step(-1, e.shiftKey)} className={BUTTON}>
        −
      </button>
      <input
        type="text"
        inputMode="decimal"
        aria-label="BPM"
        readOnly={readOnly}
        title={readOnly ? readOnlyHint : undefined}
        value={draft ?? String(value)}
        onChange={(event) => !readOnly && setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => event.key === 'Enter' && commit()}
        onWheel={(event) => {
          if (event.deltaY !== 0) step(event.deltaY < 0 ? 1 : -1, event.shiftKey)
        }}
        className="w-14 rounded border border-slate-600 bg-slate-900 px-1.5 py-0.5 text-center font-mono text-sm font-semibold text-white read-only:text-slate-300"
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
      <button type="button" aria-label={m.bpmUp} disabled={readOnly} onClick={(e) => step(1, e.shiftKey)} className={BUTTON}>
        +
      </button>
      {!readOnly && (
        <button type="button" onClick={onTap} className={BUTTON}>
          {m.tap}
        </button>
      )}
    </span>
  )
}
