import { useState } from 'react'
import type { SectionLabel } from '../api/types'
import { useI18n } from '../i18n/context'

const LABELS: readonly SectionLabel[] = ['intro', 'verse', 'pre_chorus', 'chorus', 'bridge', 'solo', 'instrumental', 'outro']

const FIELD = 'rounded-md border border-white/10 bg-[#0b0b1a] px-2 py-1 text-sm text-white'
const BUTTON = 'rounded-md border border-white/10 bg-white/5 px-3 py-1 text-sm text-slate-100 hover:bg-white/10'

interface Props {
  label: SectionLabel
  number: number | null
  onApply: (label: SectionLabel, number: number | null) => void
  onCancel: () => void
}

/** A section's name from the fixed vocabulary, and an optional number ("Verse 2"). */
export function SectionEditor({ label: initialLabel, number: initialNumber, onApply, onCancel }: Props) {
  const { t } = useI18n()
  const [label, setLabel] = useState<SectionLabel>(initialLabel)
  const [number, setNumber] = useState(initialNumber === null ? '' : String(initialNumber))
  const parsed = Number.parseInt(number, 10)
  return (
    <form
      className="flex flex-col gap-2 p-2"
      onSubmit={(event) => {
        event.preventDefault()
        onApply(label, Number.isFinite(parsed) && parsed >= 1 ? parsed : null)
      }}
    >
      <label className="flex flex-col gap-1 text-xs text-slate-400">
        {t.practice.menu.sectionLabel}
        <select autoFocus value={label} onChange={(e) => setLabel(e.target.value as SectionLabel)} className={FIELD}>
          {LABELS.map((l) => (
            <option key={l} value={l}>
              {t.practice.sections[l]}
            </option>
          ))}
        </select>
      </label>
      <label className="flex flex-col gap-1 text-xs text-slate-400">
        {t.practice.menu.sectionNumber}
        <input type="number" min={1} max={99} value={number} onChange={(e) => setNumber(e.target.value)} className={FIELD} />
      </label>
      <div className="flex justify-end gap-2">
        <button type="button" onClick={onCancel} className={BUTTON}>
          {t.practice.menu.cancel}
        </button>
        <button type="submit" className={`${BUTTON} border-brand-purple-light bg-brand-purple font-semibold text-white hover:bg-brand-purple/90`}>
          {t.practice.menu.apply}
        </button>
      </div>
    </form>
  )
}
