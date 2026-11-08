import type { TimeSignature } from '../api/types'
import { useI18n } from '../i18n/context'
import { METERS, meterName as nameOf } from './meters'

interface Props {
  value: TimeSignature
  onChange: (meter: TimeSignature) => void
  disabled?: boolean
  title?: string
}

/** The common meters, plus the current one when the song is in something rarer (9/8…). */
export function MeterSelect({ value, onChange, disabled = false, title }: Props) {
  const { t } = useI18n()
  const options = METERS.some((m) => nameOf(m) === nameOf(value)) ? METERS : [...METERS, value]
  return (
    <select
      aria-label={t.practice.metronome.meter}
      value={nameOf(value)}
      disabled={disabled}
      title={title}
      onChange={(event) => {
        const chosen = options.find((m) => nameOf(m) === event.target.value)
        if (chosen) onChange(chosen)
      }}
      className="rounded-md border border-white/10 bg-[#0b0b1a] px-2 py-0.5 text-sm font-semibold text-white disabled:text-slate-400"
    >
      {options.map((m) => (
        <option key={nameOf(m)} value={nameOf(m)}>
          {nameOf(m)}
        </option>
      ))}
    </select>
  )
}
