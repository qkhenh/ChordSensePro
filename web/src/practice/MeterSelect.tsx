import type { TimeSignature } from '../api/types'
import { useI18n } from '../i18n/context'

const METERS: readonly TimeSignature[] = [
  { numerator: 2, denominator: 4 },
  { numerator: 3, denominator: 4 },
  { numerator: 4, denominator: 4 },
  { numerator: 5, denominator: 4 },
  { numerator: 6, denominator: 8 },
  { numerator: 7, denominator: 8 },
  { numerator: 12, denominator: 8 },
]

const nameOf = (m: TimeSignature) => `${m.numerator}/${m.denominator}`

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
      className="rounded-md bg-teal-500 px-2 py-0.5 text-sm font-semibold text-teal-950 disabled:bg-slate-700 disabled:text-slate-300"
    >
      {options.map((m) => (
        <option key={nameOf(m)} value={nameOf(m)}>
          {nameOf(m)}
        </option>
      ))}
    </select>
  )
}
