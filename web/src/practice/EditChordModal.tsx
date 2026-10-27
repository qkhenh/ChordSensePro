import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import type { ChordEvent, ChordLabel } from '../api/types'
import { formatChord } from '../format/chord'
import { equivalents } from '../harmony/equivalents'
import type { KeyRef } from '../harmony/pitch'
import { SHARP_ROOTS } from '../harmony/pitch'
import { spellRoot } from '../harmony/spell'
import { chordSymbol, InvalidSymbol, parseSymbol } from '../harmony/symbol'
import { useI18n } from '../i18n/context'

const QUALITIES: ChordLabel['quality'][] = ['major', 'minor', 'dominant', 'diminished', 'suspended']
const EXTENSIONS: ChordLabel['extension'][] = [
  'none', 'b5', '#5', 'maj7', 'min7', 'dom7', 'add9', 'b9', 'nat9', '#9', 'nat11', '#11', 'nat13', 'b13', 'alt',
]
const FOCUSABLE = 'button:not([disabled]), input, select, [href], [tabindex]:not([tabindex="-1"])'

interface Props {
  /** The chords of the bar that was opened (one or more). */
  events: readonly ChordEvent[]
  keyRef: KeyRef
  onApply(eventId: string, chord: ChordLabel): void
  onReset(eventId: string): void
  onClose(): void
}

/**
 * Change a chord (4.4): pick an equivalent, build one from the pickers, or type a symbol. Nothing
 * is saved from here; the page decides where an edit goes.
 */
export function EditChordModal({ events, keyRef, onApply, onReset, onClose }: Props) {
  const { t } = useI18n()
  const dialog = useRef<HTMLDivElement>(null)
  const [index, setIndex] = useState(0)

  useEffect(() => {
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    dialog.current?.querySelector<HTMLElement>(FOCUSABLE)?.focus()
    return () => opener?.focus()
  }, [])

  const keep = (event: KeyboardEvent) => {
    if (event.key === 'Escape') {
      event.stopPropagation()
      onClose()
    } else if (event.key === 'Tab' && dialog.current) {
      const items = [...dialog.current.querySelectorAll<HTMLElement>(FOCUSABLE)]
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault()
        last.focus()
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }
  }

  const event = events[index]
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div
        ref={dialog}
        role="dialog"
        aria-modal="true"
        aria-label={t.practice.edit.title}
        onKeyDown={keep}
        className="max-h-full w-full max-w-lg space-y-4 overflow-y-auto rounded-xl border border-white/10 bg-slate-900 p-5 text-slate-100"
      >
        <h3 className="font-display text-lg font-semibold">{t.practice.edit.title}</h3>
        {events.length > 1 && (
          <div role="group" aria-label={t.practice.edit.which} className="flex gap-2">
            {events.map((e, i) => (
              <button
                key={e.event_id}
                type="button"
                aria-pressed={i === index}
                onClick={() => setIndex(i)}
                className="rounded-md border border-white/10 px-2 py-1 text-sm aria-pressed:border-brand-purple-light aria-pressed:bg-brand-purple/40"
              >
                {formatChord(e, 'precise', 'pop', keyRef)}
              </button>
            ))}
          </div>
        )}
        <Editor key={event.event_id} event={event} keyRef={keyRef} onApply={onApply} onReset={onReset} onClose={onClose} />
      </div>
    </div>
  )
}

function Editor({ event, keyRef, onApply, onReset, onClose }: Omit<Props, 'events'> & { event: ChordEvent }) {
  const { t } = useI18n()
  const [draft, setDraft] = useState<ChordLabel>(event.chord)
  const [text, setText] = useState(() => formatChord(event, 'precise', 'pop', keyRef))
  const [invalid, setInvalid] = useState(false)
  const suggestions = useMemo(() => equivalents(event.chord), [event.chord])
  const name = (chord: ChordLabel) => formatChord({ chord, symbol: chordSymbol(chord) }, 'precise', 'pop', keyRef)

  const pick = (next: ChordLabel) => {
    setDraft(next)
    setText(name(next))
    setInvalid(false)
  }
  const type = (value: string) => {
    setText(value)
    try {
      setDraft(parseSymbol(value))
      setInvalid(false)
    } catch (error) {
      if (!(error instanceof InvalidSymbol)) throw error
      setInvalid(true)
    }
  }

  const group = (match: 'exact' | 'partial') => {
    const items = suggestions.filter((s) => s.match === match)
    if (items.length === 0) return null
    return (
      <div role="group" aria-label={t.practice.edit[match]} className="space-y-1">
        <p className="text-xs uppercase tracking-wide text-slate-400">{t.practice.edit[match]}</p>
        <div className="flex flex-wrap gap-2">
          {items.map((s) => (
            <button
              key={chordSymbol(s.chord)}
              type="button"
              onClick={() => onApply(event.event_id, s.chord)}
              className="rounded-md border border-white/10 px-2 py-1 text-sm hover:bg-white/10"
            >
              {name(s.chord)}
              {s.missing.length > 0 && (
                <span className="ml-1 text-xs text-slate-400">
                  · {s.missing.map((m) => (m === '3rd' ? t.practice.edit.missing3 : t.practice.edit.missing5)).join(', ')}
                </span>
              )}
            </button>
          ))}
        </div>
      </div>
    )
  }

  const select = <T extends string>(label: string, value: T, options: readonly T[], show: (v: T) => string, change: (v: T) => void) => (
    <label className="flex flex-col gap-1 text-xs text-slate-400">
      {label}
      <select
        value={value}
        onChange={(e) => change(e.target.value as T)}
        className="rounded-md border border-white/10 bg-slate-800 px-2 py-1 text-sm text-slate-100"
      >
        {options.map((o) => (
          <option key={o} value={o}>
            {show(o)}
          </option>
        ))}
      </select>
    </label>
  )

  return (
    <div className="space-y-4">
      {group('exact')}
      {group('partial')}

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {select(t.practice.edit.root, draft.root, SHARP_ROOTS, (r) => spellRoot(r, keyRef), (root) => pick({ ...draft, root, bass: draft.bass === root ? null : draft.bass }))}
        {select(t.practice.edit.quality, draft.quality, QUALITIES, (q) => q, (quality) => pick({ ...draft, quality }))}
        {select(t.practice.edit.extension, draft.extension, EXTENSIONS, (e) => e, (extension) => pick({ ...draft, extension }))}
        {select(
          t.practice.edit.bass,
          draft.bass ?? '',
          ['', ...SHARP_ROOTS.filter((r) => r !== draft.root)],
          (b) => (b === '' ? t.practice.edit.noBass : spellRoot(b, keyRef)),
          (bass) => pick({ ...draft, bass: bass === '' ? null : (bass as ChordLabel['root']) }),
        )}
      </div>

      <label className="flex flex-col gap-1 text-xs text-slate-400">
        {t.practice.edit.custom}
        <input
          value={text}
          onChange={(e) => type(e.target.value)}
          aria-invalid={invalid}
          className="rounded-md border border-white/10 bg-slate-800 px-2 py-1 text-base text-slate-100"
        />
      </label>
      {invalid && (
        <p role="alert" className="text-sm text-red-300">
          {t.practice.edit.invalid}
        </p>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          {event.is_user_edited && (
            <button type="button" onClick={() => onReset(event.event_id)} className="text-sm underline">
              {t.practice.edit.reset}
            </button>
          )}
        </div>
        <div className="flex gap-2">
          <button type="button" onClick={onClose} className="rounded-md border border-white/10 px-3 py-1.5 text-sm hover:bg-white/10">
            {t.practice.edit.cancel}
          </button>
          <button
            type="button"
            disabled={invalid}
            onClick={() => onApply(event.event_id, draft)}
            className="rounded-md bg-brand-purple px-3 py-1.5 text-sm font-semibold text-white disabled:opacity-40"
          >
            {t.practice.edit.apply}
          </button>
        </div>
      </div>
    </div>
  )
}
