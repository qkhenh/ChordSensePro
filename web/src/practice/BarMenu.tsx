import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import type { RhythmEdits, SongSection, TimeSignature } from '../api/types'
import type { Grid } from '../grid/grid'
import { useI18n } from '../i18n/context'
import { barWithBeats, editSection, meterFrom, removeSection, shiftDownbeat, startSection } from './barEdits'
import { MeterSelect } from './MeterSelect'
import { SectionEditor } from './SectionEditor'

export interface BarMenuRhythm {
  update(change: (edits: RhythmEdits) => RhythmEdits): unknown
  reset(): unknown
}

interface Props {
  grid: Grid
  /** 0-based index of the bar the menu is for. */
  bar: number
  /** Where to put the menu (viewport coordinates). */
  at: { x: number; y: number }
  /** The sections shown now (the person's, else the AI's). */
  sections: readonly SongSection[]
  durationMs: number
  rhythm: BarMenuRhythm
  onEditChord: (bar: number) => void
  onClose: () => void
}

type View = 'items' | 'beats' | 'meter' | 'section-new' | 'section-edit'

const ITEM =
  'block w-full rounded px-3 py-1.5 text-left text-sm text-slate-100 outline-none hover:bg-white/10 focus:bg-brand-purple focus:text-on-brand disabled:text-slate-500 disabled:hover:bg-transparent'
const FIELD = 'rounded-md border border-white/10 bg-panel px-2 py-1 text-sm text-white'
const BUTTON = 'rounded-md border border-white/10 bg-white/5 px-3 py-1 text-sm text-slate-100 hover:bg-white/10'
const APPLY = `${BUTTON} border-brand-purple-light bg-brand-purple font-semibold text-on-brand hover:bg-brand-purple/90`

/**
 * The bar's own menu (double-click, right-click, the ContextMenu key or Shift+F10): edit its
 * chords, move bar lines, give it another number of beats or meter, and start, rename or remove
 * a section — the "Capo way" of correcting the rhythm. Arrow keys move, Esc closes.
 */
export function BarMenu({ grid, bar: index, at, sections, durationMs, rhythm, onEditChord, onClose }: Props) {
  const { t } = useI18n()
  const m = t.practice.menu
  const bar = grid.bars[index]
  const [view, setView] = useState<View>('items')
  const [beats, setBeats] = useState(String(bar?.beatsPerBar ?? 4))
  const [meter, setMeter] = useState<TimeSignature>(bar?.meter ?? { numerator: 4, denominator: 4 })
  const box = useRef<HTMLDivElement>(null)

  const span = bar ? bar.endMs - bar.startMs : 0
  const own = bar
    ? [...sections].find((s) => Math.abs(s.start_ms - bar.startMs) < span / 2)
    : undefined
  const measured = Boolean(bar && !bar.free && bar.meter)

  const close = () => {
    onClose()
    document.querySelector<HTMLElement>(`[data-bar="${index}"]`)?.focus()
  }
  const save = (change: (edits: RhythmEdits) => RhythmEdits) => {
    rhythm.update(change)
    close()
  }
  const setSections = (next: SongSection[]) => save((e) => ({ ...e, sections: next }))

  useEffect(() => {
    if (view === 'items') box.current?.querySelector<HTMLElement>('[role="menuitem"]:not([disabled])')?.focus()
  }, [view])

  if (!bar) return null

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Escape') {
      event.preventDefault()
      close()
      return
    }
    if (view !== 'items') return
    const items = [...(box.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not([disabled])') ?? [])]
    const now = items.indexOf(document.activeElement as HTMLElement)
    const go = (i: number) => {
      event.preventDefault()
      items[(i + items.length) % items.length]?.focus()
    }
    if (event.key === 'ArrowDown') go(now + 1)
    else if (event.key === 'ArrowUp') go(now - 1)
    else if (event.key === 'Home') go(0)
    else if (event.key === 'End') go(items.length - 1)
  }

  const item = (label: string, act: () => void, enabled = true) => (
    <button type="button" role="menuitem" tabIndex={-1} disabled={!enabled} onClick={act} className={ITEM}>
      {label}
    </button>
  )

  const style = {
    left: Math.max(8, Math.min(at.x, (typeof window === 'undefined' ? at.x : window.innerWidth) - 280)),
    top: Math.max(8, at.y),
  }
  const name = t.practice.bar(index + 1, '')

  return (
    <>
      <div className="fixed inset-0 z-40" onMouseDown={close} aria-hidden="true" />
      <div
        ref={box}
        role={view === 'items' ? 'menu' : 'dialog'}
        aria-label={name}
        onKeyDown={onKeyDown}
        style={style}
        className="fixed z-50 w-64 rounded-xl border border-brand-purple-light/35 bg-panel-raised p-1 shadow-2xl"
      >
        {view === 'items' && (
          <>
            {item(m.editChord, () => {
              onClose()
              onEditChord(index)
            }, bar.chords.length > 0)}
            <hr className="my-1 border-white/10" />
            {item(m.earlier, () => save((e) => shiftDownbeat(e, -1)), measured)}
            {item(m.later, () => save((e) => shiftDownbeat(e, 1)), measured)}
            {item(m.barBeats, () => setView('beats'), measured)}
            {item(m.meterFrom, () => setView('meter'), measured)}
            <hr className="my-1 border-white/10" />
            {item(m.newSection, () => setView('section-new'), measured)}
            {item(m.editSection, () => setView('section-edit'), Boolean(own))}
            {item(m.removeSection, () => own && setSections(removeSection(sections, own.start_ms)), Boolean(own))}
            <hr className="my-1 border-white/10" />
            {item(m.resetRhythm, () => {
              rhythm.reset()
              close()
            })}
          </>
        )}

        {view === 'beats' && (
          <form
            className="flex flex-col gap-2 p-2"
            onSubmit={(event) => {
              event.preventDefault()
              const n = Number.parseInt(beats, 10)
              if (Number.isFinite(n) && n >= 1 && n <= 32) save((e) => barWithBeats(e, grid, index, n))
            }}
          >
            <label className="flex flex-col gap-1 text-xs text-slate-400">
              {m.beatsLabel}
              <input autoFocus type="number" min={1} max={32} value={beats} onChange={(e) => setBeats(e.target.value)} className={FIELD} />
            </label>
            <div className="flex justify-end gap-2">
              <button type="button" onClick={close} className={BUTTON}>
                {m.cancel}
              </button>
              <button type="submit" className={APPLY}>
                {m.apply}
              </button>
            </div>
          </form>
        )}

        {view === 'meter' && (
          <form
            className="flex flex-col gap-2 p-2"
            onSubmit={(event) => {
              event.preventDefault()
              save((e) => meterFrom(e, grid, index, meter))
            }}
          >
            <MeterSelect value={meter} onChange={setMeter} />
            <div className="flex justify-end gap-2">
              <button type="button" onClick={close} className={BUTTON}>
                {m.cancel}
              </button>
              <button type="submit" className={APPLY}>
                {m.apply}
              </button>
            </div>
          </form>
        )}

        {view === 'section-new' && (
          <SectionEditor
            label="verse"
            number={null}
            onApply={(label, number) => setSections(startSection(sections, bar.startMs, durationMs, label, number))}
            onCancel={close}
          />
        )}

        {view === 'section-edit' && own && (
          <SectionEditor
            label={own.label}
            number={own.number ?? null}
            onApply={(label, number) => setSections(editSection(sections, own.start_ms, label, number))}
            onCancel={close}
          />
        )}
      </div>
    </>
  )
}
