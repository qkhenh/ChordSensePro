import { memo, useCallback, useEffect, useMemo, useRef, type PointerEvent, type Ref } from 'react'
import type { ChordEvent } from '../api/types'
import { formatChord, type ChordMode, type ChordStyle } from '../format/chord'
import { barSlots } from '../grid/barLayout'
import type { Bar, BarChord, Grid } from '../grid/grid'
import { describeHarmony, type HarmonyInfo } from '../harmony/describe'
import type { KeyRef } from '../harmony/pitch'
import { useI18n } from '../i18n/context'

const BARS_PER_ROW = 4

interface CellProps {
  bar: Bar
  /** The bar is the same as the one before it (same chords at the same places): show "%". */
  repeat: boolean
  mode: ChordMode
  style: ChordStyle
  /** The song's key: chords are spelled for it and, with `showHarmony`, given a Roman numeral. */
  keyRef: KeyRef | undefined
  showHarmony: boolean
  inLoop: boolean
  label: (n: number, chords: string) => string
  onActivate: (index: number, shift: boolean) => void
}

/** What a cell shows for its chords: the names and, when asked for, their harmony. */
function cellText({ bar, mode, style, keyRef, showHarmony }: CellProps): { names: string[]; harmony: (HarmonyInfo | null)[] } {
  return {
    names: bar.chords.map((c) => formatChord(c.event, mode, style, keyRef)),
    harmony: bar.chords.map((c) => (showHarmony && keyRef ? describeHarmony(c.event.chord, keyRef) : null)),
  }
}

/** Where in its bar something at `ms` sits, as a CSS percentage. */
const at = (bar: Bar, ms: number) => {
  const span = bar.endMs - bar.startMs
  return span > 0 ? Math.round(((ms - bar.startMs) / span) * 10_000) / 100 : 0
}

const sameChord = (a: ChordEvent, b: ChordEvent) =>
  a.symbol === b.symbol &&
  a.chord.root === b.chord.root &&
  a.chord.quality === b.chord.quality &&
  a.chord.extension === b.chord.extension &&
  a.chord.bass === b.chord.bass

/** `b` repeats `a`: the same chords at the same places in a bar of the same meter. */
function repeats(a: Bar, b: Bar): boolean {
  if (a.free || b.free || b.chords.length === 0 || a.chords.length !== b.chords.length || b.meterChange) return false
  return a.chords.every((c: BarChord, i) => {
    const d = b.chords[i]
    return sameChord(c.event, d.event) && Math.abs(at(a, c.fromMs) - at(b, d.fromMs)) < 2
  })
}

/** A rebuilt grid has new bar objects; a cell is the same while what it draws is. */
function sameBar(a: Bar, b: Bar): boolean {
  return (
    a === b ||
    (a.index === b.index &&
      a.startMs === b.startMs &&
      a.endMs === b.endMs &&
      a.free === b.free &&
      a.meterChange === b.meterChange &&
      a.meter?.numerator === b.meter?.numerator &&
      a.meter?.denominator === b.meter?.denominator &&
      a.section?.label === b.section?.label &&
      a.section?.number === b.section?.number &&
      a.section?.letter === b.section?.letter &&
      a.pulsesMs.length === b.pulsesMs.length &&
      a.pulsesMs.every((p, i) => p === b.pulsesMs[i]) &&
      a.chords.length === b.chords.length &&
      a.chords.every((c, i) => c.event === b.chords[i].event && c.startsHere === b.chords[i].startsHere))
  )
}

/** Two renders of a cell look the same when only settings differ and they leave its text alone. */
function sameCell(prev: CellProps, next: CellProps): boolean {
  if (
    !sameBar(prev.bar, next.bar) ||
    prev.repeat !== next.repeat ||
    prev.inLoop !== next.inLoop ||
    prev.label !== next.label ||
    prev.onActivate !== next.onActivate ||
    prev.keyRef !== next.keyRef
  ) {
    return false
  }
  if (prev.mode === next.mode && prev.style === next.style && prev.showHarmony === next.showHarmony) return true
  const a = cellText(prev)
  const b = cellText(next)
  const harmonyAlike = a.harmony.every((h, i) => h?.roman === b.harmony[i]?.roman && h?.scale === b.harmony[i]?.scale)
  return a.names.join('|') === b.names.join('|') && harmonyAlike
}

const CELL =
  'relative overflow-hidden rounded-md border border-white/10 bg-white/5 text-left text-slate-100 transition-colors duration-75 hover:bg-white/10 data-[loop=true]:border-brand-purple-light/60 data-[loop=true]:bg-brand-purple/10 data-[current=true]:border-brand-cyan-light/70 data-[current=true]:bg-brand-cyan/10'

/** A chord's name (as a text node of the element around it) and, if shown, its harmony. */
function ChordName({ name, harmony }: { name: string; harmony: HarmonyInfo | null }) {
  return (
    <>
      {name}
      {harmony && (
        <span className="font-sans text-xs font-normal whitespace-nowrap text-slate-400">
          <span className="mr-1 text-brand-purple-light">{harmony.roman}</span>
          <span>{harmony.scale}</span>
        </span>
      )}
    </>
  )
}

/**
 * One bar of the lead sheet: its number, faint pulse lines, the chords placed on the beat they
 * start on (or "%" when it repeats the bar before) and a meter printed where it changes. The
 * "currently playing" look and the moving playhead line are applied from outside (usePlayhead),
 * so a cell never re-renders as the song plays.
 */
const BarCell = memo(function BarCell(props: CellProps) {
  const { bar, repeat, inLoop, label, onActivate, showHarmony } = props
  const { names, harmony } = cellText(props)
  const slots = bar.free || repeat ? [] : barSlots(bar)
  const named = slots.filter((s) => s.kind === 'chord').length
  // more names in a bar: smaller type, so they still fit side by side
  const size = named <= 2 ? 'text-lg' : named === 3 ? 'text-base' : 'text-sm'
  const common = {
    type: 'button' as const,
    'data-bar': bar.index,
    'data-loop': inLoop ? 'true' : undefined,
    'aria-label': label(bar.index + 1, names.join(', ')),
    onClick: (event: React.MouseEvent) => onActivate(bar.index, event.shiftKey),
  }

  if (bar.free) {
    return (
      <button {...common} data-free="true" className={`${CELL} min-w-24 px-3 py-2`}>
        <span aria-hidden="true" className="flex flex-col gap-1">
          {bar.chords.map((chord, i) => (
            <span key={chord.event.event_id} title={harmony[i]?.notes} className="flex flex-col font-display text-lg leading-tight font-semibold">
              <ChordName name={names[i]} harmony={harmony[i]} />
            </span>
          ))}
        </span>
        <span data-playhead aria-hidden="true" hidden className="absolute top-0 bottom-0 w-0.5 bg-brand-cyan-light" />
      </button>
    )
  }

  return (
    <button {...common} className={`${CELL} ${showHarmony ? 'h-20' : 'h-16'}`}>
      {bar.pulsesMs.slice(1).map((ms, i) => (
        // keyed by position: a new rhythm moves the lines instead of replacing them
        // eslint-disable-next-line react/no-array-index-key
        <span key={i} data-pulse aria-hidden="true" style={{ left: `${at(bar, ms)}%` }} className="absolute top-0 bottom-0 w-px bg-white/10" />
      ))}
      <span aria-hidden="true" className="absolute top-0.5 left-1.5 text-[10px] text-slate-500">
        {bar.index + 1}
      </span>
      {bar.meterChange && bar.meter && (
        <span data-testid="meter" aria-hidden="true" className="absolute top-0.5 right-1.5 text-xs font-bold text-amber-300">
          {bar.meter.numerator}/{bar.meter.denominator}
        </span>
      )}
      {repeat ? (
        <span aria-hidden="true" className="absolute inset-0 flex items-center justify-center font-display text-2xl text-slate-400">
          %
        </span>
      ) : (
        // A row shared out by duration: a name starts where its chord starts while there is room,
        // and a long name pushes the next one along instead of being drawn over it.
        <span aria-hidden="true" className="absolute inset-x-0 top-4 flex">
          {slots.map((slot, s) => {
            if (slot.kind === 'gap') {
              // eslint-disable-next-line react/no-array-index-key
              return <span key={`gap-${s}`} style={{ flexGrow: slot.grow, flexBasis: 0 }} />
            }
            const i = bar.chords.indexOf(slot.chord)
            return (
              <span
                key={slot.chord.event.event_id}
                data-testid="chord"
                data-carried={slot.chord.startsHere ? undefined : 'true'}
                title={harmony[i]?.notes}
                style={{ flexGrow: slot.grow, flexBasis: 0 }}
                className={`flex min-w-max flex-col pl-1.5 font-display ${size} leading-tight font-semibold whitespace-nowrap data-[carried=true]:opacity-50`}
              >
                <ChordName name={names[i]} harmony={harmony[i]} />
              </span>
            )
          })}
        </span>
      )}
      <span data-playhead aria-hidden="true" hidden className="absolute top-0 bottom-0 w-0.5 bg-brand-cyan-light" />
    </button>
  )
}, sameCell)

interface Props {
  grid: Grid
  mode: ChordMode
  style?: ChordStyle
  /** The song's key; without it chords keep their sharp-canonical spelling and no harmony shows. */
  keyRef?: KeyRef
  showHarmony?: boolean
  onSeek: (ms: number) => void
  /** Two bar indexes in the order the person picked them (a drag, or two Shift+clicks). */
  onSelect?: (fromBar: number, toBar: number) => void
  /** The person asked to change the chords of this bar (the E key on a focused bar). */
  onEdit?: (bar: number) => void
  /** Bars of the active loop, both ends included. */
  loop?: { from: number; to: number } | null
  /** Open the bar's menu (double-click, right-click, the ContextMenu key or Shift+F10). */
  onMenu?: (bar: number, at: { x: number; y: number }) => void
  /** Handed to `usePlayhead`, which lights the bar being played. */
  rootRef: Ref<HTMLDivElement>
}

interface Row {
  bars: Bar[]
  section?: Bar['section']
}

/** Rows of four bars; a section always starts a new row, and rows count from its start. */
function rowsOf(bars: readonly Bar[]): Row[] {
  const rows: Row[] = []
  let count = 0
  for (const bar of bars) {
    const current = rows[rows.length - 1]
    if (!current || bar.section || count === BARS_PER_ROW) {
      rows.push({ bars: [bar], ...(bar.section ? { section: bar.section } : {}) })
      count = 1
    } else {
      current.bars.push(bar)
      count += 1
    }
  }
  return rows
}

const barOf = (target: EventTarget): number | null => {
  const cell = target instanceof Element ? target.closest<HTMLElement>('[data-bar]') : null
  return cell ? Number(cell.dataset.bar) : null
}

export function SmartGrid({ grid, mode, style = 'pop', keyRef, showHarmony = false, onSeek, onSelect, onEdit, onMenu, loop = null, rootRef }: Props) {
  const { t } = useI18n()
  // Cells get one stable callback, so a new `onSeek` identity never re-renders all of them.
  const latest = useRef({ grid, onSeek, onSelect })
  useEffect(() => {
    latest.current = { grid, onSeek, onSelect }
  })
  const anchor = useRef<number | null>(null)
  const dragStart = useRef<number | null>(null)
  const dragged = useRef(false)

  const activate = useCallback((index: number, shift: boolean) => {
    const { grid: g, onSeek: seek, onSelect: select } = latest.current
    if (dragged.current) {
      dragged.current = false // the click that ends a drag is not a seek
      return
    }
    if (shift) {
      if (anchor.current === null) anchor.current = index
      else {
        select?.(anchor.current, index)
        anchor.current = null
      }
      return
    }
    anchor.current = null
    seek(g.barStartMs(index))
  }, [])

  const onPointerDown = (event: PointerEvent) => {
    dragged.current = false
    dragStart.current = event.shiftKey ? null : barOf(event.target)
  }
  const onPointerUp = (event: PointerEvent) => {
    const from = dragStart.current
    dragStart.current = null
    const to = barOf(event.target)
    if (from === null || to === null || from === to) return
    dragged.current = true
    latest.current.onSelect?.(from, to)
  }

  const free = grid.rhythm === 'unknown'
  const rows = useMemo(() => (free ? [] : rowsOf(grid.bars)), [grid.bars, free])
  const repeat = useMemo(() => grid.bars.map((bar, i) => i > 0 && repeats(grid.bars[i - 1], bar)), [grid.bars])

  const cell = (bar: Bar) => (
    <BarCell
      key={bar.index}
      bar={bar}
      repeat={repeat[bar.index] ?? false}
      mode={mode}
      style={style}
      keyRef={keyRef}
      showHarmony={showHarmony}
      inLoop={loop !== null && bar.index >= loop.from && bar.index <= loop.to}
      label={t.practice.bar}
      onActivate={activate}
    />
  )

  return (
    <div
      ref={rootRef}
      role="group"
      aria-label={t.practice.gridLabel}
      onKeyDown={(event) => {
        const bar = barOf(event.target)
        if (bar === null) return
        if (event.key === 'ContextMenu' || (event.key === 'F10' && event.shiftKey)) {
          if (!onMenu) return
          event.preventDefault()
          const rect = (event.target as Element).closest('[data-bar]')!.getBoundingClientRect()
          onMenu(bar, { x: rect.left, y: rect.bottom })
          return
        }
        if (event.key.toLowerCase() !== 'e' || event.ctrlKey || event.metaKey || event.altKey || !onEdit) return
        event.preventDefault()
        onEdit(bar)
      }}
      onContextMenu={(event) => {
        const bar = barOf(event.target)
        if (bar === null || !onMenu) return
        event.preventDefault()
        onMenu(bar, { x: event.clientX, y: event.clientY })
      }}
      onDoubleClick={(event) => {
        const bar = barOf(event.target)
        if (bar !== null) onMenu?.(bar, { x: event.clientX, y: event.clientY })
      }}
      onPointerDown={onPointerDown}
      onPointerUp={onPointerUp}
      className={free ? 'flex flex-wrap gap-2' : 'space-y-1.5'}
    >
      {free
        ? grid.bars.map(cell)
        : rows.map((row, r) => (
            <div key={row.bars[0].index} data-testid="grid-row" data-row={r}>
              {row.section && (
                <h3 className="mt-3 mb-1 text-sm font-semibold text-amber-200">
                  [{row.section.letter}] {t.practice.sections[row.section.label]}
                  {row.section.number !== null ? ` ${row.section.number}` : ''}
                </h3>
              )}
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">{row.bars.map(cell)}</div>
            </div>
          ))}
    </div>
  )
}
