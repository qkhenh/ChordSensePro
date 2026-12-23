import {
  CaseSensitive,
  Gauge,
  Metronome,
  Pause,
  Piano,
  Play,
  Repeat,
  SkipBack,
  SlidersHorizontal,
  StepBack,
  StepForward,
  Volume2,
} from 'lucide-react'
import { useState, type ReactNode } from 'react'
import type { ChordMode, ChordStyle } from '../format/chord'
import { useI18n } from '../i18n/context'
import { SUBDIVISIONS, type Subdivision } from '../metronome/beats'
import type { Timbre } from '../metronome/click'
import { RATES, type Rate, type Transport } from '../transport/types'
import { BpmField } from './BpmField'
import type { Entitlements, Feature } from './entitlements'
import { HeaderPopover } from './HeaderPopover'
import { CHOICE, ICON_BUTTON, POPOVER_HEADING } from './headerStyles'
import { MeterSelect } from './MeterSelect'
import type { HarmonyView } from './useHarmonyView'
import type { LoopRegion } from './useLoopRegion'
import { MAX_OFFSET_MS, type MetronomeMode, type MetronomeState } from './useMetronome'

const OFFSET_STEP_MS = 5
const MODES: readonly MetronomeMode[] = ['song', 'manual']
const TIMBRES: readonly Timbre[] = ['woodblock', 'beep', 'hihat']
const SUBDIVISION_SIGNS: Record<Subdivision, string> = { 1: '1/4', 2: '1/8', 3: '1/8T', 4: '1/16' }
const CHORD_MODES: readonly ChordMode[] = ['basic', 'precise']
const STYLES: readonly ChordStyle[] = ['pop', 'jazz']

type Popover = 'metronome' | 'chords' | 'speed'

interface Props {
  transport: Transport | null
  playing: boolean
  canPlay: boolean
  rate: Rate
  onToggle: () => void
  onRate: (rate: Rate) => void
  onRestart: () => void
  /** One bar back (-1) or forward (+1), like the ← / → keys. */
  onStep: (delta: 1 | -1) => void
  /** How loud the song plays (0 to 1); the slider shows only when something handles `onVolume`. */
  volume?: number
  onVolume?: (volume: number) => void
  /** Free plan: 0.5× and 0.75× are marked as Pro (choosing one is up to the page to refuse). */
  speedLocked?: boolean
  loop: LoopRegion
  chordMode: ChordMode
  onChordMode: (mode: ChordMode) => void
  harmony: HarmonyView
  metronome: MetronomeState
  entitlements: Entitlements
  onLocked: (feature: Feature) => void
  /** The central read-out (TransportDisplay). */
  display: ReactNode
  pianoOpen: boolean
  onPiano: () => void
}

function ProBadge() {
  const { t } = useI18n()
  return (
    <span aria-hidden="true" className="ml-1 rounded bg-amber-400/20 px-1 text-[10px] text-amber-200">
      {t.practice.upgrade.badge}
    </span>
  )
}

const Group = ({ children }: { children: ReactNode }) => <div className="flex items-center gap-1">{children}</div>
const Divider = () => <span aria-hidden="true" className="hidden h-6 w-px bg-white/10 sm:block" />

/**
 * The practice header, Guitar Pro style: one row of Lucide icons around a central read-out.
 * What a person presses while playing sits on the bar (move, play, metronome, tempo, loop,
 * speed, count-in, volume); settings changed once live in small popovers on the right.
 */
export function ControlBar(p: Props) {
  const { t } = useI18n()
  const m = p.metronome
  const mt = t.practice.metronome
  const h = t.practice.header
  const [open, setOpen] = useState<Popover | null>(null)
  const openChange = (which: Popover) => (next: boolean) => setOpen(next ? which : null)
  const canChangeRate = p.transport?.capabilities.rate ?? false
  const song = m.mode === 'song'
  const offset = m.offsetMs > 0 ? `+${m.offsetMs}` : String(m.offsetMs)
  const chooseMode = (mode: MetronomeMode) => {
    if (mode === 'song' && !p.entitlements.songSyncMetronome) p.onLocked('songSync')
    else m.setMode(mode)
  }

  return (
    <div
      role="toolbar"
      aria-label={t.practice.controls}
      data-testid="control-row-1"
      className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-sm text-slate-200"
    >
      <Group>
        <button type="button" aria-label={mt.restart} title={mt.restart} onClick={p.onRestart} className={ICON_BUTTON}>
          <SkipBack />
        </button>
        <button type="button" aria-label={h.stepBack} title={h.stepBack} onClick={() => p.onStep(-1)} className={ICON_BUTTON}>
          <StepBack />
        </button>
        <button
          type="button"
          aria-label={p.playing ? t.practice.pause : t.practice.play}
          title={p.playing ? t.practice.pause : t.practice.play}
          disabled={!p.canPlay}
          onClick={p.onToggle}
          className="flex size-10 items-center justify-center rounded-full bg-brand-purple text-on-brand shadow-[0_0_0_3px_rgba(124,58,237,0.25)] hover:bg-brand-purple/90 disabled:opacity-40 [&>svg]:size-[18px]"
        >
          {p.playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" className="ml-0.5" />}
        </button>
        <button type="button" aria-label={h.stepForward} title={h.stepForward} onClick={() => p.onStep(1)} className={ICON_BUTTON}>
          <StepForward />
        </button>
      </Group>

      <div className="min-w-0 flex-1 basis-52">{p.display}</div>

      <Group>
        <button
          type="button"
          role="switch"
          aria-label={mt.title}
          title={mt.title}
          aria-checked={m.enabled}
          onClick={() => void m.setEnabled(!m.enabled)}
          className={ICON_BUTTON}
        >
          <Metronome />
        </button>
        <BpmField
          value={song ? Math.round(m.songTempoBpm * 10) / 10 : m.bpm}
          onChange={m.setBpm}
          onTap={m.tapTempo}
          readOnly={song}
          readOnlyHint={mt.bpmFromSong}
        />
      </Group>

      <Divider />

      <Group>
        <button
          type="button"
          aria-label={h.loop}
          title={p.loop.range ? h.loop : t.practice.loopHint}
          aria-pressed={p.loop.enabled}
          onClick={() => p.loop.toggle(p.transport?.currentTimeMs() ?? 0)}
          className={ICON_BUTTON}
        >
          <Repeat />
        </button>
        {p.loop.range && (
          <span className={`font-mono text-xs ${p.loop.enabled ? 'text-brand-purple-light' : 'text-slate-500'}`}>
            {mt.loopShort(p.loop.range.from + 1, p.loop.range.to + 1)}
          </span>
        )}
        <HeaderPopover
          icon={<Gauge />}
          badge={<span className="font-mono">{p.rate}×</span>}
          label={h.speed}
          open={open === 'speed'}
          onOpenChange={openChange('speed')}
        >
          <div role="group" aria-label={t.practice.speed} className="flex flex-wrap gap-1">
            {RATES.map((r) => (
              <button
                key={r}
                type="button"
                disabled={!canChangeRate}
                aria-pressed={r === p.rate}
                onClick={() => p.onRate(r)}
                className={CHOICE}
              >
                {r}×{p.speedLocked && r !== 1 && <ProBadge />}
              </button>
            ))}
          </div>
          {p.transport && !canChangeRate && <p className="mt-2 text-xs text-slate-400">{t.practice.rateUnsupported}</p>}
        </HeaderPopover>
        <button
          type="button"
          aria-label={mt.countIn}
          title={mt.countIn}
          aria-pressed={m.countInOn}
          onClick={() => {
            if (!m.countInOn && !p.entitlements.countIn) p.onLocked('countIn')
            else m.setCountInOn(!m.countInOn)
          }}
          className={ICON_BUTTON}
        >
          Count-in
          {!p.entitlements.countIn && <ProBadge />}
        </button>
      </Group>

      {p.onVolume && (
        <>
          <Divider />
          <Group>
            <Volume2 aria-hidden="true" className="size-[18px] text-slate-400" />
            <input
              type="range"
              aria-label={t.practice.songVolume}
              title={t.practice.songVolume}
              min={0}
              max={1}
              step={0.05}
              value={p.volume ?? 1}
              onChange={(event) => p.onVolume?.(Number(event.target.value))}
              className="w-16 accent-brand-purple-light"
            />
          </Group>
        </>
      )}

      <div className="ml-auto flex items-center gap-1">
        <HeaderPopover icon={<SlidersHorizontal />} label={h.metronomeSettings} open={open === 'metronome'} onOpenChange={openChange('metronome')}>
          <div className="space-y-3">
            <div role="radiogroup" aria-label={mt.mode} className="flex flex-wrap gap-3">
              {MODES.map((mode) => (
                <label key={mode} className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="radio"
                    name="metronome-mode"
                    checked={m.mode === mode}
                    disabled={mode === 'song' && !m.songAvailable}
                    title={mode === 'song' && !m.songAvailable ? mt.songUnknown : undefined}
                    onChange={() => chooseMode(mode)}
                    className="accent-brand-purple"
                  />
                  {mt[mode]}
                  {mode === 'song' && !p.entitlements.songSyncMetronome && <ProBadge />}
                </label>
              ))}
            </div>
            {!song && (
              <div>
                <p className={POPOVER_HEADING}>{mt.meter}</p>
                <MeterSelect value={m.meter} onChange={m.setMeter} />
              </div>
            )}
            <div>
              <p className={POPOVER_HEADING}>{mt.subdivision}</p>
              <div role="group" aria-label={mt.subdivision} className="flex gap-1">
                {SUBDIVISIONS.map((parts) => (
                  <button
                    key={parts}
                    type="button"
                    aria-pressed={m.subdivision === parts}
                    aria-label={mt.subdivisions[parts]}
                    title={mt.subdivisions[parts]}
                    onClick={() => m.setSubdivision(parts)}
                    className={CHOICE}
                  >
                    {SUBDIVISION_SIGNS[parts]}
                  </button>
                ))}
              </div>
            </div>
            <div>
              <p className={POPOVER_HEADING}>{mt.timbre}</p>
              <div role="group" aria-label={mt.timbre} className="flex gap-1">
                {TIMBRES.map((timbre) => (
                  <button key={timbre} type="button" aria-pressed={m.timbre === timbre} onClick={() => m.setTimbre(timbre)} className={CHOICE}>
                    {mt[timbre]}
                  </button>
                ))}
              </div>
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-400">
              {mt.volume}
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={m.volume}
                onChange={(event) => m.setVolume(Number(event.target.value))}
                className="flex-1 accent-brand-purple-light"
              />
            </label>
            <div>
              <p className={POPOVER_HEADING} title={mt.hint}>
                {mt.align}
              </p>
              <div className="flex items-center gap-1">
                <button
                  type="button"
                  aria-label={mt.alignEarlier}
                  disabled={m.offsetMs <= -MAX_OFFSET_MS}
                  onClick={() => m.setOffsetMs(m.offsetMs - OFFSET_STEP_MS)}
                  className={CHOICE}
                >
                  −
                </button>
                <output aria-label={mt.align} className="w-16 text-center font-mono text-xs tabular-nums">
                  {offset} ms
                </output>
                <button
                  type="button"
                  aria-label={mt.alignLater}
                  disabled={m.offsetMs >= MAX_OFFSET_MS}
                  onClick={() => m.setOffsetMs(m.offsetMs + OFFSET_STEP_MS)}
                  className={CHOICE}
                >
                  +
                </button>
                <button type="button" aria-label={mt.alignReset} onClick={() => m.setOffsetMs(0)} className={CHOICE}>
                  ↺
                </button>
              </div>
            </div>
          </div>
        </HeaderPopover>

        <HeaderPopover icon={<CaseSensitive />} label={h.chordDisplay} open={open === 'chords'} onOpenChange={openChange('chords')}>
          <div className="space-y-3">
            <div role="group" aria-label={t.practice.chordMode} className="flex gap-1">
              {CHORD_MODES.map((cm) => (
                <button key={cm} type="button" aria-pressed={cm === p.chordMode} onClick={() => p.onChordMode(cm)} className={CHOICE}>
                  {t.practice[cm]}
                </button>
              ))}
            </div>
            <div role="group" aria-label={t.practice.chordStyle} className="flex gap-1">
              {STYLES.map((s) => (
                <button key={s} type="button" aria-pressed={s === p.harmony.style} onClick={() => p.harmony.setStyle(s)} className={CHOICE}>
                  {t.practice[s]}
                </button>
              ))}
            </div>
          </div>
        </HeaderPopover>

        <button
          type="button"
          aria-label={t.practice.harmony}
          title={h.harmonyHint}
          aria-pressed={p.harmony.showHarmony}
          onClick={() => p.harmony.setShowHarmony(!p.harmony.showHarmony)}
          className={`${ICON_BUTTON} font-display text-[13px]`}
        >
          IV
        </button>
        <button type="button" aria-label={h.piano} title={h.piano} aria-pressed={p.pianoOpen} onClick={p.onPiano} className={ICON_BUTTON}>
          <Piano />
        </button>
      </div>
    </div>
  )
}
