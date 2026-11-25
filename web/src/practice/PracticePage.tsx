import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router'
import { getChart, getPeaks } from '../api/analyze'
import { useApiClient } from '../api/context'
import { ApiError } from '../api/http'
import type { Chart } from '../api/types'
import { useChartEdits } from '../edit/useChartEdits'
import { useRhythmEdits } from '../edit/useRhythmEdits'
import { buildGrid } from '../grid/grid'
import { useI18n } from '../i18n/context'
import type { Rate, TransportError } from '../transport/types'
import { defaultAccents } from '../rhythm/map'
import { useTransport } from '../transport/useTransport'
import { ensureAudioContext } from './audio'
import { BarMenu } from './BarMenu'
import { TransportDisplay } from './TransportDisplay'
import { LoopOverview } from './LoopOverview'
import { RhythmNotice } from './RhythmNotice'
import { sectionsRefetchMs } from './sectionsPoll'
import { ControlBar } from './ControlBar'
import { PracticeController } from './controller'
import { EditChordModal } from './EditChordModal'
import { entitlementsFor, type Feature } from './entitlements'
import { SmartGrid } from './SmartGrid'
import { useStickyScrollPadding } from './useStickyScrollPadding'
import { UnlockModal } from './UnlockModal'
import { UpgradePrompt } from './UpgradePrompt'
import { useAuth } from '../auth/context'
import { useChordMode } from './useChordMode'
import { useHarmonyView } from './useHarmonyView'
import { useMetronome } from './useMetronome'
import { usePlayhead } from './usePlayhead'
import { useLoopRegion } from './useLoopRegion'
import { useShortcuts } from './useShortcuts'
import { WaveStrip } from './WaveStrip'

/** The practice workspace for one chart: the grid, the player and what it needs to stay in step. */
export default function PracticePage() {
  const { id = '' } = useParams()
  const client = useApiClient()
  const { t } = useI18n()
  const { data: chart, error, isPending } = useQuery({
    queryKey: ['chart', id],
    queryFn: () => getChart(client, id),
    retry: false,
    refetchInterval: (query) => sectionsRefetchMs(query.state.data),
  })

  if (isPending) {
    return (
      <p role="status" className="text-slate-400">
        {t.chart.loading}
      </p>
    )
  }
  // A failed background refresh keeps the chart that is already on screen: only a missing one is an error.
  if (!chart && error instanceof ApiError && error.status === 404) {
    return (
      <div className="text-slate-300">
        <p>{t.chart.notFound}</p>
        <Link to="/library" className="mt-2 inline-block text-brand-purple-light underline">
          {t.chart.back}
        </Link>
      </div>
    )
  }
  if (!chart) {
    return (
      <p role="alert" className="rounded-lg bg-red-500/10 px-3 py-2 text-red-300">
        {t.chart.unavailable}
      </p>
    )
  }
  // A different chart starts from a clean slate (grid, transport, unlock prompt).
  return <Practice key={chart.id} chart={chart} />
}

function Practice({ chart }: { chart: Chart }) {
  const { t } = useI18n()
  const [mount, setMount] = useState<HTMLElement | null>(null)
  // The autoplay error the person has already answered; a new refusal is a new object.
  const [answered, setAnswered] = useState<TransportError | null>(null)
  const gridRef = useRef<HTMLDivElement>(null)
  const headerRef = useRef<HTMLDivElement>(null)
  useStickyScrollPadding(headerRef)

  const queries = useQueryClient()
  const client = useApiClient()
  const storedAudio = chart.source.playback.kind === 'file'
  const { data: peaks = null } = useQuery({
    queryKey: ['peaks', chart.id],
    queryFn: () => getPeaks(client, chart.id),
    enabled: storedAudio,
    retry: false,
    staleTime: Infinity, // peaks never change for a stored song
  })
  const edits = useChartEdits(chart)
  const rhythm = useRhythmEdits(chart)
  const grid = useMemo(
    () => buildGrid(rhythm.map, chart.metadata.duration_ms, edits.effective),
    [rhythm.map, chart.metadata.duration_ms, edits.effective],
  )
  const [editingBar, setEditingBar] = useState<number | null>(null)
  const [pianoOpen, setPianoOpen] = useState(false)
  const [menu, setMenu] = useState<{ bar: number; at: { x: number; y: number } } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const resumeAt = useRef<number | null>(null)
  const { transport, state, error } = useTransport(
    { id: chart.id, playback: chart.source.playback },
    mount,
    undefined,
    attempt,
  )
  useEffect(() => {
    if (transport && state === 'ready' && resumeAt.current !== null) {
      transport.seek(resumeAt.current) // a retry picks the song up where it stopped
      resumeAt.current = null
    }
  }, [transport, state])
  const retry = () => {
    resumeAt.current = transport?.currentTimeMs() ?? 0
    setAttempt((n) => n + 1)
  }
  const controller = useMemo(() => (transport ? new PracticeController(transport, grid) : null), [transport, grid])
  usePlayhead(transport, grid, gridRef, { onFrame: (ms) => controller?.frame(ms) })
  const [rate, setRate] = useState<Rate>(1)
  const [songVolume, setSongVolume] = useState(1)
  useEffect(() => transport?.setVolume(songVolume), [transport, songVolume]) // a retry builds a new transport
  const [mode, setMode] = useChordMode()
  const harmonyView = useHarmonyView()
  const { user } = useAuth()
  const entitlements = entitlementsFor(user?.role ?? 'guest')
  const [locked, setLocked] = useState<Feature | null>(null)
  const metronome = useMetronome({
    transport,
    grid,
    controller,
    rate,
    songSync: entitlements.songSyncMetronome,
  })
  const loop = useLoopRegion(grid, controller)
  const loopBars = loop.enabled ? loop.range : null
  const lightsMeter = metronome.mode === 'song' ? metronome.songMeter : metronome.meter

  const start = useCallback(async () => {
    if (!transport) return
    const ctx = ensureAudioContext()
    await ctx?.resume().catch(() => {})
    // A refusal or failure is reported through the transport's error event.
    if (transport.state !== 'playing' && !(await metronome.runCountIn())) return
    await transport.play().catch(() => {})
  }, [transport, metronome])

  const toggle = () => {
    if (state === 'playing') transport?.pause()
    else void start()
  }

  useShortcuts(controller, toggle)

  const changeRate = (next: Rate) => {
    if (next !== 1 && !entitlements.speed) {
      setLocked('speed')
      return
    }
    setLocked(null)
    transport?.setRate(next)
    setRate(next)
  }

  const editBar = (bar: number) => {
    if (grid.bars[bar]?.chords.length) setEditingBar(bar)
  }
  const reload = async () => {
    await Promise.all([edits.discard(), rhythm.discard()])
    await queries.invalidateQueries({ queryKey: ['chart', chart.id] })
  }

  const { key, beat_grid: beats } = chart.metadata
  const kind = chart.source.playback.kind
  const embedded = kind === 'youtube' || kind === 'soundcloud'
  const canPlay = state === 'ready' || state === 'paused' || state === 'ended' || state === 'playing'

  return (
    <div className="mx-auto max-w-6xl">
      {/* Everything above the grid stays on screen (from md up) while only the grid scrolls under it */}
      <div ref={headerRef} data-testid="practice-header" className="z-30 bg-surface pt-1 pb-3 md:sticky md:top-0">
        <h2 className="font-display text-2xl font-bold text-white">{chart.title}</h2>
        <p className="mt-1 text-sm text-slate-400">
          {t.chart.tempo}: {Math.round(beats.tempo_bpm)} {t.chart.bpm}
        </p>

        {error && error.code !== 'autoplay_blocked' && (error.code === 'embed_blocked' || embedded) ? (
          <div role="alert" className="mt-4 rounded-lg bg-amber-500/10 px-3 py-2 text-amber-200">
            <p>{t.practice.embedBlocked}</p>
            <Link to="/workspace" className="mt-1 inline-block underline">
              {t.practice.uploadInstead}
            </Link>
          </div>
        ) : error && error.code !== 'autoplay_blocked' ? (
          <div role="alert" className="mt-4 rounded-lg bg-red-500/10 px-3 py-2 text-red-300">
            <p>{t.practice.playbackFailed}</p>
            <button type="button" onClick={retry} className="mt-1 underline">
              {t.practice.retry}
            </button>
          </div>
        ) : null}

        {/* Layout A: the control bar, with an embedded player at its right on wide screens (above the strip on narrow ones) */}
        <div className="mt-4 flex flex-col gap-2 lg:flex-row lg:items-start">
          <div className="min-w-0 flex-1 space-y-2">
            <ControlBar
              transport={transport}
              playing={state === 'playing'}
              canPlay={canPlay}
              rate={rate}
              onToggle={toggle}
              onRate={changeRate}
              onRestart={() => controller?.seek(0)}
              onStep={(delta) => controller?.stepBars(delta)}
              volume={songVolume}
              onVolume={setSongVolume}
              speedLocked={!entitlements.speed}
              loop={loop}
              chordMode={mode}
              onChordMode={setMode}
              harmony={harmonyView}
              metronome={metronome}
              entitlements={entitlements}
              onLocked={setLocked}
              display={
                <TransportDisplay
                  chart={chart}
                  edits={rhythm.edits}
                  grid={grid}
                  transport={transport}
                  durationMs={transport?.durationMs() ?? chart.metadata.duration_ms}
                  rhythm={rhythm}
                  lights={metronome.lightsRef}
                  pulses={lightsMeter.numerator}
                  accents={defaultAccents(lightsMeter)}
                />
              }
              pianoOpen={pianoOpen}
              onPiano={() => setPianoOpen(!pianoOpen)}
            />
            <RhythmNotice chart={chart} map={rhythm.map} transport={transport} rhythm={rhythm} />
            {locked && <UpgradePrompt feature={locked} onDismiss={() => setLocked(null)} />}
            {(edits.status === 'conflict' || rhythm.status === 'conflict') && (
              <div role="alert" className="rounded-lg bg-amber-500/10 px-3 py-2 text-amber-200">
                <p>{t.practice.edit.conflict}</p>
                <button type="button" onClick={() => void reload()} className="mt-1 underline">
                  {t.practice.edit.reload}
                </button>
              </div>
            )}
            {(edits.status === 'local-only' || rhythm.status === 'local-only') && <p className="text-sm text-slate-400">{t.practice.edit.localOnly}</p>}
            {((!edits.persistent && edits.overrides.length > 0) || (!rhythm.persistent && rhythm.edits !== null)) && (
              <p className="text-sm text-slate-400">{t.practice.edit.notKept}</p>
            )}
          </div>
          <div
            ref={setMount}
            data-testid="media-frame"
            hidden={!embedded}
            className="aspect-video w-full shrink-0 overflow-hidden rounded-xl bg-black lg:w-80 [&>*]:h-full [&>*]:w-full"
          />
        </div>

        <div className="mt-2">
          <LoopOverview grid={grid} transport={transport} loop={loop} onSeek={(ms) => controller?.seek(ms)} />
        </div>

        <div className="mt-2">
          <WaveStrip
            transport={transport}
            grid={grid}
            effectiveEvents={edits.effective}
            mode={mode}
            style={harmonyView.style}
            keyRef={key}
            peaks={peaks}
            onSeek={(ms) => controller?.seek(ms)}
          />
        </div>
      </div>

      <div className="mt-1">
        <SmartGrid
          grid={grid}
          mode={mode}
          style={harmonyView.style}
          keyRef={key}
          showHarmony={harmonyView.showHarmony}
          rootRef={gridRef}
          loop={loopBars}
          onSeek={(ms) => controller?.seek(ms)}
          onSelect={loop.setRange}
          onEdit={editBar}
          onMenu={(bar, at) => setMenu({ bar, at })}
        />
      </div>

      {pianoOpen && (
        <section data-testid="piano-dock" aria-label={t.practice.piano.title} className="mt-4 rounded-xl border border-white/10 bg-white/5 px-3 py-3">
          <h3 className="text-sm font-semibold text-slate-200">{t.practice.piano.title}</h3>
          <p className="mt-1 text-sm text-slate-500">{t.practice.piano.soon}</p>
        </section>
      )}

      {menu && (
        <BarMenu
          grid={grid}
          bar={menu.bar}
          at={menu.at}
          sections={rhythm.edits?.sections ?? chart.metadata.sections ?? []}
          durationMs={chart.metadata.duration_ms}
          rhythm={rhythm}
          onEditChord={editBar}
          onClose={() => setMenu(null)}
        />
      )}

      {editingBar !== null && grid.bars[editingBar] && (
        <EditChordModal
          events={[...new Map(grid.bars[editingBar].chords.map((c) => [c.event.event_id, c.event])).values()]}
          keyRef={key}
          onApply={(eventId, chord) => {
            setEditingBar(null)
            void edits.setChord(eventId, chord)
          }}
          onReset={(eventId) => {
            setEditingBar(null)
            void edits.revert(eventId)
          }}
          onClose={() => setEditingBar(null)}
        />
      )}

      {error?.code === 'autoplay_blocked' && error !== answered && (
        <UnlockModal
          onUnlock={() => {
            setAnswered(error)
            void start()
          }}
        />
      )}
    </div>
  )
}
