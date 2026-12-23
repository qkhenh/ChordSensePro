import { useQueryClient } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { redetectRhythm } from '../api/chartRhythm'
import { useApiClient } from '../api/context'
import { ApiError } from '../api/http'
import type { Chart, RhythmEdits, TimeSignature } from '../api/types'
import { useI18n } from '../i18n/context'
import type { RhythmMap } from '../rhythm/map'
import type { Transport } from '../transport/types'
import { MeterSelect } from './MeterSelect'

const TAPS_NEEDED = 4
const TAP_RESET_MS = 3000 // a pause this long (or a jump back) starts the taps again

const BUTTON = 'rounded-md border border-white/10 bg-white/5 px-3 py-1 text-sm text-slate-100 hover:bg-white/10 disabled:opacity-50'

interface Props {
  chart: Chart
  map: RhythmMap
  transport: Transport | null
  rhythm: { update(change: (edits: RhythmEdits) => RhythmEdits): unknown }
}

const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b)
  const mid = sorted.length >> 1
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/**
 * What the page says when it has no detected rhythm to draw: an unknown rhythm asks for a meter
 * and four taps on the beat (the person's own grid, `manual_grid`); an old chart from before
 * rhythm detection offers to detect it again when its audio is still stored.
 */
export function RhythmNotice({ chart, map, transport, rhythm }: Props) {
  const { t } = useI18n()
  const client = useApiClient()
  const queries = useQueryClient()
  const [meter, setMeter] = useState<TimeSignature>({ numerator: 4, denominator: 4 })
  const [taps, setTaps] = useState<number[]>([])
  const tapsRef = useRef<number[]>([])
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)

  if (map.status === 'unknown') {
    const tap = () => {
      const at = transport?.currentTimeMs() ?? 0
      const previous = tapsRef.current[tapsRef.current.length - 1]
      const next = previous === undefined || at <= previous || at - previous > TAP_RESET_MS ? [at] : [...tapsRef.current, at]
      if (next.length >= TAPS_NEEDED) {
        const gaps = next.slice(1).map((ms, i) => ms - next[i])
        const tempo = Math.round((60_000 / median(gaps)) * 10) / 10
        rhythm.update((e) => ({ ...e, manual_grid: { tempo_bpm: tempo, first_downbeat_ms: Math.round(next[0]), time_signature: meter } }))
        tapsRef.current = []
        setTaps([])
        return
      }
      tapsRef.current = next
      setTaps(next)
    }
    return (
      <div role="status" className="flex flex-wrap items-center gap-2 rounded-lg bg-amber-500/10 px-3 py-2 text-sm text-amber-100">
        <p className="w-full">{t.practice.rhythm.unknown}</p>
        <MeterSelect value={meter} onChange={setMeter} />
        <button type="button" onClick={tap} className={BUTTON}>
          {t.practice.rhythm.tap}
        </button>
        <span className="font-mono text-xs text-amber-200">{t.practice.rhythm.taps(taps.length)}</span>
      </div>
    )
  }

  if (map.source !== 'legacy') {
    if (chart.metadata.structure !== 'pending') return null
    return (
      <p role="status" className="text-xs text-slate-400">
        {t.practice.rhythm.sectionsPending}
      </p>
    )
  }

  const storedAudio = chart.source.playback.kind === 'file'
  const redetect = async () => {
    setBusy(true)
    setProblem(null)
    try {
      const saved = await redetectRhythm(client, chart.id)
      queries.setQueryData(['chart', chart.id], saved)
    } catch (error) {
      setProblem(error instanceof ApiError && error.status === 503 ? t.practice.rhythm.notInstalled : t.practice.rhythm.failed)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div role="status" className="flex flex-wrap items-center gap-2 rounded-xl border border-white/10 bg-white/5 px-3 py-2 text-sm text-slate-300">
      <p>{t.practice.rhythm.legacy}</p>
      {storedAudio && (
        <button type="button" disabled={busy} onClick={() => void redetect()} className={BUTTON}>
          {busy ? t.practice.rhythm.redetecting : t.practice.rhythm.redetect}
        </button>
      )}
      {problem && <p className="w-full text-amber-200">{problem}</p>}
    </div>
  )
}
