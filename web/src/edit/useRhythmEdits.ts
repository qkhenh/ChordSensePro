import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { patchChartRhythm } from '../api/chartRhythm'
import { useApiClient } from '../api/context'
import { ApiError } from '../api/http'
import type { Chart, RhythmEdits } from '../api/types'
import { useAuth } from '../auth/context'
import { entitlementsFor } from '../practice/entitlements'
import { rhythmMap, type RhythmMap } from '../rhythm/map'
import { localRhythm as deviceRhythm, type LocalRhythm } from './localRhythm'
import type { EditStatus } from './useChartEdits'

export const NO_RHYTHM_EDITS: RhythmEdits = {
  meter: null,
  tempo_scale: 1,
  shift_beats: 0,
  meter_changes: [],
  manual_grid: null,
  sections: null,
}

export interface RhythmEditsState {
  /** The corrections being shown: this device's if it holds any, else the account's. */
  edits: RhythmEdits | null
  /** The chart's rhythm with `edits` applied. */
  map: RhythmMap
  update(change: (current: RhythmEdits) => RhythmEdits): Promise<void>
  /** Back to the AI rhythm ("Về bản của AI"). */
  reset(): Promise<void>
  /** Drop what this device holds and show the account's chart again (after a conflict). */
  discard(): Promise<void>
  status: EditStatus
  /** False when the browser will not keep this device's edits beyond the session. */
  persistent: boolean
}

/** The chart version the next save builds on: the newest the page knows of. */
function latestVersion(queries: ReturnType<typeof useQueryClient>, chartId: string, known: number): number {
  const cached = queries.getQueryData<Chart>(['chart', chartId])?.version
  return Math.max(cached ?? known, known)
}

/**
 * Rhythm corrections (meter, ×2/÷2, shifted bar lines, meter changes, sections, a tapped grid),
 * kept like chord corrections (see `useChartEdits`): a Pro person's go to the account
 * (`PATCH /charts/{id}/rhythm`), one save at a time on the version the previous save — chord or
 * rhythm — produced; everyone else's stay in this browser and make no request. A save refused
 * (403), rejected (409) or lost stays on the device with the version it was made on.
 */
export function useRhythmEdits(chart: Chart, store: LocalRhythm = deviceRhythm): RhythmEditsState {
  const client = useApiClient()
  const queries = useQueryClient()
  const { user } = useAuth()
  const cloud = entitlementsFor(user?.role ?? 'guest').editCloud
  /** What this device holds; undefined: nothing, so the account's edits show. */
  const [local, setLocal] = useState<RhythmEdits | null | undefined>(undefined)
  const [base, setBase] = useState<number | null>(null)
  const [status, setStatus] = useState<EditStatus>('idle')
  const [persistent, setPersistent] = useState(store.persistent)

  const latest = useRef<RhythmEdits | null | undefined>(undefined)
  const version = useRef(chart.version)
  const baseRef = useRef<number | null>(null)
  const queue = useRef<Promise<void>>(Promise.resolve())
  useEffect(() => {
    version.current = Math.max(version.current, chart.version)
  }, [chart.version])

  const holdBase = useCallback((value: number | null) => {
    baseRef.current = value
    setBase(value)
  }, [])

  useEffect(() => {
    let active = true
    void store.load(chart.id).then((stored) => {
      if (!active) return
      if (stored) {
        latest.current = stored.edits
        setLocal(stored.edits)
        holdBase(stored.baseVersion)
      }
      setPersistent(store.persistent)
    })
    return () => {
      active = false
    }
  }, [store, chart.id, holdBase])

  const edits = local === undefined ? (chart.rhythm_edits ?? null) : local
  const map = useMemo(() => rhythmMap(chart.metadata, edits), [chart.metadata, edits])
  const stale = cloud && base !== null && base !== chart.version

  const keepOnDevice = useCallback(
    async (next: RhythmEdits | null, nextStatus: EditStatus, madeOn: number | null) => {
      holdBase(madeOn)
      await store.save(chart.id, next, madeOn)
      setPersistent(store.persistent)
      setStatus(nextStatus)
    },
    [store, chart.id, holdBase],
  )

  const forget = useCallback(async () => {
    latest.current = undefined
    setLocal(undefined)
    holdBase(null)
    await store.clear(chart.id)
    setStatus('idle')
  }, [store, chart.id, holdBase])

  const saveToAccount = useCallback(
    async (next: RhythmEdits | null) => {
      const now = latestVersion(queries, chart.id, version.current)
      if (baseRef.current !== null && baseRef.current !== now) {
        // made on an older chart: sending it would erase newer edits
        await keepOnDevice(next, 'conflict', baseRef.current)
        return
      }
      try {
        const saved = await patchChartRhythm(client, chart.id, now, next)
        version.current = saved.version
        queries.setQueryData(['chart', chart.id], saved)
        await forget()
        latest.current = next // the account holds it now; the next change builds on it
      } catch (error) {
        await keepOnDevice(next, error instanceof ApiError && error.status === 409 ? 'conflict' : 'local-only', now)
      }
    },
    [client, queries, chart.id, keepOnDevice, forget],
  )

  /** Shows `next` at once, then saves it where this person's edits belong. */
  const persist = useCallback(
    async (next: RhythmEdits | null) => {
      latest.current = next
      setLocal(next)
      if (!cloud) {
        await keepOnDevice(next, 'idle', null)
        return
      }
      setStatus('saving')
      const run = queue.current.then(() => saveToAccount(next))
      queue.current = run.catch(() => {})
      await run
    },
    [cloud, keepOnDevice, saveToAccount],
  )

  const update = useCallback(
    async (change: (current: RhythmEdits) => RhythmEdits) => {
      const current = (latest.current === undefined ? edits : latest.current) ?? NO_RHYTHM_EDITS
      await persist(change(current))
    },
    [edits, persist],
  )

  const reset = useCallback(async () => {
    if (cloud && chart.rhythm_edits !== null && !stale) {
      await persist(null)
      return
    }
    await forget()
  }, [cloud, stale, chart.rhythm_edits, persist, forget])

  return { edits, map, update, reset, discard: forget, status: stale ? 'conflict' : status, persistent }
}
