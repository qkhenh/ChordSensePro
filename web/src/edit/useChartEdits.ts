import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useApiClient } from '../api/context'
import { patchChartEvents } from '../api/chartEdits'
import { ApiError } from '../api/http'
import type { Chart, ChordEvent, ChordLabel, EventOverride } from '../api/types'
import { useAuth } from '../auth/context'
import { applyOverrides } from '../grid/effective'
import { chordSymbol } from '../harmony/symbol'
import { nearestValid } from '../harmony/vocabulary'
import { entitlementsFor } from '../practice/entitlements'
import { localEdits as deviceEdits, type LocalEdits } from './localEdits'

export type EditStatus = 'idle' | 'saving' | 'conflict' | 'local-only'

export interface ChartEdits {
  /** The override layer being shown: this device's edits if there are any, else the account's. */
  overrides: readonly EventOverride[]
  /** The timeline a person sees: the AI baseline with `overrides` on top. */
  effective: ChordEvent[]
  setChord(eventId: string, chord: ChordLabel): Promise<void>
  /** Back to the AI baseline. */
  reset(): Promise<void>
  /** One chord back to what the AI heard. */
  revert(eventId: string): Promise<void>
  /** Drop what this device holds and show the account's chart again (after a conflict). */
  discard(): Promise<void>
  status: EditStatus
  /** False when the browser will not keep this device's edits beyond the session. */
  persistent: boolean
}

/**
 * Chord corrections (4.4). A Pro person's go to the account (`PATCH /charts/{id}/events`), one
 * save at a time and on the version the previous one produced; everyone else's stay in this
 * browser and make no request. A save the server refuses (403), cannot take (409) or never
 * receives is kept on the device together with the chart version it was made on, so it can
 * never be sent later on top of someone else's newer edits: it waits for the person to reload.
 */
export function useChartEdits(chart: Chart, edits: LocalEdits = deviceEdits): ChartEdits {
  const client = useApiClient()
  const queries = useQueryClient()
  const { user } = useAuth()
  const cloud = entitlementsFor(user?.role ?? 'guest').editCloud
  const [local, setLocal] = useState<EventOverride[] | null>(null)
  const [base, setBase] = useState<number | null>(null)
  const [status, setStatus] = useState<EditStatus>('idle')
  const [persistent, setPersistent] = useState(edits.persistent)

  // What the next save builds on, kept in refs because saves run after the render that asked.
  const latest = useRef<EventOverride[] | null>(null)
  const version = useRef(chart.version)
  const baseRef = useRef<number | null>(null)
  const queue = useRef<Promise<void>>(Promise.resolve())
  useEffect(() => {
    version.current = chart.version
  }, [chart.version])

  const holdBase = useCallback((value: number | null) => {
    baseRef.current = value
    setBase(value)
  }, [])

  useEffect(() => {
    let active = true
    void edits.load(chart.id).then((stored) => {
      if (!active) return
      if (stored) {
        latest.current = stored.overrides
        setLocal(stored.overrides)
        holdBase(stored.baseVersion)
      }
      setPersistent(edits.persistent)
    })
    return () => {
      active = false
    }
  }, [edits, chart.id, holdBase])

  const overrides = local ?? chart.overrides
  const effective = useMemo(() => applyOverrides(chart.ai_events, overrides), [chart.ai_events, overrides])
  const stale = cloud && base !== null && base !== chart.version

  const keepOnDevice = useCallback(
    async (layer: EventOverride[], next: EditStatus, madeOn: number | null) => {
      holdBase(madeOn)
      await edits.save(chart.id, layer, madeOn)
      setPersistent(edits.persistent)
      setStatus(next)
    },
    [edits, chart.id, holdBase],
  )

  const saveToAccount = useCallback(
    async (layer: EventOverride[]) => {
      // a rhythm save may have moved the chart on since this hook last saw it
      const cached = queries.getQueryData<Chart>(['chart', chart.id])?.version
      version.current = Math.max(version.current, cached ?? version.current)
      if (baseRef.current !== null && baseRef.current !== version.current) {
        // The device layer was made on an older chart: sending it would erase newer edits.
        await keepOnDevice(layer, 'conflict', baseRef.current)
        return
      }
      const sentOn = version.current
      try {
        const saved = await patchChartEvents(client, chart.id, sentOn, layer)
        version.current = saved.version
        queries.setQueryData(['chart', chart.id], saved)
        latest.current = null
        setLocal(null)
        holdBase(null)
        await edits.clear(chart.id)
        setStatus('idle')
      } catch (error) {
        await keepOnDevice(layer, error instanceof ApiError && error.status === 409 ? 'conflict' : 'local-only', sentOn)
      }
    },
    [client, queries, edits, chart.id, keepOnDevice, holdBase],
  )

  /** Shows `layer` at once, then saves it where this person's edits belong. */
  const persist = useCallback(
    async (layer: EventOverride[]) => {
      latest.current = layer
      setLocal(layer)
      if (!cloud) {
        await keepOnDevice(layer, 'idle', null)
        return
      }
      setStatus('saving')
      const run = queue.current.then(() => saveToAccount(layer))
      queue.current = run.catch(() => {})
      await run
    },
    [cloud, keepOnDevice, saveToAccount],
  )

  const setChord = useCallback(
    async (eventId: string, chord: ChordLabel) => {
      const current = latest.current ?? overrides
      const shown = applyOverrides(chart.ai_events, current)
      const base = shown.find((event) => event.event_id === eventId)
      if (!base) throw new Error(`no chord event ${eventId}`)
      const [quality, extension] = nearestValid(chord.quality, chord.extension) // a real chord only: no major+min7 and the like
      const label: ChordLabel = { ...chord, quality, extension }
      const event: ChordEvent = { ...base, chord: label, symbol: chordSymbol(label), is_user_edited: true }
      const op = chart.ai_events.some((e) => e.event_id === eventId) ? 'set' : 'insert'
      const next = [...current.filter((o) => o.event_id !== eventId), { event_id: eventId, op, event } as EventOverride]
      applyOverrides(chart.ai_events, next) // throws OverlapError before anything is shown or saved
      await persist(next)
    },
    [overrides, chart.ai_events, persist],
  )

  const reset = useCallback(async () => {
    if (cloud && chart.overrides.length > 0 && !stale) {
      await persist([])
      return
    }
    latest.current = null
    setLocal(null)
    holdBase(null)
    await edits.clear(chart.id)
    setStatus('idle')
  }, [cloud, stale, chart.overrides.length, chart.id, edits, persist, holdBase])

  const revert = useCallback(
    async (eventId: string) => {
      await persist((latest.current ?? overrides).filter((o) => o.event_id !== eventId))
    },
    [overrides, persist],
  )

  const discard = useCallback(async () => {
    latest.current = null
    setLocal(null)
    holdBase(null)
    await edits.clear(chart.id)
    setStatus('idle')
  }, [edits, chart.id, holdBase])

  return { overrides, effective, setChord, reset, revert, discard, status: stale ? 'conflict' : status, persistent }
}
