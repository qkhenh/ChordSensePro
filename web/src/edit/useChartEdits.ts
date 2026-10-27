import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useApiClient } from '../api/context'
import { patchChartEvents } from '../api/chartEdits'
import { ApiError } from '../api/http'
import type { Chart, ChordEvent, ChordLabel, EventOverride } from '../api/types'
import { useAuth } from '../auth/context'
import { applyOverrides } from '../grid/effective'
import { chordSymbol } from '../harmony/symbol'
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
 * Chord corrections (4.4). A Pro person's go to the account (`PATCH /charts/{id}/events`, on the
 * chart version they were shown); everyone else's stay in this browser and make no request. A
 * save the server refuses (403) or cannot take (409, network) is kept on the device and shown.
 */
export function useChartEdits(chart: Chart, edits: LocalEdits = deviceEdits): ChartEdits {
  const client = useApiClient()
  const queries = useQueryClient()
  const { user } = useAuth()
  const cloud = entitlementsFor(user?.role ?? 'guest').editCloud
  const [local, setLocal] = useState<EventOverride[] | null>(null)
  const [status, setStatus] = useState<EditStatus>('idle')
  const [persistent, setPersistent] = useState(edits.persistent)

  useEffect(() => {
    let active = true
    void edits.load(chart.id).then((stored) => {
      if (active && stored) setLocal(stored)
      if (active) setPersistent(edits.persistent)
    })
    return () => {
      active = false
    }
  }, [edits, chart.id])

  const overrides = local ?? chart.overrides
  const effective = useMemo(() => applyOverrides(chart.ai_events, overrides), [chart.ai_events, overrides])

  const keepOnDevice = useCallback(
    async (layer: EventOverride[], next: EditStatus) => {
      await edits.save(chart.id, layer)
      setPersistent(edits.persistent)
      setStatus(next)
    },
    [edits, chart.id],
  )

  /** Shows `layer` at once, then saves it where this person's edits belong. */
  const persist = useCallback(
    async (layer: EventOverride[]) => {
      setLocal(layer)
      if (!cloud) {
        await keepOnDevice(layer, 'idle')
        return
      }
      setStatus('saving')
      try {
        const saved = await patchChartEvents(client, chart.id, chart.version, layer)
        queries.setQueryData(['chart', chart.id], saved)
        setLocal(null)
        await edits.clear(chart.id)
        setStatus('idle')
      } catch (error) {
        await keepOnDevice(layer, error instanceof ApiError && error.status === 409 ? 'conflict' : 'local-only')
      }
    },
    [cloud, client, queries, edits, chart.id, chart.version, keepOnDevice],
  )

  const setChord = useCallback(
    async (eventId: string, chord: ChordLabel) => {
      const base = effective.find((event) => event.event_id === eventId)
      if (!base) throw new Error(`no chord event ${eventId}`)
      const event: ChordEvent = { ...base, chord, symbol: chordSymbol(chord), is_user_edited: true }
      const op = chart.ai_events.some((e) => e.event_id === eventId) ? 'set' : 'insert'
      const next = [...overrides.filter((o) => o.event_id !== eventId), { event_id: eventId, op, event } as EventOverride]
      applyOverrides(chart.ai_events, next) // throws OverlapError before anything is shown or saved
      await persist(next)
    },
    [effective, overrides, chart.ai_events, persist],
  )

  const reset = useCallback(async () => {
    if (cloud && chart.overrides.length > 0) {
      await persist([])
      return
    }
    setLocal(null)
    await edits.clear(chart.id)
    setStatus('idle')
  }, [cloud, chart.overrides.length, chart.id, edits, persist])

  const revert = useCallback(
    async (eventId: string) => {
      await persist(overrides.filter((o) => o.event_id !== eventId))
    },
    [overrides, persist],
  )

  const discard = useCallback(async () => {
    setLocal(null)
    await edits.clear(chart.id)
    setStatus('idle')
  }, [edits, chart.id])

  return { overrides, effective, setChord, reset, revert, discard, status, persistent }
}
