import type { ApiClient } from './http'
import type { Chart, RhythmEdits } from './types'

/**
 * Saves a person's rhythm corrections on top of `baseVersion` (PATCH /charts/{id}/rhythm);
 * `null` goes back to the AI rhythm. Rejects with an `ApiError`: 409 `version_conflict` when the
 * chart moved on, 403 for a role that keeps its edits on the device.
 */
export function patchChartRhythm(
  client: ApiClient,
  chartId: string,
  baseVersion: number,
  edits: RhythmEdits | null,
): Promise<Chart> {
  return client.request<Chart>(`/charts/${encodeURIComponent(chartId)}/rhythm`, {
    method: 'PATCH',
    body: { base_version: baseVersion, edits },
  })
}

/** Runs the rhythm detector again on the chart's stored audio (Task 10). */
export function redetectRhythm(client: ApiClient, chartId: string): Promise<Chart> {
  return client.request<Chart>(`/charts/${encodeURIComponent(chartId)}/rhythm/redetect`, { method: 'POST' })
}
