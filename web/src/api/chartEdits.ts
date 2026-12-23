import type { ApiClient } from './http'
import type { Chart, EventOverride } from './types'

/**
 * Saves a person's whole override layer on top of `baseVersion` (PATCH /charts/{id}/events).
 * Rejects with an `ApiError`: 409 `version_conflict` when the chart moved on, 403 for a role
 * that keeps its edits on the device, 422 for a chord the contract cannot express.
 */
export function patchChartEvents(
  client: ApiClient,
  chartId: string,
  baseVersion: number,
  overrides: readonly EventOverride[],
): Promise<Chart> {
  return client.request<Chart>(`/charts/${encodeURIComponent(chartId)}/events`, {
    method: 'PATCH',
    body: { base_version: baseVersion, overrides },
  })
}
