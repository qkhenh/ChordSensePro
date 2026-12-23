import type { Chart } from '../api/types'

export const SECTIONS_POLL_MS = 15_000

/** How often the chart query refetches: every 15 s while its sections are still being detected
 * in the background (Task 21), so they appear in the grid without a reload; otherwise never. */
export const sectionsRefetchMs = (chart: Chart | undefined): number | false =>
  chart?.metadata.structure === 'pending' ? SECTIONS_POLL_MS : false
