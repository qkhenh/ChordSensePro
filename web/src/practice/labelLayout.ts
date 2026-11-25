export interface LabelItem {
  /** When the chord starts. */
  startMs: number
  /** How much time the drawn label covers at the current zoom. */
  widthMs: number
}

export interface PlacedLabel {
  row: number
  /** Where the label is drawn; later than the chord's start only when every row was taken. */
  startMs: number
}

/**
 * Places chord labels (in time order) on `rows` rows so that no two labels of a row overlap:
 * each label takes the first row that is free at its chord's start; when none is, it goes on the
 * row that frees first, just after the label there. Computed once for the whole song, so a label
 * keeps its row while the strip scrolls.
 */
export function layoutLabels(items: readonly LabelItem[], rows: number, gapMs: number): PlacedLabel[] {
  const ends: number[] = Array.from({ length: Math.max(1, rows) }, () => Number.NEGATIVE_INFINITY)
  return items.map(({ startMs, widthMs }) => {
    let row = ends.findIndex((end) => end + gapMs <= startMs)
    let at = startMs
    if (row < 0) {
      row = ends.indexOf(Math.min(...ends))
      at = ends[row] + gapMs
    }
    ends[row] = at + widthMs
    return { row, startMs: at }
  })
}
