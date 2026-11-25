import { describe, expect, it } from 'vitest'
import { layoutLabels } from './labelLayout'

describe('layoutLabels', () => {
  it('puts labels that do not touch on the first row at their own time', () => {
    expect(layoutLabels([{ startMs: 0, widthMs: 400 }, { startMs: 1000, widthMs: 400 }], 2, 50)).toEqual([
      { row: 0, startMs: 0 },
      { row: 0, startMs: 1000 },
    ])
  })

  it('moves a label that would cover the one before it to the next row', () => {
    expect(layoutLabels([{ startMs: 0, widthMs: 400 }, { startMs: 100, widthMs: 300 }], 2, 50)).toEqual([
      { row: 0, startMs: 0 },
      { row: 1, startMs: 100 },
    ])
  })

  it('returns to the first row as soon as it is free again', () => {
    const placed = layoutLabels(
      [
        { startMs: 0, widthMs: 400 },
        { startMs: 100, widthMs: 300 },
        { startMs: 500, widthMs: 300 },
      ],
      2,
      50,
    )
    expect(placed[2]).toEqual({ row: 0, startMs: 500 })
  })

  it('when every row is busy, slides the label just past the row that frees first, so no two labels overlap', () => {
    const placed = layoutLabels(
      [
        { startMs: 0, widthMs: 400 },
        { startMs: 100, widthMs: 600 },
        { startMs: 200, widthMs: 300 },
      ],
      2,
      50,
    )
    expect(placed[2]).toEqual({ row: 0, startMs: 450 })
  })

  it('never lets two labels of a row overlap, however dense the chords', () => {
    const items = Array.from({ length: 40 }, (_, i) => ({ startMs: i * 120, widthMs: 300 + (i % 3) * 100 }))
    const placed = layoutLabels(items, 2, 50)
    for (let row = 0; row < 2; row++) {
      const spans = placed
        .map((p, i) => ({ ...p, end: p.startMs + items[i].widthMs }))
        .filter((p) => p.row === row)
      for (let i = 1; i < spans.length; i++) expect(spans[i].startMs).toBeGreaterThanOrEqual(spans[i - 1].end + 50)
    }
  })
})
