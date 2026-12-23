import { describe, expect, it } from 'vitest'
import type { MeterSegment } from '../api/types'
import { beatsPerBarFor, refitDownbeats, scaleBeats } from './refit'

const beats = (n: number, step = 500) => Array.from({ length: n }, (_, i) => i * step)

describe('refitDownbeats', () => {
  it('refit picks the phase with the strongest downbeats', () => {
    const activation = [0.1, 0.9, 0.1, 0.2, 0.8, 0.1, 0.1, 0.9, 0.2]
    expect(refitDownbeats(beats(9), activation, 3)).toEqual([500, 2000, 3500])
  })

  it('ties take the earliest phase', () => {
    const activation = [0.5, 0.5, 0.1, 0.5, 0.5, 0.1]
    expect(refitDownbeats(beats(6), activation, 3)).toEqual([0, 1500])
  })

  it('compares the mean, not the sum, when phases hold different counts', () => {
    // phase 0 has three beats (0.6 + 0.6 + 0), phase 1 two (0.5 + 0.5)
    const activation = [0.6, 0.5, 0.6, 0.5, 0]
    expect(refitDownbeats(beats(5), activation, 2)).toEqual([500, 1500])
  })

  it('no beats, no downbeats', () => {
    expect(refitDownbeats([], [], 4)).toEqual([])
  })
})

describe('scaleBeats', () => {
  it('scale 1 is a copy', () => {
    const out = scaleBeats([0, 500], [1, 0], 1)
    expect(out).toEqual({ beatsMs: [0, 500], activation: [1, 0] })
  })

  it('scale 2 inserts midpoints with zero activation', () => {
    expect(scaleBeats([0, 1000, 2001], [1, 0.3, 0.8], 2)).toEqual({
      beatsMs: [0, 500, 1000, 1501, 2001],
      activation: [1, 0, 0.3, 0, 0.8],
    })
  })

  it('scale 0.5 keeps the beats that carry the downbeats', () => {
    expect(scaleBeats(beats(6), [0.1, 0.9, 0.1, 0.7, 0.1, 0.9], 0.5)).toEqual({
      beatsMs: [500, 1500, 2500],
      activation: [0.9, 0.7, 0.9],
    })
  })

  it('scale 0.5 on a tie keeps the first beat', () => {
    expect(scaleBeats(beats(4), [0.5, 0.5, 0.5, 0.5], 0.5).beatsMs).toEqual([0, 1000])
  })
})

describe('beatsPerBarFor', () => {
  const seg = (numerator: number, denominator: 4 | 8, beatsPerBar: number): MeterSegment => ({
    start_bar: 0,
    time_signature: { numerator, denominator },
    beats_per_bar: beatsPerBar,
    tempo_bpm: 120,
    accents: [0],
  })

  it('scales the reference beats per bar by the numerator', () => {
    expect(beatsPerBarFor({ numerator: 3, denominator: 4 }, seg(4, 4, 4))).toBe(3)
    expect(beatsPerBarFor({ numerator: 12, denominator: 8 }, seg(6, 8, 2))).toBe(4)
    expect(beatsPerBarFor({ numerator: 4, denominator: 4 }, seg(12, 8, 4))).toBe(1)
  })

  it('never goes below one beat per bar', () => {
    expect(beatsPerBarFor({ numerator: 1, denominator: 4 }, seg(12, 8, 2))).toBe(1)
  })
})
