import type {
  AnalysisMetadata,
  ManualGrid,
  MeterSegment,
  RhythmAnalysis,
  RhythmEdits,
  SectionLabel,
  SongSection,
  TimeSignature,
} from '../api/types'
import { beatsPerBarFor, refitDownbeats, scaleBeats } from './refit'

export interface RhythmBar {
  index: number
  startMs: number
  endMs: number
  meter: TimeSignature
  /** Click/beat-line positions: `meter.numerator` of them, the first is the downbeat. */
  pulsesMs: number[]
  /** Indexes into pulsesMs that are accented (always contains 0). */
  accents: number[]
  tempoBpm: number
  /** Tracked (felt) beats in the bar: 2 for a 6/8 bar counted in dotted quarters. */
  beatsPerBar: number
  /** Set on the first bar of a section. */
  section?: { label: SectionLabel; number: number | null; letter: string }
  /** The meter differs from the previous bar's (print it on the bar). */
  meterChange: boolean
}

export type RhythmMap =
  | {
      status: 'bars'
      bars: RhythmBar[]
      source: 'ai' | 'edited' | 'legacy' | 'manual'
      pickupPulsesMs: readonly number[]
    }
  | { status: 'unknown' }

// --- meters -------------------------------------------------------------------------

const ACCENTS: Record<string, readonly number[]> = {
  '5/8': [0, 2],
  '7/8': [0, 2, 4],
  '6/8': [0, 3],
  '9/8': [0, 3, 6],
  '12/8': [0, 3, 6, 9],
}

const meterKey = (m: TimeSignature) => `${m.numerator}/${m.denominator}`

/** Accented pulses of a meter the model did not group (same table as the backend). */
export function defaultAccents(meter: TimeSignature): number[] {
  return [...(ACCENTS[meterKey(meter)] ?? [0])]
}

/** Beats a person feels (and taps) per bar: dotted quarters in 6/8, 9/8, 12/8. */
export function feltBeatsPerBar(meter: TimeSignature): number {
  const compound = meter.denominator === 8 && meter.numerator > 3 && meter.numerator % 3 === 0
  return compound ? meter.numerator / 3 : meter.numerator
}

function evenPulses(startMs: number, spanMs: number, count: number, endMs: number): number[] {
  const out: number[] = []
  for (let j = 0; j < count; j++) {
    const ms = Math.round(startMs + (j * spanMs) / count)
    if (ms < endMs) out.push(ms)
  }
  return out
}

// --- legacy charts (no `rhythm`): bars from the stored beat_grid ------------------------

export interface Span {
  startMs: number
  endMs: number
  /** Length a full bar would have here: beats are laid out on it even when the bar is cut short. */
  nominalMs: number
}

/** Bar spans, either interpolated from the tempo or taken from the explicit downbeats. */
export function legacySpans(meta: AnalysisMetadata): Span[] {
  const { beat_grid: grid, duration_ms: duration } = meta
  const barMs = (grid.beats_per_bar * 60_000) / grid.tempo_bpm
  const spans: Span[] = []

  const downbeats = (grid.downbeats_ms ?? []).filter((ms) => ms < duration)
  if (downbeats.length > 0) {
    let previous = barMs
    downbeats.forEach((start, i) => {
      const next = downbeats[i + 1]
      const nominal = next === undefined ? previous : next - start
      spans.push({ startMs: start, endMs: Math.min(next ?? duration, duration), nominalMs: nominal })
      previous = nominal
    })
    return spans
  }

  for (let k = 0; ; k++) {
    const startMs = Math.round(grid.first_beat_offset_ms + k * barMs)
    if (startMs >= duration) break
    const endMs = Math.min(Math.round(grid.first_beat_offset_ms + (k + 1) * barMs), duration)
    spans.push({ startMs, endMs, nominalMs: barMs })
  }
  return spans
}

type Draft = Omit<RhythmBar, 'index' | 'section' | 'meterChange'>

function legacyBars(meta: AnalysisMetadata): Draft[] {
  const meter = meta.beat_grid.time_signature
  return legacySpans(meta).map((span) => ({
    startMs: span.startMs,
    endMs: span.endMs,
    meter,
    pulsesMs: evenPulses(span.startMs, span.nominalMs, meter.numerator, span.endMs),
    accents: defaultAccents(meter),
    tempoBpm: meta.beat_grid.tempo_bpm,
    beatsPerBar: meta.beat_grid.beats_per_bar,
  }))
}

// --- the person's tapped grid (rhythm unknown) ----------------------------------------

function manualBars(grid: ManualGrid, durationMs: number): Draft[] {
  const meter = grid.time_signature
  const barMs = (feltBeatsPerBar(meter) * 60_000) / grid.tempo_bpm
  const bars: Draft[] = []
  for (let k = 0; ; k++) {
    const startMs = Math.round(grid.first_downbeat_ms + k * barMs)
    if (startMs >= durationMs) break
    const endMs = Math.min(Math.round(grid.first_downbeat_ms + (k + 1) * barMs), durationMs)
    bars.push({
      startMs,
      endMs,
      meter,
      pulsesMs: evenPulses(startMs, barMs, meter.numerator, endMs),
      accents: defaultAccents(meter),
      tempoBpm: grid.tempo_bpm,
      beatsPerBar: feltBeatsPerBar(meter),
    })
  }
  return bars
}

// --- detected rhythm + edits -------------------------------------------------------------

interface BarMeter {
  meter: TimeSignature
  beatsPerBar: number
  accents: number[]
  /** The AI segment's tempo; null = measured from the bar's beats. */
  tempoBpm: number | null
}

/** A bar line on the beat list: the index of its downbeat and the meter it starts. */
interface Line {
  beat: number
  m: BarMeter
}

/** Index of the beat nearest `ms` (beats sorted). */
function nearestBeat(beatsMs: readonly number[], ms: number): number {
  let lo = 0
  let hi = beatsMs.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (beatsMs[mid] < ms) lo = mid + 1
    else hi = mid
  }
  if (lo > 0 && ms - beatsMs[lo - 1] <= beatsMs[lo] - ms) return lo - 1
  return lo
}

function mainSegment(rhythm: RhythmAnalysis): MeterSegment {
  const segs = rhythm.segments
  let best = segs[0]
  let bestBars = -1
  segs.forEach((s, i) => {
    const bars = (segs[i + 1]?.start_bar ?? rhythm.downbeats_ms.length) - s.start_bar
    if (bars > bestBars) {
      best = s
      bestBars = bars
    }
  })
  return best
}

function aiLines(rhythm: RhythmAnalysis, beatsMs: readonly number[]): Line[] {
  const index = new Map(beatsMs.map((ms, i) => [ms, i]))
  const meters = rhythm.segments.map<BarMeter>((s) => ({
    meter: s.time_signature,
    beatsPerBar: s.beats_per_bar,
    accents: [...s.accents],
    tempoBpm: s.tempo_bpm,
  }))
  let k = 0
  return rhythm.downbeats_ms.map((ms, bar) => {
    while (k + 1 < rhythm.segments.length && rhythm.segments[k + 1].start_bar <= bar) k++
    return { beat: index.get(ms) ?? nearestBeat(beatsMs, ms), m: meters[k] }
  })
}

/** Keep laying bars of the last meter over the tracked beats that follow the last bar line. */
function extend(lines: Line[], beatCount: number): Line[] {
  const last = lines[lines.length - 1]
  if (!last) return lines
  const out = [...lines]
  for (let b = last.beat + last.m.beatsPerBar; b < beatCount; b += last.m.beatsPerBar) {
    out.push({ beat: b, m: last.m })
  }
  return out
}

function applyMeterChanges(
  lines: Line[],
  changes: RhythmEdits['meter_changes'],
  beatsMs: readonly number[],
): Line[] {
  const sorted = [...changes].sort((a, b) => a.at_ms - b.at_ms)
  let out = lines
  sorted.forEach((change, i) => {
    const at = nearestBeat(beatsMs, change.at_ms)
    const next = sorted[i + 1]
    const until = next === undefined ? beatsMs.length : nearestBeat(beatsMs, next.at_ms)
    const m: BarMeter = {
      meter: change.time_signature,
      beatsPerBar: change.beats_per_bar,
      accents: defaultAccents(change.time_signature),
      tempoBpm: null,
    }
    const region: Line[] = []
    for (let b = at; b < until; b += change.beats_per_bar) region.push({ beat: b, m })
    out = [...out.filter((l) => l.beat < at || l.beat >= until), ...region].sort(
      (a, b) => a.beat - b.beat,
    )
  })
  return out
}

function isEdited(edits: RhythmEdits | null): edits is RhythmEdits {
  if (!edits) return false
  return (
    edits.meter != null ||
    (edits.tempo_scale ?? 1) !== 1 ||
    (edits.shift_beats ?? 0) !== 0 ||
    (edits.meter_changes ?? []).length > 0 ||
    edits.sections != null
  )
}

function detectedBars(
  rhythm: RhythmAnalysis,
  edits: RhythmEdits | null,
  durationMs: number,
): { bars: Draft[]; pickupPulsesMs: number[] } {
  let beatsMs: number[] = [...rhythm.beats_ms]
  let lines: Line[]
  const scale = edits?.tempo_scale ?? 1
  if (edits && (scale !== 1 || edits.meter != null)) {
    const main = mainSegment(rhythm)
    const scaled = scaleBeats(rhythm.beats_ms, rhythm.downbeat_activation, scale)
    beatsMs = scaled.beatsMs
    const meter = edits.meter ?? main.time_signature
    const sameMeter = meterKey(meter) === meterKey(main.time_signature)
    const m: BarMeter = {
      meter,
      beatsPerBar: beatsPerBarFor(meter, main),
      accents: sameMeter ? [...main.accents] : defaultAccents(meter),
      tempoBpm: null,
    }
    const index = new Map(beatsMs.map((ms, i) => [ms, i]))
    lines = refitDownbeats(beatsMs, scaled.activation, m.beatsPerBar).map((ms) => ({
      beat: index.get(ms)!,
      m,
    }))
  } else {
    lines = aiLines(rhythm, beatsMs)
  }

  const shift = edits?.shift_beats ?? 0
  if (shift !== 0) {
    lines = lines
      .map((l) => ({ beat: l.beat + shift, m: l.m }))
      .filter((l) => l.beat >= 0 && l.beat < beatsMs.length)
  }
  lines = extend(lines, beatsMs.length)
  if (edits?.meter_changes?.length) lines = applyMeterChanges(lines, edits.meter_changes, beatsMs)

  const pickupPulsesMs: number[] = []
  if (lines.length > 0 && lines[0].beat > 0) {
    const firstBeat = lines[0].beat
    const bpb = lines[0].m.beatsPerBar
    const pickupStart = Math.max(0, firstBeat - Math.max(1, bpb - 1))
    for (let p = pickupStart; p < firstBeat; p++) {
      if (beatsMs[p] < durationMs) pickupPulsesMs.push(beatsMs[p])
    }
  }

  const bars: Draft[] = []
  lines.forEach((line, i) => {
    const next = lines[i + 1]
    const startMs = beatsMs[line.beat]
    if (startMs >= durationMs) return
    const endBeat = next?.beat ?? beatsMs.length
    const endMs = next ? Math.min(beatsMs[next.beat], durationMs) : durationMs
    if (endMs <= startMs) return
    const own = beatsMs.slice(line.beat, endBeat)
    // where the bar's last beat ends: the next bar line, or one beat gap after it at the end
    let spanEndMs = endMs
    if (!next) {
      const lastBeat = beatsMs[endBeat - 1]
      const previous = beatsMs[endBeat - 2]
      spanEndMs = previous === undefined ? durationMs : Math.min(durationMs, 2 * lastBeat - previous)
    }
    const { meter, beatsPerBar } = line.m
    let pulsesMs: number[]
    if (meter.numerator % beatsPerBar === 0) {
      const sub = meter.numerator / beatsPerBar
      pulsesMs = []
      own.forEach((from, j) => {
        const to = own[j + 1] ?? spanEndMs
        for (let k = 0; k < sub; k++) pulsesMs.push(Math.round(from + (k * (to - from)) / sub))
      })
      pulsesMs = pulsesMs.filter((ms) => ms < endMs)
    } else {
      pulsesMs = evenPulses(startMs, spanEndMs - startMs, meter.numerator, endMs)
    }
    const tempoBpm =
      line.m.tempoBpm ?? Math.round((600_000 * own.length) / (spanEndMs - startMs)) / 10
    bars.push({
      startMs,
      endMs,
      meter,
      pulsesMs,
      accents: line.m.accents.filter((a) => a < pulsesMs.length),
      tempoBpm,
      beatsPerBar,
    })
  })
  return { bars, pickupPulsesMs }
}

// --- sections and the final shape -------------------------------------------------------

function finish(drafts: Draft[], sections: readonly SongSection[]): RhythmBar[] {
  const bars: RhythmBar[] = drafts.map((d, index) => ({
    ...d,
    index,
    meterChange: index > 0 && meterKey(d.meter) !== meterKey(drafts[index - 1].meter),
  }))
  if (bars.length === 0) return bars
  const letters = new Map<SectionLabel, string>()
  for (const s of sections) {
    if (!letters.has(s.label)) letters.set(s.label, String.fromCharCode(65 + letters.size))
    // the bar whose start is nearest the section start
    let lo = 0
    let hi = bars.length
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (bars[mid].startMs < s.start_ms) lo = mid + 1
      else hi = mid
    }
    let at = Math.min(lo, bars.length - 1)
    if (lo > 0 && (lo === bars.length || s.start_ms - bars[lo - 1].startMs < bars[lo].startMs - s.start_ms)) {
      at = lo - 1
    }
    if (bars[at].section) continue
    bars[at].section = { label: s.label, number: s.number ?? null, letter: letters.get(s.label)! }
  }
  return bars
}

/**
 * The bars a chart is drawn and clicked on: the AI rhythm with the person's edits applied in
 * order (tempo ×2/÷2 → meter refit → shift → meter changes → sections). A chart without
 * `rhythm` keeps its stored 4/4-style grid; an unknown rhythm has no bars unless tapped.
 */
export function rhythmMap(meta: AnalysisMetadata, edits: RhythmEdits | null): RhythmMap {
  const sections = edits?.sections ?? meta.sections ?? []
  const rhythm = meta.rhythm ?? null
  if (rhythm === null) {
    return {
      status: 'bars',
      bars: finish(legacyBars(meta), sections),
      source: 'legacy',
      pickupPulsesMs: [],
    }
  }
  if (rhythm.status === 'unknown') {
    if (!edits?.manual_grid) return { status: 'unknown' }
    return {
      status: 'bars',
      bars: finish(manualBars(edits.manual_grid, meta.duration_ms), sections),
      source: 'manual',
      pickupPulsesMs: [],
    }
  }
  const detected = detectedBars(rhythm, edits, meta.duration_ms)
  return {
    status: 'bars',
    bars: finish(detected.bars, sections),
    source: isEdited(edits) ? 'edited' : 'ai',
    pickupPulsesMs: detected.pickupPulsesMs,
  }
}
