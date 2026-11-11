# Architect Gate Report: Rhythm BPM (72 vs 144), Pickup/First Downbeat (~3.0s) & Metronome Sync

- **Date:** 2026-11-11
- **Role:** Architect Lane (Pre-Leaf Gate)
- **Target Track (Empirical Ground-Truth):** `"1 Phép Màu (feat. Minh Tốc & Lam) [Đàn Cá Gỗ Original Soundtrack] .m4a"` (`duration_ms = 267070`, DB `chart_id = 11b9b560-4634-4aee-9118-9f410daf1b2c`, `content_hash = 94d6a2b78b5da57be149db249e2efdbdd9c935b5ca342a9d374c527a11cf07a1`)
- **Owner Ground-Truth:** Tempo = **72 BPM** (4/4), vocal/guitar pickup (anacrusis) leading into the first downbeat around **~3.0s** (`0:03` on the player clock).

---

## 1. Empirical Diagnostic Measurements on `"Phép Màu"`

### 1.1 Current Persisted State vs. Raw `Beat This!` (`final0`) vs. Current `decode_rhythm`

| Stage / Component | Tempo (BPM) | Meter | First Beat / Pickup | First Downbeat (`downbeats_ms[0]`) | Why It Happens |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Current DB Chart (`beat_tracker.py` legacy)** | **`144.1 BPM`** | `4/4` | None (`1179 ms` in silence) | **`1179 ms`** (`1.179s`, `rms = 0.0001`) | Tasks 7, 8, 10 are not wired. `wiring.py` injects `detect_beat_grid` (`librosa.beat.beat_track` with `start_bpm=115.0`), locking onto 1/8th subdivisions (`416.4 ms`) and wrapping `(origin + phase * interval) % bar` into dead silence at `1.179s`. `metadata.rhythm = None` triggers the legacy notice banner; `/rhythm/redetect` returns `404`. |
| **Raw `Beat This!` (`final0`)** | **`71.91 BPM`** (median beat gap `834.42 ms`, `300` beats) | `/4` (`beat_division = 2`, `conf = 0.3823`) | **`2969 ms`** (`beat[1] = 2.969s`, `beat_act = 0.832`, `onset_sup = 1.000`) | **`3747 ms`** (`beat[2] = 3.747s`, `down_act = 0.975`, displays as `0:03` on UI) | `Beat This!` tracks the true **72 BPM quarter-note pulse** directly (median raw downbeat gap = `3.330s` = `72.08 BPM`). |
| **Current `decode_rhythm` (`decoder.py` + `meter.py`)** | `seg[0]`: **`79.89 BPM`** (`5/4`, 1 bar)<br>`seg[1]`: `72.20 BPM` (`2/4`, 15 bars)<br>`seg[2]`: `71.86 BPM` (`4/4`, 64 bars) | Splits into `5/4` → `2/4` → `4/4` | **Dropped!** (`2969 ms` stripped by `meter.py`) | **`3747 ms`** (`3.747s`) | 1) Spurious double-peak at `beat[5]=6.043s` & `beat[6]=6.156s` (`113.1 ms` apart) turns Bar 1 into `5/4 @ 79.89 BPM`.<br>2) Half-bar `down_act` peaks (`0.70–0.94`) on Beat 3 + a 2-beat turnaround before `31.842s` cause `_viterbi` to decode `6.907s..31.842s` as fifteen `2/4` bars.<br>3) `active_beat_start` snaps forward from `2.969s` to `3.747s` and `build_rhythm` deletes all beats `< 3747 ms`. |

### 1.2 Empirical Acoustic & Beat Timeline (`0.0s – 17.0s` of `"Phép Màu"`)

- **`0.00s – 2.12s` (Silence):** `harm_rms = 0.0001`, `perc_rms = 0.0001`. `raw.beats_s[0] = 2.069s` has `onset_support = 0.000` (`sure = 0.000 < 0.50`) — pre-audio artifact, rightly rejected.
- **`2.14s – 3.74s` (Pickup / Anacrusis):** Vocal and guitar pickup enters at `2.14s` (`harm_rms` rises to `0.0328`, `bass < 0.19` until `3.40s`). Inside this pickup sits **`raw.beats_s[1] = 2.969s` (~3.0s)** (`beat_act = 0.832`, `onset_support = 1.000`, `sure = 0.832 >= 0.50`, `down_act = 0.001`).
- **`3.747s` (First Full Downbeat — Bar 1 Beat 1, displayed as `0:03` in `TransportDisplay`):** `raw.beats_s[2] = 3.747s` (`beat_act = 0.931`, `onset_support = 1.000`, `down_act = 0.975`), where the first full chord (Dmaj7) and bass enter.
- **First 4 Bars (`3.747s – 16.858s`):**
  - **Bar 1 (`3.747s – 6.907s`, span `3.160s`):** `3.747s` (`down_act=0.975`), `4.536s` (`0.000`), `5.339s` (`0.928`, half-bar G chord change), `6.043s` (`beat_act=0.796, down_act=0.000`), **`6.156s` (`gap=113.1ms` spurious double-beat, `beat_act=0.857, down_act=0.000`)**.
  - **Bar 2 (`6.907s – 10.186s`, span `3.279s`):** `6.907s` (`0.993`), `7.728s` (`0.000`), `8.552s` (`0.911`), `9.382s` (`0.000`).
  - **Bar 3 (`10.186s – 13.520s`, span `3.334s`):** `10.186s` (`0.993`), `11.041s` (`0.000`), `11.880s` (`0.698`), `12.713s` (`0.000`).
  - **Bar 4 (`13.520s – 16.858s`, span `3.338s`):** `13.520s` (`0.992`), `14.360s` (`0.000`), `15.182s` (`0.130`), `16.007s` (`0.000`), `16.858s` (`0.999`).

---

## 2. Root-Cause Diagnosis & Exact Algorithmic Specifications

### 2.1 Backend (`DE/src/rhythm/`, `DE/src/ingestion/`, `DE/src/api/`)

#### RC-B1: Spurious Double-Beat (`113.1 ms` at `6.043s` / `6.156s`) — Missing `dedup_beats`
- **Root Cause:** `DE/src/rhythm/decoder.py` implements `fill_gaps` for missing beats (`gap > 1.5 * local_med`) but has no deduplication for double-triggered peaks (`gap < 0.45 * local_med`). On `"Phép Màu"`, `6.043s` and `6.156s` (`113.1 ms` apart vs `834.4 ms` beat) both survive, giving Bar 1 five beats (`5/4 @ 79.89 BPM`).
- **Exact Fix (`DE/src/rhythm/decoder.py`):**
  - Add `MIN_BEAT_RATIO = 0.45` and `dedup_beats(beats_s, beat_act, downbeat_act) -> tuple[np.ndarray, np.ndarray, np.ndarray]`:
    - When `len(beats_s) >= 2`, compute local median gap `med` over a sliding window of `±4` gaps (ignoring gaps `< 0.18s`).
    - While any adjacent pair `(i, i+1)` has `beats_s[i+1] - beats_s[i] < MIN_BEAT_RATIO * med`: compare `score(k) = max(float(beat_act[k]), float(downbeat_act[k]))` for `k in (i, i+1)` and drop the index with the lower score (ties keep `i`).
  - Call `dedup_beats` at the start of `decode_rhythm` before `fill_gaps`.

#### RC-B2: `2/4` Sub-Harmonic Splitting in `4/4` Songs (`_viterbi` & Coalescing)
- **Root Cause:** In `4/4` ballads/pop with half-bar chord changes (`Beat 3` `downbeat_activation = 0.70–0.94`) and a 2-beat turnaround bar (`30.183s..31.842s` on `"Phép Màu"`), `_viterbi` (`DE/src/rhythm/decoder.py:84-141`) penalizes `B = 4` twice:
  1. `interior = d_act[i + 1 : k]` treats Beat 3 (`i + 2`) as an interior error (`-interior.mean()`), punishing `B = 4` whenever Beat 3 has secondary harmonic accent.
  2. Switching `4/4` → `2/4` (1 turnaround bar) → `4/4` costs `2 * SWITCH_COST = 16.0`, whereas decoding Bars 1–15 as `2/4` and switching once at `31.842s` costs `8.0`.
- **Exact Fix (`DE/src/rhythm/decoder.py`):**
  1. In `_viterbi`:
     - Set `_PRIOR[2] = 0.30` (instead of `0.15`).
     - When `division == 2` and `b == 4`, compute `interior` only over the weak beats `(i + 1, i + 3)` (`weak = [d_act[i + 1], d_act[i + 3]]`), so half-bar accents on `i + 2` do not penalize `4/4`.
  2. Add `_coalesce_two_four(downbeats: list[int], beats_per_bar: list[int], d_act: np.ndarray, division: Literal[2, 3]) -> tuple[list[int], list[int]]` after `_viterbi`:
     - Only runs when `division == 2` and `4 in beats_per_bar`.
     - Find maximal contiguous runs `[s, e)` where `beats_per_bar[s:e] == [2] * (e - s)`.
     - For a run of `m = e - s` bars of `2/4`:
       - If `m >= 2`: evaluate even pairing (`(s, s+1), (s+2, s+3), ...` keeping downbeats at `s, s+2, ...`) vs. odd pairing (`s` stays `2/4`, then `(s+1, s+2), ...` when `m` is odd; or if `m` is odd, compare keeping the first bar as `2/4` vs. keeping the last bar `e - 1` as `2/4` according to which preserved `4/4` downbeat set has higher mean `d_act`).
       - Replace each paired `(2, 2)` with a single `4`-beat bar (`beats_per_bar = 4`).
     - On `"Phép Màu"`, this merges the `2/4` intro/verse bars into `4/4 @ ~72 BPM` starting at `start_bar = 0` (`3.747s`), leaving at most the single 2-beat turnaround bar (`30.183s..31.842s`) if needed.

#### RC-B3: Pickup / Anacrusis Beat (`2.969s`) Stripped by `active_beat_start` & `build_rhythm` (`DE/src/rhythm/meter.py`)
- **Root Cause:** In `DE/src/rhythm/meter.py:85-86`, `active_beat_start` finds the first 4-beat confident run (`sure >= 0.50`) at `beats_s[1] = 2.969s`, then immediately returns `later[0] = downbeats_s[1] = 3.747s`. Then `build_rhythm` (`meter.py:175-179`) filters `kept = beats_ms >= start_ms` (`3747 ms`), permanently deleting the pickup beat `2969 ms` (~3.0s) from `rhythm.beats_ms`.
- **Exact Fix (`DE/src/rhythm/meter.py` & `DE/src/rhythm/decoder.py`):**
  1. Add `first_confident_beat_s(beats_s, beat_act, env, fps) -> float | None` in `meter.py` that returns `float(beats_s[i])` at the first `RUN = 4` confident run (`2.969s` on `"Phép Màu"`), while `active_beat_start` continues to return the first downbeat `>= beats_s[i] - 0.05` (`3.747s` on `"Phép Màu"`), capped so it never jumps more than 4 beats past `beats_s[i]`.
  2. In `decode_rhythm` (`decoder.py`), accept optional `pickup_from_s: float | None = None`:
     - Run `dedup_beats` and `fill_gaps` starting from `pickup_start = pickup_from_s if pickup_from_s is not None else confident_from_s`.
     - Run `_viterbi` starting at the first beat `>= confident_from_s - 1e-3` (so `downbeats_ms[0]` is placed at the true first downbeat `3747 ms`, while `decoded.beats_s` retains the confident pickup beat(s) in `[pickup_from_s, confident_from_s)`, e.g. `2969 ms`).
  3. In `build_rhythm` (`meter.py:175-179`), filter `kept = beats_ms >= round(pickup_from_s * 1000)` instead of `round(confident_from_s * 1000)`.

#### RC-B4: Swing Misclassified as Compound Meter `/8` (`DE/src/rhythm/meter.py:beat_division`)
- **Root Cause:** `beat_division` (`meter.py:119-128`) computes `third = 0.5 * (t1 + t2)`. In swing (`All Blues`, `So What`), the `1/3` triplet position (`t1`) is silent while the swung offbeat at `2/3` (`t2`) has onset energy and `1/2` (`half`) is silent, so `0.5 * (0 + t2) > h * 1.12` triggers `division = 3` (`9/8`, `12/8`).
- **Exact Fix (`DE/src/rhythm/meter.py:beat_division`):**
  - Record `t1` (`a + span / 3`) and `t2` (`a + 2 * span / 3`) in separate lists `third_1` and `third_2`.
  - Compute `t1_med = float(np.median(third_1))`, `t2_med = float(np.median(third_2))`, and `t = float(np.sqrt(t1_med * t2_med))` (geometric mean of the two triplet subdivisions).
  - Return `division = 3` only when `t > h * 1.12` and `min(t1_med, t2_med) > h * 0.75`. True compound meters (`6/8`, `12/8`) articulate both `1/3` and `2/3` and pass; swing leaves `1/3` unarticulated (`t1_med ≈ 0`) and cleanly stays `division = 2`.

#### RC-B5: Double-Tempo (`144 BPM` vs `72 BPM`) Disambiguation Guard (`DE/src/rhythm/decoder.py`)
- **Root Cause:** Legacy `beat_tracker.py` tracked `144.1 BPM` eighth notes. While `Beat This!` tracks `71.91 BPM` on `"Phép Màu"`, if `Beat This!` ever tracks eighth notes (`tempo > 130 BPM`, median beat gap `< 460 ms`) on a slow ballad where strong downbeats (`downbeat_activation >= 0.5`) occur every ~8 tracked beats, Viterbi with `CANDIDATES_2 = (2, 3, 4, 5, 6, 7)` cannot span 8 beats and would emit `4/4` half-bars at `144 BPM`.
- **Exact Fix (`DE/src/rhythm/decoder.py`):**
  - After `dedup_beats` + `fill_gaps` on `active` beats, if `division == 2` and `len(beats) >= 16` and `float(np.median(np.diff(beats))) < 0.46` (`> 130.4 BPM`):
    - Find strong downbeat indices `peaks = np.flatnonzero(d_act >= 0.50)`.
    - If `len(peaks) >= 4` and `7.0 <= float(np.median(np.diff(peaks))) <= 9.0`: decimate `beats`, `b_act`, `d_act` by 2 starting from the parity (`0` or `1`) with higher mean `d_act[parity::2]`.

#### RC-B6: Wiring Tasks 7, 8, and 10 (`DE/src/rhythm/analyzer.py`, `mock_engine.py`, `wiring.py`, `charts.py`, `postgres.py`)
- **Exact Implementation:**
  1. Create `DE/src/rhythm/analyzer.py` (Task 7):
     - `RhythmAnalyzer` (lazy singleton `BeatThis` `final0` checkpoint on CPU, `analyze(audio_path: Path) -> RhythmAnalysis`).
     - `legacy_beat_grid(rhythm: RhythmAnalysis) -> BeatGrid`:
       - When `rhythm.status != RhythmStatus.DETECTED` or not `rhythm.segments`: return fallback `BeatGrid(tempo_bpm=120.0, tempo_confidence=0.0, time_signature=TimeSignature(numerator=4, denominator=4), beats_per_bar=4, first_beat_offset_ms=0, downbeats_ms=None)`.
       - Select the **dominant segment** `dom` (the segment in `rhythm.segments` spanning the largest number of bars up to `len(rhythm.downbeats_ms)`) so a 1-bar intro/turnaround never skews the summary `BeatGrid.tempo_bpm` or `time_signature`.
       - Set `first_beat_offset_ms = rhythm.downbeats_ms[0] if rhythm.downbeats_ms else 0` and `downbeats_ms = list(rhythm.downbeats_ms) or None`.
  2. Wire `MockAnalysisEngine` (`DE/src/ingestion/infrastructure/mock_engine.py`) and `DE/src/api/wiring.py` (Task 8):
     - Add `rhythm_detector: Callable[[Path], RhythmAnalysis] | None = None` to `MockAnalysisEngine.__init__`.
     - When `self._rhythm_detector` is provided, compute `rhythm = self._rhythm_detector(audio_path)` and `beat_grid = legacy_beat_grid(rhythm)` (falling back to `self._beat_detector(audio_path, duration_ms)` if `rhythm.status == RhythmStatus.UNKNOWN` and `not rhythm.downbeats_ms`).
     - Populate `metadata = AnalysisMetadata(..., rhythm=rhythm, sections=sections)`.
     - In `DE/src/api/wiring.py`, pass `rhythm_detector=RhythmAnalyzer().analyze` into `MockAnalysisEngine`.
  3. Wire `POST /api/v1/charts/{chart_id}/rhythm/redetect` (`DE/src/api/routers/charts.py` & `DE/src/ingestion/infrastructure/postgres.py`, Task 10):
     - Add `ChartReader.get_chart_audio_hash(chart_id, user_id) -> str | None` and `ChartWriter.save_rhythm_analysis(chart_id, user_id, rhythm, beat_grid, sections) -> ChartDetail | None` (which updates `metadata.rhythm`, `metadata.beat_grid`, `metadata.sections` and clears `rhythm_edits_json = NULL`).
     - Add `POST /{chart_id}/rhythm/redetect` in `DE/src/api/routers/charts.py` resolving `{storage_root}/audio/{content_hash}.wav` and running `rhythm_redetector(wav)`.

---

### 2.2 Frontend (`web/src/metronome/`, `web/src/rhythm/`, `web/src/grid/`, `web/src/practice/`)

#### RC-F1: Free / Manual Mode Metronome Un-Anchored (`0:00`) & Stale `bpm`/`meter` on Grid Changes (`web/src/practice/useMetronome.ts`)
- **Root Cause:**
  1. `entitlementsFor('free').songSyncMetronome` is `false`, so Free users (and Pro users in Manual mode) run `mode = 'manual'`.
  2. In `useMetronome.ts:76-77`, `bpm` and `meter` are initialized once via `useState(() => ...)` and **never update** when `grid` changes (e.g. after `redetect` or clicking `÷2`/`×2`).
  3. In `useMetronome.ts:151`, starting/resuming playback in `manual` mode sets `origin.current = position` (`0 ms` when playing from the start, or the pause timestamp on resume), so `manualBeats` clicks at `0:00.000` in dead silence instead of aligning with `grid.firstBarMs` (`downbeats_ms[0]`).
- **Exact Fix (`web/src/practice/useMetronome.ts` & `web/src/metronome/beats.ts`):**
  1. Track `customBpm = useRef(false)` and `customMeter = useRef(false)` (set to `true` only when the user explicitly calls `setBpm` or `setMeter`). When `grid` updates, if `!customBpm.current`, sync `bpmState` to `Math.round(clampBpm((barInfo(grid, 0) ?? MANUAL_START).tempoBpm))`; if `!customMeter.current`, sync `meterState` to `(barInfo(grid, 0) ?? MANUAL_START).meter`. Reset `customBpm.current = false` and `customMeter.current = false` when `grid.rhythm` transitions (e.g. `legacy` → `bars` after `redetect`) or when `tempo_scale` / `meter` edits change `barInfo(grid, 0)`.
  2. Anchor `origin.current` in `manual` mode to `grid.bars.length > 0 ? grid.firstBarMs : position` instead of resetting `origin.current = position` on every play/resume.
  3. In `manualBeats(originMs, durationMs, bpm, meter)` (`web/src/metronome/beats.ts`), when `originMs > 0`, kept behavior for `originMs` is preserved (downbeat 0 at `originMs`), so `manual` mode starts its Bar 1 Beat 1 click cleanly on `grid.firstBarMs` (`3747 ms` on `"Phép Màu"`) instead of `0:00`.

#### RC-F2: `HTMLAudioElement.currentTime` Stepping Jitter vs `AudioContext.currentTime` & Stale Lookahead on `setBeats` (`web/src/metronome/scheduler.ts`)
- **Root Cause:**
  1. `HtmlAudioTransport.currentTimeMs()` returns `Math.round(this.audio.currentTime * 1000)`, which updates in coarse `15–40 ms` browser media-thread steps. In `MetronomeScheduler.tick()` (`web/src/metronome/scheduler.ts:87-124`), `when = ctxTime + (beat.ms - songMs) / 1000 / rate` directly subtracts stepped `songMs` from smooth `ctxTime`, injecting up to `25–40 ms` timing jitter between clicks.
  2. `MetronomeScheduler.setBeats(beats)` (`scheduler.ts:75-77`) replaces `this.beats` without resetting `this.scheduledUntilMs`, so live changes (`÷2` / `×2`, `shift_beats`, `subdivision`, `bpm`) can skip beats in the already-scheduled `[songMs, scheduledUntilMs)` window.
- **Exact Fix (`web/src/metronome/scheduler.ts`):**
  1. Maintain a linear clock anchor (`anchorCtxTime: number | null`, `anchorSongMs: number`, `anchorRate: number`) inside `MetronomeScheduler`:
     - On first tick after `start()` or `seek()`, or when `rate !== this.anchorRate`, or when `Math.abs(rawSongMs - predictedSongMs) > 35`, update `anchorCtxTime = ctxTime`, `anchorSongMs = rawSongMs`, `anchorRate = rate`.
     - Otherwise use `songMs = this.anchorSongMs + (ctxTime - this.anchorCtxTime) * 1000 * rate` if `rawSongMs > 0` (when `rawSongMs === 0` at initial `<audio>` startup, keep `songMs = rawSongMs` so clicks do not advance before `<audio>` begins playing).
  2. In `setBeats(beats)`: update `this.beats = beats` and reset `this.scheduledUntilMs = this.lastSongMs ?? -Infinity` so new beats immediately schedule from the current song position.

#### RC-F3: Pickup / Anacrusis Pulses Before `downbeats_ms[0]` Dropped in `rhythmMap` -> `buildGrid` -> `songBeats` (`web/src/rhythm/map.ts`, `web/src/grid/grid.ts`, `web/src/metronome/beats.ts`)
- **Root Cause:** `detectedBars` (`web/src/rhythm/map.ts:183-236`) builds bars starting at `downbeatsMs[0]` (`3747 ms`). Any confident pickup beats in `rhythm.beats_ms` before `downbeatsMs[0]` (such as `2969 ms` on `"Phép Màu"`) are omitted from `RhythmMap`, `Grid`, and `songBeats(grid)`, leaving the metronome silent during the pickup (`2.969s..3.747s`).
- **Exact Fix (`web/src/rhythm/map.ts`, `web/src/grid/grid.ts`, `web/src/metronome/beats.ts`):**
  1. Add optional/defaulted `pickupPulsesMs: readonly number[]` to `RhythmMap` (`web/src/rhythm/map.ts`) and `Grid` (`web/src/grid/grid.ts`).
  2. In `detectedBars` / `rhythmMap` (`web/src/rhythm/map.ts`): when `downbeatsMs.length > 0`, collect beats in `beatsMs` that are `< downbeatsMs[0]` and within one bar span of `downbeatsMs[0]` (`>= downbeatsMs[0] - firstBarSpanMs`) into `pickupPulsesMs` (for compound meters `/8`, expand each pickup beat into 3 eighth-note pulses just like `pulsesForBar`). For `legacy` / `unknown` / `manual_grid`, set `pickupPulsesMs: []`.
  3. In `songBeats(grid)` (`web/src/metronome/beats.ts`): if `grid.pickupPulsesMs && grid.pickupPulsesMs.length > 0`, emit each pickup pulse `ms` before `grid.bars[0]` as `{ ms, accent: 'none', bar: -1, beat: idx }`. All existing `beats.test.ts`, `grid.test.ts`, and `map.test.ts` assertions remain 100% intact when `pickupPulsesMs` is empty.

---

## 3. Locked Touch-Map & Atomic Implementation Slices for Coder Lane

### Slice 1 — Backend Rhythm Decoder, Pickup Retention, Swing Fix & Double-Tempo Guard
- **Allowed Files (Touch-Map):**
  - `DE/src/rhythm/decoder.py`
  - `DE/src/rhythm/meter.py`
  - `DE/tests/unit/rhythm/test_decoder.py`
  - `DE/tests/unit/rhythm/test_meter.py`
- **Deliverables:**
  1. Implement `dedup_beats` (`MIN_BEAT_RATIO = 0.45`) and double-tempo 8-beat downbeat decimation guard in `DE/src/rhythm/decoder.py`.
  2. Update `_viterbi` (`_PRIOR[2] = 0.30`, exclude half-bar `offset == 2` from `B == 4` interior penalty) and add `_coalesce_two_four` in `DE/src/rhythm/decoder.py`.
  3. Separate `first_confident_beat_s` (pickup start, `2.969s` on `"Phép Màu"`) from `active_beat_start` (first downbeat, `3.747s` on `"Phép Màu"`) in `DE/src/rhythm/meter.py` and `decode_rhythm` so confident pickup beats before `downbeats_ms[0]` are preserved in `rhythm.beats_ms`.
  4. Update `beat_division` in `DE/src/rhythm/meter.py` to use separate `1/3` and `2/3` onset medians (`sqrt(t1_med * t2_med)` and `min(t1_med, t2_med) > h * 0.75`) so swing is not misclassified as compound `/8`.
  5. Add unit tests in `DE/tests/unit/rhythm/test_decoder.py` and `DE/tests/unit/rhythm/test_meter.py` covering:
     - `"Phép Màu"` beat/downbeat profile (spurious `113ms` double-beat at `6.043s/6.156s`, pickup beat at `2.969s`, first downbeat at `3.747s`, half-bar `downbeat_activation` peaks → decoded as `4/4` at `~72 BPM` with `beats_ms[0] == 2969` and `downbeats_ms[0] == 3747`).
     - Swing (offbeat at `2/3` only → `division == 2`) vs. compound `6/8` & `12/8` (both `1/3` and `2/3` → `division == 3`).
- **Verification Gate:**
  - `rtk uv run pytest DE/tests/unit/rhythm/ -v`

### Slice 2 — Backend Tasks 7, 8 & 10: `RhythmAnalyzer`, `MockAnalysisEngine` Wiring & Redetect Endpoint
- **Allowed Files (Touch-Map):**
  - `DE/src/rhythm/analyzer.py` *(create)*
  - `DE/src/rhythm/__init__.py`
  - `DE/src/ingestion/infrastructure/mock_engine.py`
  - `DE/src/ingestion/infrastructure/postgres.py`
  - `DE/src/api/wiring.py`
  - `DE/src/api/routers/charts.py`
  - `DE/tests/unit/rhythm/test_analyzer.py` *(create)*
  - `DE/tests/unit/ingestion/test_mock_engine.py`
  - `DE/tests/unit/api/test_charts_list.py`
- **Deliverables:**
  1. Create `DE/src/rhythm/analyzer.py` with `RhythmAnalyzer` and dominant-segment `legacy_beat_grid(rhythm: RhythmAnalysis) -> BeatGrid`.
  2. Wire `rhythm_detector` into `MockAnalysisEngine` (`DE/src/ingestion/infrastructure/mock_engine.py`) and `DE/src/api/wiring.py`.
  3. Implement `get_chart_audio_hash`, `save_rhythm_analysis` in `DE/src/ingestion/infrastructure/postgres.py` and `POST /api/v1/charts/{chart_id}/rhythm/redetect` in `DE/src/api/routers/charts.py`.
  4. Add unit tests in `DE/tests/unit/rhythm/test_analyzer.py`, `DE/tests/unit/ingestion/test_mock_engine.py`, and `DE/tests/unit/api/test_charts_list.py`.
- **Verification Gate:**
  - `rtk uv run pytest DE/tests/unit/rhythm/ DE/tests/unit/ingestion/test_mock_engine.py DE/tests/unit/api/test_charts_list.py -v`
  - `rtk uv run ruff check DE/src/rhythm/ DE/src/ingestion/ DE/src/api/`

### Slice 3 — Frontend Pickup Pulses, Manual/Song Metronome Sync & Clock Smoothing
- **Allowed Files (Touch-Map):**
  - `web/src/rhythm/map.ts`
  - `web/src/grid/grid.ts`
  - `web/src/metronome/beats.ts`
  - `web/src/metronome/scheduler.ts`
  - `web/src/practice/useMetronome.ts`
  - `web/src/rhythm/map.test.ts`
  - `web/src/metronome/beats.test.ts`
  - `web/src/metronome/scheduler.test.ts`
  - `web/src/practice/useMetronome.test.tsx` *(create or extend existing metronome tests)*
- **Deliverables:**
  1. Expose `pickupPulsesMs: readonly number[]` on `RhythmMap` (`web/src/rhythm/map.ts`) and `Grid` (`web/src/grid/grid.ts`) for confident beats in `beatsMs` before `downbeatsMs[0]`.
  2. Prepend `grid.pickupPulsesMs` (`accent: 'none'`, `bar: -1`) in `songBeats(grid)` (`web/src/metronome/beats.ts`).
  3. Smooth stepped `getSongTimeMs()` against `ctx.currentTime` in `MetronomeScheduler` (`web/src/metronome/scheduler.ts`) and reset `scheduledUntilMs` in `setBeats()`.
  4. Fix `useMetronome` (`web/src/practice/useMetronome.ts`) so `manual` mode anchors phase to `grid.firstBarMs` (instead of `position` at `0:00` or pause point) and syncs `bpm`/`meter` when `grid` changes (after `redetect` or `÷2`/`×2`).
- **Verification Gate:**
  - `rtk npm --prefix web test -- --run`
  - `rtk npm --prefix web run build`
