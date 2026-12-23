# Rhythm & Structure Detection + DAW-style Practice Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect each song's beats, bar lines, meter (incl. compound, odd and changing meters), tempo and sections from the audio, let anyone correct them, and rebuild the practice page as a DAW-style workspace (control bar with metronome, scrolling waveform strip, lead-sheet grid).

**Architecture:** DE gets a new `src/rhythm/` package: model adapters (Beat This! / All-In-One, chosen by a measured spike) produce raw beats, downbeats and sections; pure functions turn them into a contract `RhythmAnalysis` (meter segments, accents, confidence, alternative) and `SongSection[]`. The AI result is never edited: a person's corrections are a separate `RhythmEdits` layer (IndexedDB for Free, `PATCH /charts/{id}/rhythm` for Pro, same `version` lock as chord edits). One TypeScript engine (`web/src/rhythm/`) turns analysis + edits into the bars everything else uses (grid, metronome, waveform strip, loop), pinned by a shared golden file; Python only validates edits.

**Tech Stack:** Python 3.11 / FastAPI / Pydantic 2 / SQLAlchemy + Alembic / PyTorch / librosa / soundfile (DE); React 19 / TS 6 / Vitest / Testing Library / MSW / Playwright (web).

**Spec:** `docs/superpowers/specs/2026-10-28-rhythm-structure-and-practice-layout-design.md` (approved 2026-10-28). Mockups: `.superpowers/brainstorm/134-1793173349/content/` (`layout.html` A, `waveform.html` 1, `controlbar-v2.html`, `grid.html` 3).

## Global Constraints

- Every command prefixed with `rtk` (`rtk uv run pytest`, `rtk npm test`); backend in `DE/`, frontend in `web/`.
- TDD: the failing test is written and seen failing before the code (`CLAUDE.md §4.1`).
- **Never silently assume a meter or tempo.** No code path may produce 4/4, 120 BPM or any other default when detection fails; it produces `RhythmAnalysis(status="unknown")` and the UI shows chords on time with no bar lines.
- The AI baseline (`metadata.rhythm`, `metadata.sections`) is never modified by a person's edit; "Về bản của AI" = empty edit layer.
- Correcting rhythm never moves or drops a chord: chords stay on their `start_ms/end_ms`.
- Free edits never issue a write request (MSW "no request" check, as in M4); Pro edits go through `PATCH` with `base_version`, replay = 200 no-op, stale = 409 `version_conflict`.
- New Python dependencies only in a new optional group `rhythm`; nothing new in `web/` dependencies.
- Reference song "Đại lộ mặt trời": 4/4, 114 ± 1 BPM (57 and 228 are failures), a downbeat within 70 ms of **16.840 s** (owner-approved 2026-10-28, replacing 17.000 s: both models and the snare onsets put beat 1 there); bars before the main part only where the model is confident (see Amendment A). The audio is the owner's normalized upload `DE/data/audio/332429c36b5a92f6cd36b8bfdcda4ca62da2f13a53125943ac2cb8fe29735ac8.wav` (gitignored), or `RHYTHM_REFERENCE_AUDIO`; it is never committed.
- NFR-01 (playhead never re-renders React per frame) and NFR-03 (one chord or one rhythm edit on a 400-bar chart ≤ 50 ms, production build, 4× CPU throttle) still hold.
- Note names spelled for the key as in M4; every new string in both `vi` and `en` of `web/src/i18n/messages.ts`.
- Do not push or open a PR.

## Review Focus

- A meter the detector is unsure of (3/4 vs 6/8): the chip shows "3/4 · hoặc 6/8?" and one click switches; pinned in Task 4 (alternative) and Task 18.
- Detection fails (silence, < 8 beats, no detector installed): status `unknown`, never a default grid; the page shows time-only cells and asks for meter/tap; pinned in Tasks 4, 8, 13.
- Odd/changing meters: a 3/4 bar inside 4/4, a 7/8 song, a tempo change: bars, beat lines, metronome accents and count-in all follow the bar being played; pinned in Tasks 11, 13, 14.
- Edits made on one device while another device saved (Pro): 409 and a reload prompt, never an overwrite; storage blocked (private window): edits last the session with a notice; pinned in Tasks 2 and 12.
- Old charts (no `rhythm`): still open with the legacy grid and a notice; "Nhận diện lại nhịp" only when the WAV still exists; pinned in Tasks 10 and 18.

---

## Part A — Contract & storage (DE)

### Task 1: Contract — `RhythmAnalysis`, `SongSection`, `RhythmEdits`

**Files:**
- Modify: `DE/src/analysis_contract/models.py`, `DE/src/analysis_contract/__init__.py`, `DE/src/analysis_contract/export.py`
- Modify: `contracts/gen_fixtures.py` → regenerate `contracts/fixtures/results/*.result.json`, `contracts/fixtures/charts/*.json`, `contracts/openapi.json`
- Test: `DE/tests/unit/analysis_contract/test_rhythm_models.py`, existing `test_fixtures.py`, `test_schema_export.py`

**Interfaces (Produces):**
```python
SCHEMA_VERSION = "1.1"   # AnalysisRequest/AnalysisResult accept Literal["1.0", "1.1"]

class SectionLabel(StrEnum): INTRO="intro"; VERSE="verse"; PRE_CHORUS="pre_chorus"; CHORUS="chorus"
                             BRIDGE="bridge"; SOLO="solo"; INSTRUMENTAL="instrumental"; OUTRO="outro"

class MeterSegment(ContractModel):
    start_bar: int                      # >= 0, index into RhythmAnalysis.downbeats_ms
    time_signature: TimeSignature
    beats_per_bar: int                  # 1..32, tracked beats (entries of beats_ms) per bar
    tempo_bpm: float                    # (0, 400], of the tracked beat
    accents: tuple[int, ...]            # click positions, in 1/denominator units: 4/4 (0,), 6/8 (0,3), 12/8 (0,3,6,9)

class RhythmAnalysis(ContractModel):
    status: Literal["detected", "unknown"]
    beats_ms: tuple[int, ...]           # strictly increasing
    downbeat_activation: tuple[float, ...]   # 0..1, same length as beats_ms
    downbeats_ms: tuple[int, ...]       # strictly increasing, each one also in beats_ms
    segments: tuple[MeterSegment, ...]  # by start_bar, strictly increasing
    meter_confidence: float             # 0..1
    alternative: TimeSignature | None = None
    detector: str                       # e.g. "beat_this-final0+allin1-1.1"

class SongSection(ContractModel):
    start_ms: int; end_ms: int          # end > start
    label: SectionLabel
    number: int | None = None           # >= 1 ("Verse 2")
    confidence: float | None = None

class ManualGrid(ContractModel):        # only for status == "unknown": the person's tap + meter
    tempo_bpm: float; first_downbeat_ms: int; time_signature: TimeSignature

class MeterChange(ContractModel):
    at_ms: int                          # a beat of the effective beat list; the bar starting there
    time_signature: TimeSignature
    beats_per_bar: int                  # 1..32

class RhythmEdits(ContractModel):
    meter: TimeSignature | None = None  # "Chord ai way": whole song refit to this meter
    tempo_scale: Literal[0.5, 1, 2] = 1
    shift_beats: int = 0                # -16..16, moves every bar line by N tracked beats
    meter_changes: tuple[MeterChange, ...] = ()   # "Capo way", by at_ms, unique
    manual_grid: ManualGrid | None = None
    sections: tuple[SongSection, ...] | None = None  # None = AI sections; () = none

AnalysisMetadata.rhythm: RhythmAnalysis | None = None
AnalysisMetadata.sections: tuple[SongSection, ...] = ()
Chart.rhythm_edits: RhythmEdits | None = None
```

- [ ] **Step 1: Write failing tests** in `test_rhythm_models.py`:
  - `test_detected_requires_two_downbeats_segments_and_matching_activation`: `status="detected"` with 1 downbeat, with empty `segments`, with `len(downbeat_activation) != len(beats_ms)`, or with a downbeat not in `beats_ms` raises `ValidationError`.
  - `test_unknown_carries_no_beats`: `status="unknown"` with any non-empty `beats_ms`/`downbeats_ms`/`segments` raises; an empty one validates.
  - `test_segment_accents_start_at_zero_and_fit_the_bar`: `accents=()`, `(1,)`, `(0, 8)` for 6/8 raise; `(0, 3)` for 6/8 validates.
  - `test_first_segment_starts_at_bar_zero_and_segments_increase`.
  - `test_sections_sorted_non_overlapping_inside_the_track` (validated on `AnalysisMetadata` against `duration_ms`, and on `RhythmEdits.sections` shape-only: sorted, non-overlapping).
  - `test_meter_changes_unique_and_sorted_by_at_ms`; `test_shift_beats_bounds` (-17 and 17 raise).
  - `test_metadata_without_rhythm_still_validates` (every 1.0 fixture loads).
- [ ] **Step 2: Run** `cd DE && rtk uv run pytest tests/unit/analysis_contract/test_rhythm_models.py -v`. Expected: FAIL (names not defined).
- [ ] **Step 3: Implement the models** in `models.py` with the validators the tests name; export them in `__init__.py`; add `RhythmAnalysis`, `SongSection`, `RhythmEdits` to `_EXPORTED` in `export.py`.
- [ ] **Step 4: Fixtures.** In `gen_fixtures.py` give each of the 7 results a `rhythm` derived from its own `beat_grid` (beats every `60000/tempo` ms from `first_beat_offset_ms`, or between its `downbeats_ms`; `downbeat_activation` 0.9 on downbeats, 0.1 elsewhere; one segment; `accents` `(0,)` for x/4, `(0,3)` for 6/8, `(0,3,6,9)` for 12/8; `meter_confidence` 0.95; `detector="fixture"`) and 2–4 `sections` (intro/verse/chorus/outro snapped to downbeats). `rubato_downbeats_c` keeps its irregular downbeats. Run `cd DE && rtk uv run python ../contracts/gen_fixtures.py` and `rtk uv run python -m src.analysis_contract.export`.
- [ ] **Step 5: Run** `rtk uv run pytest tests/unit/analysis_contract -v` → PASS; `rtk uv run ruff check src tests` clean.
- [ ] **Step 6: Commit** `feat(contract): rhythm analysis, song sections and the person's rhythm edits (schema 1.1)`.

### Task 2: Store rhythm edits — migration, repository, `PATCH /charts/{id}/rhythm`

**Files:**
- Create: `DE/migrations/versions/0003_rhythm_edits.py` (nullable `rhythm_edits jsonb` on `app.charts`)
- Modify: `DE/src/ingestion/domain/ports.py` (`ChartRepository`), `DE/src/ingestion/infrastructure/memory.py`, `DE/src/ingestion/infrastructure/postgres.py` (table def + `add/get/replace_rhythm_edits`), `DE/src/api/schemas.py`, `DE/src/api/routers/charts.py`
- Test: `DE/tests/unit/api/test_chart_rhythm.py`, `DE/tests/unit/ingestion/test_chart_repository_rhythm.py`, extend the PG integration test that covers `replace_overrides`

**Interfaces:**
- Produces: `ChartRepository.replace_rhythm_edits(chart_id, owner_id, *, expected_version: int, edits: RhythmEdits | None, now: datetime) -> Chart | None` (same contract as `replace_overrides`: bumps `version`, `updated_at`, sets `is_customized` when either layer is non-empty; None on stale version/missing/foreign).
- Produces: `class RhythmPatch(_Strict): base_version: int (>=1); edits: RhythmEdits | None` and `PATCH /api/v1/charts/{chart_id}/rhythm -> Chart`.

- [ ] **Step 1: Failing tests** (`test_chart_rhythm.py`, same fixtures as `test_chart_events.py`): `test_free_gets_403`, `test_pro_saves_and_version_bumps`, `test_replay_of_stored_edits_is_200_without_bump`, `test_stale_base_version_is_409_version_conflict_with_current_version`, `test_null_edits_resets_to_ai`, `test_section_outside_track_is_422`, `test_meter_change_not_on_a_beat_is_422` (when `metadata.rhythm` is detected, every `at_ms` must be one of `beats_ms`, or of the midpoints when `tempo_scale == 2`), `test_chord_edit_and_rhythm_edit_share_the_version` (a rhythm save makes a chord PATCH on the old version 409). Repository tests: memory and PG both round-trip `rhythm_edits` and refuse a stale version.
- [ ] **Step 2: Run** `rtk uv run pytest tests/unit/api/test_chart_rhythm.py tests/unit/ingestion/test_chart_repository_rhythm.py -v` → FAIL.
- [ ] **Step 3: Implement** the migration (`alembic upgrade head` on `chordsense_test` and down/up clean), repository methods, `Chart.rhythm_edits` mapping, and the endpoint mirroring `patch_events` (403 for non-`PRO_ROLES`, replay check, version check, validate via `Chart.model_validate(chart.model_dump() | {"rhythm_edits": ...})`, race → 409).
- [ ] **Step 4: Run** the new tests plus `rtk uv run pytest tests/unit/api tests/unit/ingestion -q` and the integration tests (`chordsense_test`) → PASS; regenerate `contracts/openapi.json` (add `RhythmPatch` to `_EXPORTED`).
- [ ] **Step 5: Commit** `feat(api): save a person's rhythm corrections with the chart version lock`.

## Part B — Rhythm analysis (DE)

### Task 3: Synthetic rhythm audio with known answers

**Files:**
- Create: `DE/src/rhythm/__init__.py`, `DE/tests/support/rhythm_audio.py`, `DE/scripts/gen_rhythm_audio.py`
- Test: `DE/tests/unit/rhythm/test_rhythm_audio.py`

**Interfaces (Produces):**
```python
@dataclass(frozen=True)
class SyntheticSong:
    name: str; samples: np.ndarray; sr: int               # mono float32, sr = 22050
    beats_ms: list[int]; downbeats_ms: list[int]
    meters: list[tuple[int, TimeSignature, int]]           # (start_bar, meter, beats_per_bar)
    sections: list[tuple[int, int, SectionLabel]]

def synth(name: Literal["4_4", "3_4", "6_8", "12_8", "7_8", "meter_change", "tempo_change",
                        "silence", "drumless_intro_4_4"], seed: int = 0) -> SyntheticSong
```
Kick on each downbeat, snare on secondary accents, hi-hat on every subdivision (2 per beat for simple meters, 3 for compound), a sustained chord pad that changes at section boundaries; 30–45 s each. `meter_change`: 8 bars 4/4, 1 bar 3/4, 8 bars 4/4. `tempo_change`: 100 → 120 BPM at bar 9. `drumless_intro_4_4`: 8 s of pad only, then drums from a downbeat at 8.000 s (the shape of the reference song). `scripts/gen_rhythm_audio.py <out_dir>` writes each as WAV + `<name>.answers.json`; WAVs are never committed.

- [ ] **Step 1: Failing test** `test_answers_match_the_rendered_clicks`: for every name, onset peaks of the rendered signal fall within 5 ms of `beats_ms`; `silence` has none; `synth(n, seed=1)` is deterministic.
- [ ] **Step 2: Run** `rtk uv run pytest tests/unit/rhythm/test_rhythm_audio.py -v` → FAIL.
- [ ] **Step 3: Implement** with numpy only (decaying noise bursts / sines).
- [ ] **Step 4: Run** → PASS. **Step 5: Commit** `test(rhythm): synthetic songs with known beats, meters and sections`.

### Task 4: From raw beats to meter segments (pure)

**Files:**
- Create: `DE/src/rhythm/domain.py`, `DE/src/rhythm/meter.py`
- Test: `DE/tests/unit/rhythm/test_meter.py`

**Interfaces (Produces):**
```python
@dataclass(frozen=True)
class RawRhythm:                       # what any beat model returns
    beats_s: np.ndarray; downbeats_s: np.ndarray
    downbeat_activation: np.ndarray    # per beat, 0..1
    detector: str

class BeatModel(Protocol):
    name: str
    def track(self, audio_path: str) -> RawRhythm: ...

def beat_division(onset_env: np.ndarray, fps: float, beats_s: np.ndarray) -> tuple[Literal[2, 3], float]
def build_rhythm(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RhythmAnalysis
def unknown_rhythm(detector: str) -> RhythmAnalysis
```
Rules `build_rhythm` must follow (tests pin each):
1. Fewer than 8 beats or 2 downbeats → `unknown_rhythm`.
2. Beats per bar = beats between consecutive downbeats; a bar holding exactly k× the bar's neighbours' count (k = 2, 3) is split (missed downbeat); a run of ≥ 2 bars with the same count forms a segment; a single odd bar between equal neighbours is its own segment (a real 3/4 bar inside 4/4).
3. Tempo per segment = 60000 / median beat interval; a segment whose tempo differs by > 4 % from the previous one at the same meter starts a new segment.
4. Meter from (beats_per_bar, division): division 3 and beats_per_bar 2/4 → 6/8, 12/8; division 3 and 3 → 9/8; division 2 → `beats_per_bar`/4; beats_per_bar 7 (or 5) at division 2 with beat interval < 250 ms → 7/8 (5/8); accents per the table in Task 1.
5. `meter_confidence` = share of bars agreeing with their segment × division confidence; when < 0.75, `alternative` = the other reading of the same pulse (3/4 ↔ 6/8, 4/4 ↔ 12/8, 2/4 ↔ 6/8).

- [ ] **Step 1: Failing tests** with hand-built `RawRhythm` + onset envelopes: `test_too_few_beats_is_unknown_never_four_four`, `test_plain_four_four`, `test_waltz_is_three_four`, `test_compound_two_beats_divided_in_three_is_six_eight`, `test_missed_downbeat_bar_is_split`, `test_single_three_four_bar_inside_four_four_is_its_own_segment`, `test_tempo_change_starts_a_segment`, `test_unsure_three_four_offers_six_eight`, `test_seven_eight_accents`, and one per synthetic song (Task 3) using its *answer* beats/downbeats + `librosa.onset.onset_strength` of its audio (marked `pytest.importorskip("librosa")`).
- [ ] **Step 2: Run** `rtk uv run pytest tests/unit/rhythm/test_meter.py -v` → FAIL.
- [ ] **Step 3: Implement.** `beat_division`: for each beat interval sample onset strength at the 1/2 and the 1/3 + 2/3 points (±1 frame max); division = 3 when the mean third-point strength exceeds the half-point strength by 15 %, confidence = |difference| / max, clipped to 0..1.
- [ ] **Step 4: Run** → PASS. **Step 5: Commit** `feat(rhythm): meters, accents and tempo segments from beats and downbeats`.

### Task 5: Sections snapped to bar lines (pure)

**Files:** Create `DE/src/rhythm/sections.py`; extend `domain.py`. Test `DE/tests/unit/rhythm/test_sections.py`.

**Interfaces (Produces):**
```python
@dataclass(frozen=True)
class RawSection: start_s: float; end_s: float; label: str; confidence: float | None

class StructureModel(Protocol):
    name: str
    def segment(self, audio_path: str, beats_s: np.ndarray, downbeats_s: np.ndarray) -> list[RawSection]: ...

def to_sections(raw: list[RawSection], downbeats_ms: Sequence[int], duration_ms: int) -> tuple[SongSection, ...]
```
Map model labels onto `SectionLabel` (`start`/`end`/silence dropped, `inst` → instrumental, `break` → instrumental, unknown label → instrumental), snap each boundary to the nearest downbeat (when there are any), merge neighbours with the same label, number repeats in order (first Verse gets `number=1` only when a second exists), clip to `[0, duration_ms]`.

- [ ] Steps: failing tests `test_labels_map_onto_the_fixed_vocabulary`, `test_boundaries_snap_to_the_nearest_bar_line`, `test_repeated_labels_are_numbered`, `test_adjacent_same_label_merge`, `test_no_downbeats_keeps_times`, `test_empty_model_output_is_no_sections` → run (FAIL) → implement → run (PASS) → commit `feat(rhythm): song sections on bar lines with a fixed vocabulary`.

### Task 6: Spike — choose the models, measure them, write it down

**Files:**
- Modify: `DE/pyproject.toml` (new optional group `rhythm` with the chosen packages; candidates `beat-this`, `all-in-one-infer`)
- Create: `DE/scripts/eval_rhythm.py`
- Modify: `.agents/memory/memory.md` (ADR + numbers)

This task decides; it ships no product code.
- [ ] **Step 1:** In a scratch venv, install each candidate on this machine (Windows, Python 3.11, CPU). Record: installs cleanly? licence (code and weights)? CPU time for a 4-minute song?
- [ ] **Step 2: Write `eval_rhythm.py`** `--model {beat_this,allin1} --audio-dir <dir> [--reference <wav>]`: runs `BeatModel.track` + `build_rhythm` (+ `StructureModel.segment` + `to_sections`) on every `<name>.wav` that has `<name>.answers.json`, and prints per song: meter right/wrong, downbeat F-measure (70 ms window), tempo error %, section boundary hit rate (3 s window), seconds taken. With `--reference` (or `RHYTHM_REFERENCE_AUDIO`) it also prints the reference checks from Global Constraints.
- [ ] **Step 3: Run** it on the synthetic songs (`scripts/gen_rhythm_audio.py`) and, when downloaded locally (never committed), a public annotated set (GTZAN-rhythm or Ballroom for beats/meter; Harmonix or SALAMI for sections). Ask the owner to run `--reference` on "Đại lộ mặt trời".
- [ ] **Step 4: Choose** (a) the beat model, (b) the structure model, or none if neither labels sections usefully. Hard requirements: the reference song passes; every synthetic song gets the right meter; `silence` is unknown; whole analysis < 240 s CPU for a 4-minute song (job deadline 300 s). Write the ADR in `memory.md` (choice, numbers, install notes, limits) and set the `rhythm` group in `pyproject.toml` to exactly the chosen packages.
- [ ] **Step 5: Commit** `docs(rhythm): measure the beat and structure models and pick them`.

## Amendment A (2026-10-28, after the Task 6 spike — owner-approved)

Spike result (`.superpowers/sdd/…/task-6-report.md`, ADR in `memory.md`): **Beat This!** (`final0`, 13 s for a 4.5-min song) tracks beats; its raw downbeats get only 2/9 synthetic meters right. **All-In-One** (`all-in-one-infer`) labels sections plausibly but needs ~322 s CPU (Demucs), over the 300 s job deadline, and its decoder only allows 3 or 4 beats per bar. Owner decisions: (1) reference downbeat is **16.840 s**; (2) write our own **meter decoder** on Beat This! activations (Task 20); (3) sections run as a **background stage after the chart opens** (Task 21); (4) bars before the main part only where the model is confident. Execution order: 6 → 20 → 7 → 8 → 21 → 9 → 10 → 11…

## Amendment B (2026-11-08 — owner-approved: the practice layout first)

The owner approved the layout mockups on 2026-10-28 and has seen no layout change since; Part B ran longer than planned. New order: **11 → 14 → 9 → 15 → 16 → 13 → 12 → 17 → 18 → 19**, then the swing fix (`beat_division` reads swung eighths as compound: All Blues → 9/8) → **7 → 8 → 21 → 10**.
- The layout runs on today's charts: Task 11's rhythm map treats a chart without `rhythm` as `source: 'legacy'` (the stored `beat_grid`, 4/4), so the grid, metronome and strip work before the new decoder is wired in.
- Task 19 splits: assemble the page, i18n, e2e on legacy charts and the NFR measurements now; the e2e steps that need a detected 3/4 or 6/8 rhythm (`waltz_g_3_4`, `compound_6_8_e`) land with Task 8.
- Second owner reference song for the decoder: "Một Ngàn Nỗi Đau" (`MOT_NGAN_NOI_DAU` in `DE/scripts/eval_rhythm.py`, `--meter-change-reference`): 4/4 at 126, 6/8 1:55–2:18 with the eighth on the same 476 ms pulse, 4/4 2:19–4:57, free time after. Baseline at `0d47082`: 68 % / 0 % / 42 % of bars right, neither change found.

### Task 20: Meter decoder on beat-model activations

**Files:**
- Create: `DE/src/rhythm/decoder.py`, `DE/tests/unit/rhythm/test_decoder.py`
- Modify: `DE/src/rhythm/domain.py` (`RawRhythm.beat_activation: np.ndarray | None = None`, per beat 0..1), `DE/src/rhythm/meter.py` (division confidence floor; drop bars before the confident start), `DE/scripts/eval_rhythm.py` (decode before `build_rhythm`; gates below)

**Interfaces (Produces):**
```python
@dataclass(frozen=True)
class DecodedBars:
    downbeats_s: np.ndarray          # bar starts on the winning path, from confident_from_s on
    confident_from_s: float | None   # None: no confident stretch -> the caller returns unknown_rhythm
    contrast: float                  # 0..1, mean downbeat activation on bar starts minus elsewhere
    alternative_beats_per_bar: int | None   # runner-up bar length when its score is within the margin

def decode_bars(beats_s: np.ndarray, downbeat_activation: np.ndarray, beat_activation: np.ndarray | None,
                *, candidates: Sequence[int] = (2, 3, 4, 5, 6, 7), switch_cost: float = 8.0) -> DecodedBars
def regroup_compound(raw: RawRhythm, onset_env: np.ndarray, fps: float) -> RawRhythm
```
- `decode_bars` is a Viterbi over states `(B, k)` (bar length B ∈ candidates, position k): emission at beat i is `log a_i` for k = 0 and `log(1 − a_i)` otherwise (`a` clipped to 0.02..0.98); position advances by one each beat; a new bar may change B only at k = B−1 → 0 at cost `switch_cost` (nats). Over-firing activations (3/4 with 0.8–0.99 everywhere) must still decode as 3 because the *contrast* between positions, not the level, wins.
- Confident start: the first bar from which a rolling 4-bar window has `contrast ≥ 0.25` and (when given) mean `beat_activation ≥ 0.5`; bars and beats before it are dropped (owner: "bars before the main part only where the model is confident"). `contrast < 0.15` over the whole song → `confident_from_s = None`.
- `regroup_compound`: when the tracked beat is < 300 ms and onsets group the beats in threes (the Task 4 division test on pairs of beats) with confidence ≥ 0.5, merge every three beats into one dotted-quarter beat (activation = max of the three); otherwise return `raw` unchanged.
- `meter.py`: when `beat_division` confidence < 0.25 the division is 2, `meter_confidence ≤ 0.5`, and `alternative` = the compound reading (never a confident x/8 from jitter).

Gates, run through `eval_rhythm.py --model beat_this` and recorded in the report and `memory.md`:
- `4_4`, `3_4`, `meter_change` (the single 3/4 bar), `tempo_change`: right meter per segment, downbeat F ≥ 0.9.
- `6_8`, `12_8`, `7_8`: right, **or** `meter_confidence < 0.75` with the right meter as `alternative`, or `unknown` — never a wrong meter with confidence ≥ 0.75.
- `drumless_intro_4_4`: no bars before 7.93 s; `silence`: unknown.
- Reference: 4/4, 114 ± 1 BPM, a downbeat within 70 ms of 16.840 s, one segment; report where bars start.

- [ ] **Step 1: Failing unit tests** on hand-built activations: `test_waltz_with_over_firing_downbeats_decodes_three`, `test_single_three_beat_bar_inside_four_four`, `test_switch_cost_prevents_flicker`, `test_low_activation_intro_has_no_bars`, `test_flat_activation_is_not_confident`, `test_alternative_when_two_bar_lengths_score_alike`, `test_regroup_eighths_into_dotted_quarters`, `test_regroup_leaves_simple_meter_alone`, `test_jittery_division_is_simple_with_compound_alternative`.
- [ ] **Step 2: Run** `cd DE && rtk uv run pytest tests/unit/rhythm -v` → FAIL.
- [ ] **Step 3: Implement** `decoder.py`, the `meter.py` changes, wire them into `eval_rhythm.py`.
- [ ] **Step 4: Run** the unit tests (PASS), then `rtk uv run python scripts/eval_rhythm.py --model beat_this --audio-dir <synthetic dir> --reference <reference wav>`; every gate above passes. If one cannot pass, report BLOCKED with the numbers — do not loosen a gate.
- [ ] **Step 5: Commit** `feat(rhythm): decode bar lengths and meter changes from downbeat activations`.

### Task 7: Model adapters and the analyzers

**Files:**
- Create: `DE/src/rhythm/infrastructure/__init__.py`, `DE/src/rhythm/infrastructure/beat_this_model.py`, `DE/src/rhythm/infrastructure/allinone_structure.py`, `DE/src/rhythm/analyzer.py`
- Test: `DE/tests/unit/rhythm/test_analyzer.py` (fakes), `DE/tests/integration/rhythm/test_models_on_synthetic.py` (skips when the `rhythm` extra is missing)

**Interfaces (Produces):**
```python
class BeatThisModel:            # BeatModel; adapter notes in task-6-report.md
    name = "beat_this-final0"
    def __init__(self, checkpoint: str | None = None) -> None   # env RHYTHM_BEAT_THIS_CKPT, else "final0" (torch hub cache)
    def track(self, audio_path: str) -> RawRhythm               # sub-frame refined beats; per-beat downbeat and beat activation
class AllInOneStructure:        # StructureModel
    name = "allinone-harmonix"
    def segment(self, audio_path: str, beats_s: np.ndarray, downbeats_s: np.ndarray) -> list[RawSection]

class RhythmAnalyzer:
    def __init__(self, beats: BeatModel, onset: Callable[[str], tuple[np.ndarray, float]]) -> None
    version: str                                                 # beats.name + "+decoder-1"
    def analyze(self, audio_path: str) -> RhythmAnalysis         # track -> regroup_compound -> decode_bars -> build_rhythm
class StructureAnalyzer:
    def __init__(self, model: StructureModel) -> None
    version: str
    def analyze(self, audio_path: str, rhythm: RhythmAnalysis, duration_ms: int) -> tuple[SongSection, ...]

def legacy_beat_grid(rhythm: RhythmAnalysis) -> BeatGrid | None     # None when unknown
def build_analyzers() -> tuple[RhythmAnalyzer | None, StructureAnalyzer | None]   # None per missing package/weights
def warm_up(analyzer: RhythmAnalyzer) -> None                       # one short clip
```
Neither `analyze` raises for bad audio: any model exception → `unknown_rhythm(...)` / `()`; `StructureAnalyzer.analyze` returns `()` for an unknown rhythm. `legacy_beat_grid`: first segment's tempo/meter/beats_per_bar, `first_beat_offset_ms = downbeats_ms[0]`, `downbeats_ms` = all downbeats, `tempo_confidence = meter_confidence`.

- [ ] Steps: failing tests (`test_model_crash_is_unknown_not_an_error`, `test_structure_crash_is_no_sections`, `test_unknown_rhythm_has_no_sections_and_no_legacy_grid`, `test_legacy_grid_from_first_segment`, `test_missing_checkpoint_means_no_rhythm_analyzer`; integration with the real Beat This!: the Task 20 gates on the synthetic songs; All-In-One integration marked slow and skipped unless `RHYTHM_SLOW=1`) → run (FAIL) → implement → run (PASS) → commit `feat(rhythm): Beat This! and All-In-One adapters and the analyzers`.

### Task 8: Use the analyzer in the engine; library tempo for unknown rhythm

**Files:**
- Modify: `DE/src/ingestion/infrastructure/mock_engine.py`, `DE/src/api/wiring.py`, `DE/src/ingestion/domain/ports.py` (`ChartSummary.tempo_bpm: float | None`), `DE/src/ingestion/infrastructure/postgres.py` + `memory.py` (list), `DE/src/api/schemas.py` (`ChartSummaryOut.tempo_bpm: float | None`)
- Delete: `DE/src/ingestion/infrastructure/beat_tracker.py` and its tests (replaced; its `_fallback` is the forbidden default)
- Test: `DE/tests/unit/ingestion/test_mock_engine.py`, `DE/tests/contract/test_analysis_engine_contract.py`, `DE/tests/unit/api/test_charts_list.py`

**Interfaces:**
- Consumes: `RhythmAnalyzer`, `build_analyzers`, `legacy_beat_grid`, `warm_up` (Task 7).
- Produces: `MockAnalysisEngine(..., rhythm_analyzer: RhythmAnalyzer | None = None, duration_reader=...)`; `model_version = f"fixture-rhythm-{analyzer.version}"` when given (a new version invalidates cached analyses, `ebcb627`).

Behaviour: for non-demo uploads with an analyzer, `metadata.rhythm` comes from `analyze` (off the event loop, `asyncio.to_thread`); `metadata.sections` stays `()` (sections arrive later from Task 21's background stage). Detected → `beat_grid = legacy_beat_grid(...)` and fixture chords re-laid one-chord-pattern-per-bar onto the **detected downbeats** (`_relay` takes `target_downbeats_ms: Sequence[int]` instead of a `BeatGrid`); chords before the first bar keep their proportional time. Unknown → `beat_grid` stays the fixture's (contract needs one; the UI ignores it because `rhythm.status == "unknown"`), chords re-laid proportionally on time, library `tempo_bpm` is `None`. Without an analyzer (extra or weights missing) → `metadata.rhythm` stays `None` (legacy path, never "detected").

- [ ] Steps: failing tests (`test_upload_gets_detected_rhythm`, `test_unknown_rhythm_keeps_chords_and_no_tempo_in_library`, `test_chords_relaid_on_detected_downbeats`, `test_demo_keeps_fixture_rhythm`, `test_no_analyzer_leaves_rhythm_none`, contract suite still green for every engine) → run (FAIL) → implement → run full `rtk uv run pytest -q` (PASS) → commit `feat(ingestion): analyse rhythm for every upload; drop the 4/4 tracker`.

### Task 21: Sections in a background stage after the chart opens

**Files:**
- Modify: `DE/src/analysis_contract/models.py` (+ fixtures, `openapi.json`, web types per R1), `DE/src/ingestion/domain/ports.py`, `memory.py`, `postgres.py` (charts + analysis cache), `DE/src/ingestion/application/executor.py`, `DE/src/ingestion/infrastructure/runner.py` (+ Celery task in `celery_app.py`), `DE/src/api/wiring.py`
- Create: `DE/src/ingestion/application/structure_stage.py`, `DE/tests/unit/ingestion/test_structure_stage.py`

**Interfaces (Produces):**
- Contract: `AnalysisMetadata.structure: Literal["pending", "done", "unavailable"] = "unavailable"`; fixtures that carry sections are `"done"`.
- `ChartRepository.replace_analysis_sections(chart_id, owner_id, *, sections: tuple[SongSection, ...], status: Literal["done", "unavailable"]) -> Chart | None` — does **not** bump `version` or `updated_at` (an AI-layer fill-in must not 409 a person's in-flight edit); `AnalysisCache.replace_sections(content_hash, model_version, sections, status)` updates the cached result the same way.
- `class StructureStage: __init__(analyzer: StructureAnalyzer, charts, cache, data_dir, timeout_s: float = 600); async def run(chart_id, owner_id) -> None` — never raises; one stage at a time per process (`asyncio.Semaphore(1)`), work in `asyncio.to_thread`; success → `done` + sections; exception, timeout, missing WAV or unknown rhythm → `unavailable` + `()`.

Behaviour: when a chart is stored with a detected rhythm and a `StructureAnalyzer` exists, it is stored with `structure="pending"` and the runner schedules the stage (in-process: a background task; Celery: a separate task on the same queue). A cache hit whose cached result is `done` copies sections and schedules nothing; `pending` in the cache (an earlier stage died) schedules the stage. Start-up recovery (`recover_orphans`) reschedules charts left `pending`, or marks them `unavailable` when their WAV is gone. No structure analyzer → `unavailable`.

- [ ] Steps: failing tests (`test_pending_chart_gets_sections_and_done`, `test_stage_failure_marks_unavailable`, `test_stage_timeout_marks_unavailable`, `test_sections_fill_in_does_not_bump_version`, `test_cache_hit_with_done_copies_sections`, `test_cache_hit_with_pending_schedules_stage`, `test_orphaned_pending_rescheduled_or_unavailable`, `test_only_one_stage_runs_at_a_time`, PG integration for both repository methods) → run (FAIL) → implement → run full `rtk uv run pytest -q` (PASS); `alembic` not needed (JSON fields) → commit `feat(ingestion): detect song sections in the background after the chart opens`.

### Task 9: Waveform peaks endpoint

**Files:** Create `DE/src/rhythm/peaks.py`; modify `DE/src/api/routers/charts.py`, `DE/src/api/schemas.py`, `export.py`. Test `DE/tests/unit/rhythm/test_peaks.py`, `DE/tests/unit/api/test_chart_peaks.py`.

**Interfaces (Produces):**
```python
PEAKS_RATE_HZ = 100
def compute_peaks(wav_path: Path) -> list[int]      # max |sample| per 10 ms window, scaled 0..255
class WaveformPeaksOut(_Strict): rate_hz: int; peaks: list[int]
GET /api/v1/charts/{chart_id}/peaks -> WaveformPeaksOut   # bearer auth, owner only
```
Cached as `data_dir/peaks/<content_hash>.json`; 404 when the chart has no stored WAV (YouTube/SoundCloud, or deleted). Reads the file in blocks (`soundfile.blocks`), off the event loop.

- [ ] Steps: failing tests (`test_peaks_length_is_duration_times_rate`, `test_silence_is_all_zero_and_full_scale_is_255`, `test_second_call_reads_the_cache`, `test_embedded_source_is_404`, `test_other_owner_is_404`) → FAIL → implement → PASS → commit `feat(api): waveform peaks for charts with stored audio`.

### Task 10: Re-detect rhythm for an existing chart

**Files:** Modify `DE/src/api/routers/charts.py`, `ports.py` + `memory.py` + `postgres.py` (`replace_analysis_rhythm`), `DE/src/api/errors.py` (code `rhythm_unavailable`). Test `DE/tests/unit/api/test_chart_redetect.py`.

**Interfaces (Produces):**
- `ChartRepository.replace_analysis_rhythm(chart_id, owner_id, *, rhythm: RhythmAnalysis, sections: tuple[SongSection, ...], model_version: str, now: datetime) -> Chart | None` (bumps `version`; keeps both edit layers).
- `POST /api/v1/charts/{chart_id}/rhythm/redetect -> Chart`: any role (owner only); 404 no stored WAV; 503 `rhythm_unavailable` when there is no `RhythmAnalyzer` (`build_analyzers()`); runs the rhythm `analyze` in a thread with a 240 s timeout (timeout → 503); stores `sections=()`, `structure="pending"` and schedules Task 21's stage when a `StructureAnalyzer` exists (else `"unavailable"`). Chords are **not** re-laid (the person may have edited them).

- [ ] Steps: failing tests (`test_redetect_replaces_rhythm_and_sections_and_bumps_version`, `test_redetect_keeps_chords_and_edit_layers`, `test_no_wav_is_404`, `test_no_analyzer_is_503`, `test_free_may_redetect`) → FAIL → implement → PASS → commit `feat(api): re-detect rhythm for a chart whose audio is still stored`.

## Part C — Rhythm on the client (web)

### Task 11: One rhythm engine in TypeScript with a shared golden file

**Files:**
- Run: `cd web && rtk npm run gen:api` (types for Task 1/2/9/10)
- Modify: `web/src/api/types.ts` (export `RhythmAnalysis`, `RhythmEdits`, `MeterSegment`, `MeterChange`, `ManualGrid`, `SongSection`, `SectionLabel`, `TimeSignature`, `WaveformPeaks`)
- Create: `contracts/fixtures/rhythm/rhythm_golden.json`, `web/src/rhythm/map.ts`, `web/src/rhythm/refit.ts`, `web/src/rhythm/map.test.ts`, `web/src/rhythm/refit.test.ts`
- Test (Python side, shape only): `DE/tests/unit/analysis_contract/test_rhythm_golden.py` — every `edits` in the golden validates as `RhythmEdits` against its `analysis`.

**Interfaces (Produces):**
```ts
export interface RhythmBar {
  index: number; startMs: number; endMs: number
  meter: TimeSignature
  /** Click/beat-line positions: `meter.numerator` of them, the first is the downbeat. */
  pulsesMs: number[]
  /** Indexes into pulsesMs that are accented (always contains 0). */
  accents: number[]
  tempoBpm: number
  /** Set on the first bar of a section. */
  section?: { label: SectionLabel; number: number | null; letter: string }
  /** The meter differs from the previous bar's (print it on the bar). */
  meterChange: boolean
}
export type RhythmMap =
  | { status: 'bars'; bars: RhythmBar[]; source: 'ai' | 'edited' | 'legacy' | 'manual' }
  | { status: 'unknown' }
export function rhythmMap(meta: AnalysisMetadata, edits: RhythmEdits | null): RhythmMap
// refit.ts — the "Chord ai way"
export function refitDownbeats(beatsMs: number[], activation: number[], beatsPerBar: number): number[]
export function scaleBeats(beatsMs: number[], activation: number[], scale: 0.5 | 1 | 2): { beatsMs: number[]; activation: number[] }
export function beatsPerBarFor(meter: TimeSignature, reference: MeterSegment): number
```
Order of application in `rhythmMap`: no `meta.rhythm` → legacy bars from `beat_grid` (today's `spansOf` logic moves here, `source: 'legacy'`); `rhythm.status === 'unknown'` → `manual_grid` bars if set (`source: 'manual'`) else `{status:'unknown'}`; otherwise `tempo_scale` → `meter` refit → `shift_beats` → `meter_changes` (each from its `at_ms` until the next) → sections (`edits.sections ?? meta.sections`), letters A, B, C… by label in order of first appearance. Pulses: when `numerator % beats_per_bar == 0` split each tracked beat evenly into `numerator / beats_per_bar`; otherwise spread `numerator` evenly over the bar. Last bar ends at `duration_ms`. `refitDownbeats`: phase p ∈ [0, B) maximising the mean activation of `beatsMs[p::B]`, ties → smaller p. `beatsPerBarFor`: `meter.numerator × reference.beats_per_bar / reference.time_signature.numerator`, rounded, ≥ 1.

- [ ] **Step 1: Golden file** — ≥ 14 cases `{name, metadata, edits, expect: {status, bars: [{startMs, meter, pulses, accents, section?}]}}`: legacy 4/4; legacy with `downbeats_ms`; detected 4/4; 6/8 (6 pulses, accents [0,3]); 12/8; 7/8; one 3/4 bar inside 4/4; tempo change; unknown; unknown + manual grid; refit 4/4 → 3/4; tempo ×2 and ×0.5; shift +1; a meter change at a beat; edited sections replacing AI ones.
- [ ] **Step 2: Tests** read the golden (`map.test.ts`: `every golden case maps to its bars`), plus `refit.test.ts`: `refit picks the phase with the strongest downbeats`, `ties take the earliest phase`, `scale 2 inserts midpoints with zero activation`, `scale 0.5 keeps the beats that carry the downbeats`. Python: `test_every_golden_edit_validates`.
- [ ] **Step 3: Run** `cd web && rtk npm test -- rhythm` and the Python test → FAIL.
- [ ] **Step 4: Implement** `map.ts`, `refit.ts`.
- [ ] **Step 5: Run** → PASS; `rtk npm run lint` clean; `map` of a 400-bar chart < 5 ms in vitest (`map.perf.test.ts`).
- [ ] **Step 6: Commit** `feat(web): one rhythm engine for bars, pulses, accents and sections, pinned by a golden file`.

### Task 12: Rhythm edits on the device (Free) and in the account (Pro)

**Files:**
- Create: `web/src/api/chartRhythm.ts`, `web/src/edit/localRhythm.ts`, `web/src/edit/useRhythmEdits.ts`, tests beside each.

**Interfaces (Produces):**
```ts
export function patchChartRhythm(client: ApiClient, chartId: string, baseVersion: number, edits: RhythmEdits | null): Promise<Chart>
export function redetectRhythm(client: ApiClient, chartId: string): Promise<Chart>
export function fetchPeaks(client: ApiClient, chartId: string): Promise<WaveformPeaks>
export interface RhythmEditsState {
  edits: RhythmEdits | null
  map: RhythmMap                       // rhythmMap(chart.metadata, edits)
  update(change: (current: RhythmEdits) => RhythmEdits): Promise<void>
  reset(): Promise<void>
  discard(): Promise<void>
  status: EditStatus; persistent: boolean
}
export function useRhythmEdits(chart: Chart, store?: LocalRhythm): RhythmEditsState
```
Same rules as `useChartEdits` (read its doc comment): one save at a time on the version the previous save returned; 403/409/network keep the edit on the device with its base version and status `local-only`/`conflict`; IndexedDB key `rhythm:<chartId>` in the existing `chart-edits` store (`LocalRhythm` mirrors `LocalEdits`, same `persistent` fallback). A chord save and a rhythm save share `chart.version`: both hooks read the version from the latest `Chart` the query cache holds (`queries.setQueryData(['chart', id], saved)` after each save).

- [ ] Steps: failing tests — `free edit is saved on the device and sends no request` (MSW: zero requests), `pro edit is patched and the next one builds on the returned version`, `409 keeps the edit and reports conflict`, `storage blocked keeps the edit for the session and persistent is false`, `reset sends null`, `a chord save then a rhythm save use consecutive versions` → FAIL → implement → PASS → commit `feat(web): keep rhythm corrections on the device for Free and in the account for Pro`.

### Task 13: Grid and metronome follow the rhythm map

**Files:**
- Modify: `web/src/grid/grid.ts` (`buildGrid(map: RhythmMap, durationMs: number, events)`), `web/src/grid/grid.test.ts`, `web/src/metronome/beats.ts`, `web/src/metronome/beats.test.ts`, `web/src/practice/useMetronome.ts` (+ test), every `buildGrid` caller
- Modify: `web/src/metronome/click.ts` (add timbre `'hihat'`)

**Interfaces:**
- `Bar` gains `pulsesMs: number[]` (replaces `beatsMs`; rename all uses), `accents: number[]`, `meter: TimeSignature`, `meterChange: boolean`, `section?: RhythmBar['section']`, `free: boolean`.
- `Grid` gains `rhythm: RhythmMap['status']`.
- Unknown map → one `free: true` "bar" per chord event (`pulsesMs: []`, no meter); loops select by those cells; Song Sync metronome off (button disabled with the "chưa biết nhịp" hint), manual metronome still works.
- `songBeats(grid)` emits every pulse, `accent: bar.accents.includes(i)`; `manualBeats(bpm, meter: TimeSignature, accents: number[])` replaces `(bpm, beatsPerBar)`; for x/8 meters the manual `bpm` counts the dotted-quarter (6/8, 12/8) or eighth (5/8, 7/8) as shown on the control bar.
- `useMetronome` options: `{ transport, grid, controller, rate, songSync }` + `meter`/`tempoBpm` of the bar being played (read from `grid` at the playhead) instead of fixed `tempoBpm/beatsPerBar`; count-in uses the meter and tempo of the bar the song will start from.

- [ ] Steps: failing tests — `six-eight bar has six pulses accented on one and four`, `three-four bar inside four-four`, `unknown rhythm gives one free cell per chord and no pulses`, `song beats accent per bar`, `manual seven-eight accents`, `count-in uses the meter of the starting bar`, `song sync is unavailable while rhythm is unknown`; existing grid/metronome/NFR-04 tests updated, not deleted → FAIL → implement → PASS (`rtk npm test`) → commit `feat(web): bars, beat lines and metronome follow the detected meter`.

## Part D — Practice layout (web)

### Task 14: Control bar with the metronome on it

**Files:**
- Create: `web/src/practice/ControlBar.tsx`, `web/src/practice/ControlBar.test.tsx`, `web/src/practice/BeatLights.tsx`, `web/src/practice/BpmField.tsx`, `web/src/practice/MeterSelect.tsx`
- Delete: `MetronomePanel.tsx`, `TransportBar.tsx`, `ChordModeToggle.tsx`, `HarmonyToggle.tsx`, `LoopControls.tsx` (their tests move into `ControlBar.test.tsx`; every behaviour they test keeps a test)

**Interfaces (Produces):** `ControlBar` props: everything `TransportBar` + `MetronomePanel` + the two toggles + `LoopControls` take today, plus `meterChip: ReactNode` (Task 18 fills it). Layout per `controlbar-v2.html`:
- Main row, left → right: ⏮ ▶ time/total · **Click** + `BeatLights` (one light per pulse of the current bar, accents amber, current pulse teal; lit from the scheduler's beat callback via a ref, no React render per beat) · `BpmField` (−/+ step 1, Shift step 0.1, wheel, vertical drag 1 BPM / 4 px, typed value, **Tap**) · `MeterSelect` (2/4, 3/4, 4/4, 5/4, 6/8, 7/8, 12/8) · Count-in · speed · Loop (shows "ô 9–12", clear) · key + `meterChip` · Basic/Precise · pop/jazz · Roman on/off · ▾.
- ▾ opens a **second horizontal row directly under the bar** (not a popover): Theo bài / Tự đặt, timbre (Gỗ / Beep / Hi-hat), volume, offset −/+ (±250 ms, ↺). Open/closed remembered in `localStorage` (try/catch).
- **Theo bài:** BPM and meter show the bar being played; changing the meter calls `rhythm.update(e => ({...e, meter}))`, ×2/÷2 buttons beside BPM set `tempo_scale`, a typed BPM in song mode is not allowed (field read-only with a tooltip: tempo comes from the song; use ×2/÷2 or Tự đặt). **Tự đặt:** BPM and meter only drive `manualBeats`.
- Free without Song Sync keeps today's gate (`UpgradePrompt`).

- [ ] Steps: failing tests — `bpm plus minus shift wheel drag and typing`, `tap sets bpm`, `meter select in manual mode changes only the click`, `meter select in song mode saves a rhythm edit`, `expanded row is a row under the bar and remembers being open`, `beat lights follow pulses without re-rendering` (render count), all migrated TransportBar/Metronome/toggle/loop tests → FAIL → implement → PASS → commit `feat(web): DAW-style control bar with the metronome, tempo and meter on it`.

### Task 15: Waveform strip (close-up, scrolling, drag to seek)

**Files:** Create `web/src/practice/WaveStrip.tsx`, `web/src/practice/WaveStrip.test.tsx`, `web/src/practice/useWaveDrag.ts`.

**Interfaces (Produces):** `<WaveStrip chartId transport grid effectiveEvents mode style keyRef peaks={WaveformPeaks | null} onSeek(ms) />`.
- Canvas, 6 s visible window (`WINDOW_MS = 6000`), playhead fixed at the centre, time ruler with a label every second, faint bar/pulse lines from `grid`, **large chord labels** (formatted with `formatChord`) at each chord start. Redrawn in `requestAnimationFrame` from `transport.currentTimeMs()`; no React state per frame.
- Drag horizontally to scrub: while dragging the view follows the pointer; on release `onSeek(ms)`, and playback resumes if it was playing. Keyboard: ←/→ when focused seek 1 s (Shift 5 s).
- `peaks === null` (YouTube/SoundCloud or 404): ruler + chord labels, no wave.

- [ ] Steps: failing tests — `draws chord labels for the visible window` (mock canvas context records `fillText`), `drag seeks to the released position and resumes playback`, `no peaks still draws ruler and chords`, `does not re-render per frame` → FAIL → implement → PASS → commit `feat(web): scrolling waveform strip with chord labels and drag to seek`.

### Task 16: Lead-sheet grid (bars in rows, chords on their beat, sections, meter changes)

**Files:** Modify `web/src/practice/SmartGrid.tsx` and its tests (`SmartGrid*.test.tsx`), `web/src/practice/usePlayhead.ts`.

Per `grid.html` option 3:
- Rows of 4 bars; bar number top-left; bar lines; **faint pulse lines** from `bar.pulsesMs`; each chord placed at the horizontal position of its start inside the bar (`(start - bar.startMs) / (bar.endMs - bar.startMs)`), Roman numeral under it; a bar identical to the previous one (same chords at the same offsets) shows `%`.
- `bar.meterChange` → the meter printed at the bar's start (e.g. `3/4`); `bar.section` → a section heading (`[A] Verse 1`) and the section **starts a new row** (rows are 4 bars counted from the section start).
- `free` cells (unknown rhythm): one cell per chord, no bar numbers or lines, wrapping freely.
- Playhead: a vertical line moving across the current bar (rAF, `data-current` as today); the current row is kept in view (`scrollIntoView({block:'nearest'})` only when the row changes).
- Keeps: click to seek, Shift-click/drag to loop, NFR-01, `sameBar` memo (extend it with pulses/section/meterChange).

- [ ] Steps: failing tests — `chord sits at its beat position`, `repeated bar shows percent`, `section starts a new row with its letter and label`, `meter change printed on the bar`, `unknown rhythm shows free cells`, `current row scrolls into view only when the row changes`, existing seek/loop/edit/harmony tests still pass → FAIL → implement → PASS; re-run `E2E_PREVIEW=1` 400-bar measurement (Task 19) → commit `feat(web): lead-sheet grid with beat positions, sections and meter changes`.

### Task 17: Grid context menu — edit chords, bars and sections

**Files:** Create `web/src/practice/BarMenu.tsx`, `web/src/practice/SectionEditor.tsx`, tests. Modify `SmartGrid.tsx` (open on double-click, right-click, or `Enter`/`ContextMenu` key on a focused bar).

Menu items: **Sửa hợp âm…** (opens the existing `EditChordModal`; the old standalone button is removed) · **Phách 1 sớm hơn / muộn hơn một phách** (`shift_beats ∓ 1`) · **Ô này có N phách…** (adds a `MeterChange` at the bar and one restoring the previous meter at the next bar) · **Đổi nhịp từ ô này…** (one `MeterChange`) · **Bắt đầu phần mới ở đây…** / **Sửa phần…** / **Xoá phần** (`SectionEditor`: label from the fixed vocabulary + optional number; writes the full `sections` list) · **Về bản của AI (nhịp)** (`rhythm.reset()`). Menu is keyboard-operable (arrow keys, Esc).

- [ ] Steps: failing tests — `double-click and context-menu key open the menu`, `shift earlier saves shift -1`, `bar with three beats adds two meter changes`, `new section here splits the section at the bar`, `reset rhythm clears the layer`, `edit chord opens the existing modal` → FAIL → implement → PASS → commit `feat(web): correct bars, meters and sections from the grid`.

### Task 18: Meter chip, unknown-rhythm prompt, old-chart notice

**Files:** Create `web/src/practice/MeterChip.tsx`, `web/src/practice/RhythmNotice.tsx`, tests.

- `MeterChip` (next to the key, always the song's rhythm, every role): shows the meter of the bar being played and `· hoặc 6/8?` when `rhythm.alternative` is set and no `edits.meter`; clicking the alternative saves `meter`; a menu offers every meter, ×2/÷2 and "Về bản của AI".
- `RhythmNotice`: `map.status === 'unknown'` → "Chưa nhận diện được nhịp của bài" + meter select + Tap (≥ 4 taps aligned to the playhead → `manual_grid`); `map.source === 'legacy'` → "Nhịp của bài này chưa được nhận diện" + **Nhận diện lại nhịp** when `source.playback.kind === 'file'` (calls `redetectRhythm`, spinner, 503 → "Máy chủ chưa cài bộ nhận diện nhịp"); `metadata.structure === 'pending'` → a small "Đang nhận diện phần bài…" note, and the chart query refetches every 15 s until it is `done` or `unavailable` (sections then appear in the grid without a reload).

- [ ] Steps: failing tests — `alternative is offered and one click saves it`, `no alternative after the person chose`, `pending structure shows the note and refetches until done`, `unknown shows the prompt and four taps create a manual grid`, `legacy chart with stored audio offers re-detect`, `embedded legacy chart has no re-detect button`, `503 shows the not-installed message` → FAIL → implement → PASS → commit `feat(web): meter chip, unknown-rhythm prompt and re-detect for old charts`.

### Task 19: Assemble the page, i18n, end-to-end and measurements

**Files:** Modify `web/src/practice/PracticePage.tsx`, `web/src/i18n/messages.ts`, `web/e2e/practice.spec.ts`, `web/e2e/harmony.spec.ts`; create `web/e2e/rhythm.spec.ts`; update `.agents/context/context.md`, `.agents/memory/memory.md`.

Page order (mockup A): `ControlBar` → `WaveStrip` → lead-sheet `SmartGrid` → a collapsible, empty piano dock placeholder (`data-testid="piano-dock"`, filled by part 2). The embedded YouTube/SoundCloud frame moves into the right side of the control-bar area on wide screens and above the strip on narrow ones; the page is usable at 360 px wide (stacked, no horizontal scroll).

- [ ] **Step 1: e2e** (`E2E_BACKEND=1`): demo `waltz_g_3_4` shows 3 pulses per bar and 3 beat lights; `compound_6_8_e` shows 6 with accents 1 and 4; drag the strip to 0:30 and the time reads 0:30; Free changes the meter to 6/8, reloads, still 6/8, and no `PATCH /rhythm` was sent; Pro does the same and the request is sent; a section heading is visible and starts a row; an upload of the synthetic `silence` song shows the unknown-rhythm prompt and no bar numbers.
- [ ] **Step 2: Run** `rtk npm run test:e2e` → new tests FAIL until wired; wire the page; → PASS. Existing e2e updated for the moved controls, none deleted.
- [ ] **Step 3: Measure** (production build, `E2E_PREVIEW=1`, 4× throttle): one chord edit and one rhythm edit on a 400-bar chart ≤ 50 ms; playhead/strip frame time (NFR-01). Record numbers in `memory.md`.
- [ ] **Step 4: Verify all**: `cd DE && rtk uv run pytest -q && rtk uv run ruff check . && rtk uv run ruff format --check .`; `cd web && rtk npm test && rtk npm run lint && rtk npm run build`. Update `context.md` (milestone row, endpoints `PATCH /rhythm`, `POST /rhythm/redetect`, `GET /peaks`, open risks: detector limits from Task 6).
- [ ] **Step 5: Commit** `feat(web): DAW-style practice page; e2e for meters, sections and rhythm edits; docs`.
