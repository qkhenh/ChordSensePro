# M4 Harmony & Chord Editing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show each chord's Roman numeral and suggested scale on the grid, and let a person correct a wrong chord (kept on this device for Free, saved to the cloud for Pro).

**Architecture:** One harmony engine in TypeScript (`web/src/harmony/`) derives Roman numerals, scales and spellings from `(key, chord)`; Python only parses and validates chord symbols (`PATCH` rejects a bad one). Both sides are pinned by shared golden files in `contracts/fixtures/harmony/`. A correction is an `EventOverride` of op `set` on the existing layered chart (`ai_events` + `overrides`); the AI baseline is never touched, so "Reset to AI" is just an empty override list.

**Tech Stack:** Python 3.11 / FastAPI / Pydantic 2 / SQLAlchemy (DE); React 19 / TS 6 / Vitest / Testing Library / MSW / Playwright (web); IndexedDB through a thin wrapper (no new dependency).

**Spec:** `.agents/context/implementation-plan.md` §3 "MILESTONE 4" (tasks 4.1–4.4; 4.5–4.7 are P2 and out of scope), `markdown/Lý Thuyết Hợp Âm Jazz.md` for the harmony rules, `.agents/memory/memory.md` for the M3 ADRs.

## Global Constraints

- Run every command prefixed with `rtk` (`rtk uv run pytest`, `rtk npm test`); backend work in `DE/`, frontend in `web/`.
- TDD: the failing test is written and seen failing before the code (project rule `CLAUDE.md §4.1`).
- DE stores chord roots **sharp-canonical** (`RootNote`: `C, C#, D, D#, E, F, F#, G, G#, A, A#, B`); the spelling a person sees (`Bb`, not `A#`) is decided on the client from the key.
- Event `symbol` must equal `chord_symbol(chord)` (existing `ChordEvent` validator); `PATCH` can therefore only store a symbol the contract itself would produce.
- Recomputing Roman/scale after an edit: **≤ 50 ms at 400 events** (NFR-03), measured under 4× CPU throttle.
- A Free user's edit never issues a write request to the API (checked with MSW "no request").
- Roman rules: upper case for major and dominant, lower case for minor, `°` diminished triad, `ø` half-diminished, accidentals `♭`/`♯` before the numeral, measured from the **major scale** of the tonic in both modes (parallel major), so `Cmaj7` in A minor is `♭IIImaj7`, `G7` is `♭VII7`, `E7` is `V7` (ruling in Task 4: the plan first said natural minor, which contradicted its own `♭VII7`).
- `Role` Pro set is `paid|teacher|student` (`entitlements.ts`, `PRO_ROLES`); everyone else is Free.
- No new runtime dependencies. Do not push or open a PR.

## Review Focus

- Enharmonics: a chord stored as `A#` in the key of F or Bb must display `Bb`; in B major or G# minor `A#` stays sharp. Pinned in Task 3.
- Hostile symbols: `""`, `H7`, `C/C`, `Cmaj7 ` (trailing space), `C#b`, a 200-character string. Python and TS must both reject them without throwing anything but their invalid-symbol error. Pinned in Task 1.
- Two devices: editing from a stale `version` returns 409 and the UI says so instead of overwriting; replaying the same body is a no-op, not a conflict. Pinned in Task 4 and Task 9.
- Storage blocked: IndexedDB unavailable (private window) must not break editing; the edit lasts for the session and a notice says it will not be kept. Pinned in Task 8.
- Big chart: 400 events edited repeatedly stays inside the 50 ms budget and the grid still never re-renders per frame. Pinned in Task 9.

---

### Task 1: Chord symbol parser (Python + TypeScript) with a shared golden file

**Files:**
- Create: `contracts/fixtures/harmony/symbols_golden.json`
- Create: `DE/src/analysis_contract/symbols.py`, `DE/tests/unit/analysis_contract/test_symbols.py`
- Create: `web/src/harmony/symbol.ts`, `web/src/harmony/symbol.test.ts`

**Interfaces:**
- Produces (Python): `class InvalidSymbol(ValueError)`; `def parse_symbol(text: str) -> ChordLabelDTO` — accepts sharp or flat roots (`Bb`→`A#`) and the suffixes `chord_symbol` emits (`m`, `7`, `maj7`, `m7b5`, `dim`, `dim7`, `sus`, `add9`, `9`, `maj9`, `7b9`, `7#9`, `11`, `13`, `7alt`, `aug`, …) plus a `/bass`.
- Produces (TS): `export class InvalidSymbol extends Error`; `export function parseSymbol(text: string): ChordLabel` (`ChordLabel` is the generated `ChordLabelDTO` type, see `web/src/api/types.ts`).
- Golden shape: `{ "valid": [{ "text": "Bbmaj7/D", "chord": { "root": "A#", "quality": "major", "extension": "maj7", "bass": "D" }, "symbol": "A#maj7/D" }], "invalid": ["", "H7", "C/C", ...] }`.

- [ ] **Step 1: Write the golden file.** `valid` must cover every one of the 12 roots × the five qualities × each extension `chord_symbol` can render (generate by script from `chord_symbol` once, then commit the JSON; hand-add flat spellings `Db`, `Eb`, `Gb`, `Ab`, `Bb`, slash chords `C/E`, `G7/B`, and `dim7` vs `m7b5`). `invalid` must contain the Review Focus list above.
- [ ] **Step 2: Write both test files** — `test_every_valid_text_parses_to_its_chord_and_symbol`, `test_every_invalid_text_raises_invalid_symbol`, and `test_chord_symbol_of_the_parsed_label_is_the_canonical_symbol`; the TS file has the same three tests reading the same JSON.
- [ ] **Step 3: Run both and see them fail.** Run: `cd DE && rtk uv run pytest tests/unit/analysis_contract/test_symbols.py -v` and `cd web && rtk npm test -- harmony/symbol`. Expected: FAIL (module not found).
- [ ] **Step 4: Implement `parse_symbol` / `parseSymbol`.** Longest-suffix match against a table derived from `ChordLabel.display_name`; the same table in both languages. Reject anything with whitespace, more than 32 characters, or `bass == root` (`ChordLabelDTO` already enforces the last one).
- [ ] **Step 5: Run both suites.** Expected: PASS; also `rtk uv run ruff check src tests` and `rtk npm run lint` clean.
- [ ] **Step 6: Commit** — `feat(harmony): parse chord symbols in Python and TypeScript against one golden file`.

### Task 2: Store a person's corrections — repository and `PATCH /charts/{id}/events`

**Files:**
- Modify: `DE/src/ingestion/domain/ports.py` (`ChartRepository`), `DE/src/ingestion/infrastructure/memory.py`, `DE/src/ingestion/infrastructure/postgres.py`
- Modify: `DE/src/api/routers/charts.py`, `DE/src/api/schemas.py`
- Test: `DE/tests/unit/api/test_chart_events.py`, `DE/tests/unit/ingestion/test_chart_repository_overrides.py`, extend the repository contract/integration tests that already cover `ChartRepository`

**Interfaces:**
- Produces: `ChartRepository.replace_overrides(chart_id: UUID, owner_id: UUID, *, expected_version: int, overrides: tuple[EventOverride, ...], now: datetime) -> Chart | None` — atomic compare-and-swap on `version`; returns the updated chart (`version + 1`, `is_customized = bool(overrides)`, `updated_at = now`) or `None` when the version no longer matches or the chart is not the owner's.
- Produces (HTTP): `PATCH /api/v1/charts/{chart_id}/events` with body `EventsPatch { base_version: int, overrides: list[EventOverride] }` → `200 Chart`.
  - Same `overrides` as the stored ones → `200`, unchanged (idempotent; no version bump, no 409 even if `base_version` is stale).
  - Different and `base_version != chart.version` → `409` with the current `version` in the error body.
  - Role not in `PRO_ROLES` → `403` (the client keeps the edit locally).
  - An override whose event breaks `Chart` rules (unknown/duplicate id, overlap after `apply_overrides`, symbol not equal to `chord_symbol(chord)`) → `422`.
  - Someone else's chart → `404`.

- [ ] **Step 1: Write the failing tests** in `test_chart_events.py` (use the existing API test client fixtures): `test_patch_sets_overrides_and_bumps_version`, `test_replaying_the_same_patch_changes_nothing`, `test_stale_base_version_is_409_with_current_version`, `test_free_role_is_403`, `test_symbol_that_does_not_match_the_chord_is_422`, `test_overlapping_override_is_422`, `test_empty_overrides_reset_to_the_ai_baseline`, `test_someone_elses_chart_is_404`. Repository test: `test_replace_overrides_is_compare_and_swap` (second call with the old version returns `None`).
- [ ] **Step 2: Run them and see them fail.** Run: `cd DE && rtk uv run pytest tests/unit/api/test_chart_events.py tests/unit/ingestion/test_chart_repository_overrides.py -v`. Expected: FAIL (route/method missing).
- [ ] **Step 3: Implement** the port method (memory: replace under the same dict; Postgres: single `UPDATE … WHERE id=:id AND owner_id=:owner AND version=:expected RETURNING …`), then the route. Validate by constructing `Chart(**chart.model_dump(), overrides=…)` and calling `apply_overrides`, mapping `ValueError` to 422 in the repo's existing error shape (`DE/src/api/errors.py`).
- [ ] **Step 4: Regenerate the contract and types.** Use the repo's existing generation step (see `.agents/memory/memory.md` "contracts"): `contracts/openapi.json` then `web/src/api/generated/`. Run `cd web && rtk npm test -- api/contract` — Expected: PASS (drift check green).
- [ ] **Step 5: Run** `rtk uv run pytest` (whole backend). Expected: all pass, integration tests skip without Postgres.
- [ ] **Step 6: Commit** — `feat(api): PATCH chart events with version lock, idempotent replay and Pro-only cloud saves`.

### Task 3: Harmony core — pitch classes, key-aware spelling, golden file

**Files:**
- Create: `contracts/fixtures/harmony/harmony_golden.json`
- Create: `web/src/harmony/pitch.ts`, `web/src/harmony/spell.ts`, `web/src/harmony/spell.test.ts`

**Interfaces:**
- Produces: `export const SHARP_ROOTS: readonly RootNote[]`; `export function semitone(root: RootNote): number` (C=0); `export function spellRoot(root: RootNote, key: { tonic: RootNote; mode: 'major' | 'minor' }): string` — returns `Bb` not `A#` when the key uses flats; `export function spellChord(chord: ChordLabel, key: KeyRef): { root: string; bass: string | null }`.
- Golden shape (`harmony_golden.json`): `{ "spelling": [{ "key": "F major", "root": "A#", "spelled": "Bb" }, …], "roman": [] , "scales": [] }` — Task 4 and 5 fill `roman` and `scales`.

- [ ] **Step 1: Write `spell.test.ts` and the `spelling` golden cases:** `A#` in F major, Bb major, G minor, Eb major → `Bb`; `A#` in B major, G# minor, E major → `A#`; `C#` in D major → `C#`; `Db`-side roots in Ab major/F minor → `Db`; all 12 roots in all 24 keys produce a name in `{C, C#/Db, …}` matching the key's accidental family; `test_semitone_roundtrip`.
- [ ] **Step 2: Run:** `cd web && rtk npm test -- harmony/spell`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** with the flat-key rule: a key spells with flats when its tonic is in `{F, A#, D#, G#, C#(minor Db), F#(Gb)}` per the circle of fifths, else sharps; document the tonic table inline.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** — `feat(harmony): pitch classes and key-aware chord spelling`.

### Task 4: Roman numerals

**Files:**
- Create: `web/src/harmony/roman.ts`, `web/src/harmony/roman.test.ts`
- Modify: `contracts/fixtures/harmony/harmony_golden.json` (`roman` section)

**Interfaces:**
- Consumes: `semitone`, `KeyRef` from Task 3.
- Produces: `export function romanNumeral(chord: ChordLabel, key: KeyRef): string` — e.g. `Imaj7`, `ii7`, `V7`, `viiø`, `♭VII7`, `♯iv°`, `I/III` for slash chords (bass shown as its own numeral).

- [ ] **Step 1: Fill the golden `roman` cases (from the spec):** C major `Cmaj7→Imaj7`, `Dm7→ii7`, `Em7→iii7`, `Fmaj7→IVmaj7`, `G7→V7`, `Am7→vi7`, `Bm7b5→viiø`; A minor `Am7→i7`, `Dm7→iv7`, `E7→V7`, `Cmaj7→♭IIImaj7`, `G7→♭VII7`; Eb major with `Bb7→V7` (stored `A#`); chromatic `Db7` in C → `♭II7`; `C/E` in C → `I/III`; `Bdim7` → `vii°7`; sus and add9 keep their suffix; **all 12 roots × 5 qualities in all 24 keys return a non-empty string without throwing**.
- [ ] **Step 2: Write `roman.test.ts`** reading the file, plus `test_transposing_key_and_chord_by_the_same_interval_keeps_the_numeral` as a property test over every semitone shift.
- [ ] **Step 3: Run:** `rtk npm test -- harmony/roman`. Expected: FAIL.
- [ ] **Step 4: Implement `romanNumeral`.** Degree = `(semitone(root) − semitone(tonic)) mod 12` mapped on the major (or natural-minor) scale degrees table; accidental when the degree is not diatonic; case from quality; suffix = the chord's symbol suffix without the root and without the `m` that case already carries.
- [ ] **Step 5: Run.** Expected: PASS. Cross-check by hand that every case agrees with `markdown/Lý Thuyết Hợp Âm Jazz.md` (DoD: zero disagreements); note any disagreement in the ledger.
- [ ] **Step 6: Commit** — `feat(harmony): Roman numerals against a golden file`.

### Task 5: Chord-scale suggestions

**Files:**
- Create: `web/src/harmony/scales.ts`, `web/src/harmony/scales.test.ts`
- Modify: `contracts/fixtures/harmony/harmony_golden.json` (`scales` section)

**Interfaces:**
- Consumes: `romanNumeral`, `semitone`, `spellRoot`.
- Produces: `export type ScaleName = 'Ionian' | 'Dorian' | 'Phrygian' | 'Lydian' | 'Mixolydian' | 'Aeolian' | 'Locrian' | 'Altered' | 'Lydian ♭7' | 'Diminished (W-H)' | …`; `export interface ScaleSuggestion { primary: { name: ScaleName; root: string }; alt: { name: ScaleName; root: string }[]; notes: string[] }`; `export function scaleFor(chord: ChordLabel, key: KeyRef): ScaleSuggestion` — `notes` are the chord tones spelled for the key (used by the tooltip in Task 6).

- [ ] **Step 1: Golden `scales` cases:** C major `Imaj7→Ionian`, `ii7→Dorian`, `iii7→Phrygian`, `IVmaj7→Lydian`, `V7→Mixolydian`, `vi7→Aeolian`, `viiø→Locrian`; `G7alt`/`G7b9` in C → primary `Altered` with `Mixolydian ♭9 ♭13` in alt; `dim7` → whole-half diminished; Eb major spells the scale root `Bb`; chord tones of `Cmaj9` are `C E G B D`.
- [ ] **Step 2: Test:** `scales.test.ts` reads the file; `test_every_chord_has_a_primary_scale` over all 12 roots × 5 qualities × every extension.
- [ ] **Step 3: Run.** Expected: FAIL.
- [ ] **Step 4: Implement** the table keyed on `(quality, extension)` and function (diatonic degree), falling back to a quality-only default so no chord is ever without a primary.
- [ ] **Step 5: Run.** Expected: PASS.
- [ ] **Step 6: Commit** — `feat(harmony): chord-scale mapping with alternatives`.

### Task 6: Show harmony on the grid (pop/jazz style, Roman + scale line, tooltip)

**Files:**
- Modify: `web/src/format/chord.ts` (+ `chord.test.ts`), `web/src/practice/SmartGrid.tsx`, `web/src/practice/PracticePage.tsx`, `web/src/i18n/messages.ts`
- Create: `web/src/practice/useHarmonyView.ts`, `web/src/practice/HarmonyToggle.tsx` (+ tests)

**Interfaces:**
- Consumes: Tasks 3–5.
- Produces: `export type ChordStyle = 'pop' | 'jazz'`; `formatChord(event, mode, style = 'pop', key?: KeyRef)` — jazz style writes `-7`, `Δ7`, `ø`, `°`; names are key-spelled when `key` is given. `useHarmonyView(): { style: ChordStyle; showHarmony: boolean; set…}` remembered in `localStorage` like `useChordMode`. `SmartGrid` gets `key: KeyRef`, `style`, `showHarmony` props; with `showHarmony` each chord shows its Roman numeral and primary scale beneath it, and `title` carries the chord tones.

- [ ] **Step 1: Tests:** `formatChord` — `Am7` pop → `Am7`, jazz → `A-7`; `Cmaj7` jazz → `CΔ7`; `Bm7b5` jazz → `Bø`; `A#` in Bb → `Bb7`. `SmartGrid.harmony.test.tsx` — with `showHarmony` the cell contains `ii7` and `Dorian`; the tooltip lists `D F A C`; the cell is not re-rendered when only `data-current` changes (reuse the render-count approach in `SmartGrid.test.tsx`). `HarmonyToggle.test.tsx` — toggles persist in `localStorage` and survive it being blocked.
- [ ] **Step 2: Run.** `rtk npm test -- format/chord practice/SmartGrid practice/HarmonyToggle`. Expected: FAIL.
- [ ] **Step 3: Implement.** Keep `BarCell` memoised: extend `sameCell` so a style/harmony change re-renders only when the rendered text differs. Derive Roman/scale once per `(chord, key)` in a `useMemo`'d lookup, not per frame. Add the Vietnamese and English strings next to the existing `practice.*` keys.
- [ ] **Step 4: Run the whole web suite** `rtk npm test` and `rtk npm run lint` and `rtk npx tsc -b`. Expected: all green.
- [ ] **Step 5: Commit** — `feat(web): show Roman numerals, chord scales and jazz-style symbols on the grid`.

### Task 7: Equivalent-chord suggestions (Exact / Partial)

**Files:**
- Create: `web/src/harmony/equivalents.ts`, `web/src/harmony/equivalents.test.ts`

**Interfaces:**
- Produces: `export interface Equivalent { chord: ChordLabel; match: 'exact' | 'partial'; missing: string[] }`; `export function equivalents(chord: ChordLabel): Equivalent[]` — other chords made of the same pitch classes (`exact`) or the same minus the 3rd/5th (`partial`), sorted exact first, never containing `chord` itself, at most 12 results.

- [ ] **Step 1: Tests:** `Cmaj9` has exact `Em7/C`; `G/C` is a `partial` of `Cmaj7` with `missing: ['3rd']` pitch-wise; `C` triad has no exact equivalent other than itself; result excludes the input; every result round-trips through `parseSymbol(chord_symbol)`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** by pitch-class sets over the 12 roots × the contract's qualities/extensions; cache the table once at module load.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** — `feat(harmony): exact and partial equivalent chords`.

### Task 8: Edit store — IndexedDB for Free, API for Pro, Reset to AI

**Files:**
- Create: `web/src/edit/localEdits.ts`, `web/src/edit/useChartEdits.ts` (+ tests), `web/src/api/chartEdits.ts` (+ test)
- Modify: `web/src/practice/entitlements.ts` (+ test), `web/src/test/server.ts` handlers if needed

**Interfaces:**
- Consumes: `applyOverrides` (`web/src/grid/effective.ts`), the generated `EventOverride`, `ApiClient.request`.
- Produces:
  - `entitlementsFor(role).editCloud: boolean` (true for Pro roles).
  - `patchChartEvents(client: ApiClient, chartId: string, baseVersion: number, overrides: EventOverride[]): Promise<Chart>` — `ApiError` with `status 409` is surfaced unchanged.
  - `localEdits.load(chartId): Promise<EventOverride[]>`, `localEdits.save(chartId, overrides): Promise<void>`, `localEdits.clear(chartId)`; falls back to an in-memory map when IndexedDB throws, and exposes `localEdits.persistent: boolean`.
  - `useChartEdits(chart: Chart): { overrides: EventOverride[]; effective: ChordEvent[]; setChord(eventId: string, chord: ChordLabel): Promise<void>; reset(): Promise<void>; status: 'idle' | 'saving' | 'conflict' | 'local-only'; persistent: boolean }`. Pro → `patchChartEvents` then update the cached chart; Free → `localEdits`; a 403 from the API falls back to local; a 409 sets `status: 'conflict'` and keeps the local edit visible.

- [ ] **Step 1: Tests:** `useChartEdits.free.test.tsx` — a Free edit stores locally, changes `effective`, and **MSW records zero requests** to `PATCH /charts/*`; `useChartEdits.pro.test.tsx` — a Pro edit sends `base_version = chart.version` and the response replaces the chart; `409` → `status 'conflict'`; `403` → falls back to local; `reset()` sends `overrides: []` (Pro) or clears storage (Free); `localEdits.test.ts` — works, and still works for the session when `indexedDB.open` throws (`persistent === false`); an edit that would overlap is rejected with `OverlapError` and changes nothing.
- [ ] **Step 2: Run.** `rtk npm test -- edit api/chartEdits practice/entitlements`. Expected: FAIL.
- [ ] **Step 3: Implement.** `setChord` builds an override `{ event_id, op: 'set', event: { ...base, chord, symbol: <canonical symbol>, is_user_edited: true } }` where the symbol comes from the same canonical builder `parseSymbol` is tested against (add `chordSymbol(chord)` to `web/src/harmony/symbol.ts` if missing, pinned by the Task 1 golden `symbol` field).
- [ ] **Step 4: Run** the suite, lint and `tsc -b`. Expected: green.
- [ ] **Step 5: Commit** — `feat(web): chord corrections saved locally for Free and to the API for Pro`.

### Task 9: Edit marker modal and wiring into the practice page

**Files:**
- Create: `web/src/practice/EditChordModal.tsx`, `web/src/practice/EditChordModal.test.tsx`
- Modify: `web/src/practice/SmartGrid.tsx` (open the modal), `web/src/practice/PracticePage.tsx` (use `useChartEdits().effective` instead of `applyOverrides(chart.ai_events, chart.overrides)`), `web/src/i18n/messages.ts`, `web/src/practice/PracticePage.test.tsx`

**Interfaces:**
- Consumes: Tasks 1, 5, 7, 8.
- Produces: `EditChordModal({ event, key, onApply(chord: ChordLabel), onReset(), onClose() })` — steps: (1) suggested equivalents grouped Exact / Partial; (2) picker for root, quality, extension, bass; (3) a typed custom symbol validated with `parseSymbol` (inline error on `InvalidSymbol`); a "Reset to AI" button on a user-edited event. Open it with the context action on a bar cell (a visible "Edit chord" button on the focused cell and the `E` key), never on a plain click (click still seeks). No fork UI in this milestone (non-goal below).

- [ ] **Step 1: Tests:** `EditChordModal.test.tsx` — shows `Em7/C` under Exact for `Cmaj9`; typing `H7` shows an inline error and disables Apply; choosing a suggestion calls `onApply` with that chord; `Escape` closes; focus is trapped and returned to the cell. `PracticePage.test.tsx` — editing `Dm7`→`D7` updates the grid label, the Roman numeral and the scale; Free user: no `PATCH` request; Pro: one `PATCH` with the right body; a 409 shows a banner with a reload action; the page does not re-render per frame while playing (existing assertion still passes); the 400-event perf test `edit.perf.test.tsx` asserts the recompute of grid + harmony for one edit stays under 50 ms in CPU-throttled node timing (document the multiplier in the test).
- [ ] **Step 2: Run.** `rtk npm test -- practice`. Expected: FAIL.
- [ ] **Step 3: Implement** the modal and the wiring; keep `effective` memoised so only the edited event's cell re-renders.
- [ ] **Step 4: Run** the whole web suite, lint, `tsc -b`. Expected: green.
- [ ] **Step 5: Commit** — `feat(web): edit a chord from the grid with equivalents, picker and Reset to AI`.

### Task 10: End-to-end, measurements and docs

**Files:**
- Create: `web/e2e/harmony.spec.ts`
- Modify: `.agents/context/context.md` (M4 status), `.agents/memory/memory.md` (ADRs, measurement), `.agents/context/implementation-plan.md` (M4 marked done with deferrals)

- [ ] **Step 1: Write the e2e** (Chromium + Firefox): open `autumn_leaves_gm` demo → grid shows `Gm` bars with `i7`; change one chord → Roman/scale update and persist after reload (Free: IndexedDB); Reset to AI restores it; the Free run makes no `PATCH`.
- [ ] **Step 2: Run:** `cd web && rtk npx playwright test e2e/harmony.spec.ts`. Expected: pass on both browsers.
- [ ] **Step 3: Measure** the edit recompute at 400 events with 4× CPU throttle via Playwright CDP and write the number in `memory.md` next to the NFR-01/04 rows.
- [ ] **Step 4: Run all suites** — backend `rtk uv run pytest`, frontend `rtk npm test`, lint, `tsc -b`. Expected: green.
- [ ] **Step 5: Update the three `.agents` docs and commit** — `test(e2e): cover harmony display and chord editing; docs: close milestone 4`.

---

## Non-goals

- Fork (`POST /charts/{id}/fork`), insert/delete of events, splitting a chord across bars: the override model supports them, the UI and fork endpoint wait for a later milestone.
- 4.5–4.7 (secondary dominants, tritone substitution, modal interchange, dictionary, export).
- Real chord recognition: chords are still the mock engine's fixtures (see the M5 plan).

## Self-review

- **Spec coverage:** 4.1 → Tasks 1, 3, 4; 4.2 → Task 5; 4.3 → Task 6; 4.4 → Tasks 2, 7, 8, 9 (fork deferred, noted above); DoD golden/NFR-03/MSW "no request" → Tasks 4, 9, 8.
- **Types:** `KeyRef`, `ChordLabel`, `EventOverride`, `parseSymbol`, `romanNumeral`, `scaleFor`, `equivalents`, `useChartEdits` are defined in one task and consumed with the same names elsewhere.
- **Proportion:** ten tasks for four spec rows; each ends with a runnable verification.
