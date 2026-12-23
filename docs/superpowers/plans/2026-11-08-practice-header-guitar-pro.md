# Guitar Pro style practice header + Ableton style A–B loop — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the two-row text control bar with a one-row Guitar Pro style header (Lucide icons, brand colours, a central display, settings in popovers) and add an Ableton style A–B loop on a whole-song overview bar.

**Architecture:** The loop becomes page state (`useLoopRegion`: a bar range + an on/off switch) that drives the existing `controller.loop`; both the new `LoopOverview` bar and the grid's drag shortcut write the same state. `ControlBar` is rebuilt from small parts (`TransportDisplay`, `HeaderPopover`, icon buttons); everything that changes per frame or per beat is still written to the DOM, never through React state.

**Tech Stack:** React 19, TypeScript, Tailwind v4 tokens in `web/src/index.css`, `lucide-react` (new), Vitest + Testing Library, Playwright.

**Spec:** `docs/superpowers/specs/2026-11-08-practice-header-guitar-pro-design.md` (owner-approved 2026-11-08). Mockups: `.superpowers/brainstorm/1724-1794153924/content/header-gp-v2.html`, `loop-placement.html` (option A).

## Global Constraints

- Every command prefixed with `rtk`; frontend in `web/`. TDD: the failing test is seen failing first.
- Colours only from the system tokens: `brand-purple #7c3aed`, `brand-purple-light #a78bfa`, `brand-cyan #06b6d4`, `brand-cyan-light #67e8f9`, `surface #04040f`; glass panels `bg-white/5 border-white/10`; secondary text `slate-400`. "On / selected" = purple (`bg-brand-purple/25 border-brand-purple-light`); "now playing" (playhead, current beat light, current bar) = `brand-cyan-light`; accented beat = `brand-purple-light`. No `teal-*` classes left in `web/src/practice/`.
- Icons only from `lucide-react` (same major as `landing_page/`: `^1.39.0`), 18 px, stroke 2. Where no icon says it plainly, use short text: "Tap", "Count-in", "IV", "BPM".
- NFR-01: no React render per frame or per beat (display time/bar/meter, beat lights, overview playhead are DOM writes). NFR-04: loop wrap ≤ 100 ms. NFR-03 chord edit not slower than today (32–60 ms, 400 bars, production, 4× throttle).
- Every new string in both `vi` and `en` of `web/src/i18n/messages.ts`; every icon button has an `aria-label` and a tooltip.
- Free/Pro gates unchanged: speed 0.5×/0.75×, "Theo bài", Count-in are Pro (`onLocked`).
- Usable at 360 px wide: the right-hand icon group wraps to a second row; no horizontal scroll.
- Existing behaviours keep a test when their control moves (into a popover or the display); none is dropped.
- Do not push or open a PR.

## Review Focus

- A loop whose bars no longer exist after a rhythm edit (e.g. ô 380–390, then the meter changes and the song has fewer bars): the range is clamped to the last bar, never an exception or a loop past the end. Pinned in Task 1.
- Loop on with no range: Loop loops the bar being played; at the pre-roll (before bar 1) it loops bar 1. Pinned in Task 1.
- A very short song (1–3 bars) or a 900-bar song on the overview: labels never overlap and the brace stays grabbable (min 8 px wide). Pinned in Task 2.
- Unknown rhythm (free cells, no bars): the display shows "?" for meter and bar count "–", the overview shows chord cells instead of numbered bars and still loops by cell. Pinned in Tasks 2 and 3.
- Keyboard only: every popover opens with Enter/Space, closes with Esc returning focus to its icon; brace ends move with ←/→. Pinned in Tasks 2 and 4.

---

### Task 1: Loop region state (`useLoopRegion`) and the grid shortcut

**Files:**
- Create: `web/src/practice/useLoopRegion.ts`, `web/src/practice/useLoopRegion.test.tsx`
- Modify: `web/src/practice/PracticePage.tsx` (replace `loopBars`, `selectLoop`, `clearLoop`), `web/src/practice/PracticePage.test.tsx`

**Interfaces:**
- Produces:
```ts
export interface LoopRegion {
  /** 0-based bars, both ends included; kept while the loop is off. */
  range: { from: number; to: number } | null
  enabled: boolean
  /** Set A–B (any order); turns the loop on. */
  setRange(a: number, b: number): void
  /** On/off. On with no range: loop the bar at `positionMs` (bar 0 in the pre-roll). */
  toggle(positionMs: number): void
  clear(): void
}
export function useLoopRegion(grid: Grid, controller: PracticeController | null): LoopRegion
```
- Behaviour: whenever `enabled && range` (or `grid` changes), call `controller.loop.setFromBars(grid, from, to)` with the range clamped to `[0, grid.bars.length - 1]`; when off, `controller.loop.clear()` but keep `range`.

- [ ] **Step 1: Failing tests** in `useLoopRegion.test.tsx` (renderHook with a 10-bar `gridFor` grid and a fake controller recording `setFromBars`/`clear`): `setRange orders the ends and turns the loop on` (setRange(5,2) → range {from:2,to:5}, enabled, setFromBars(grid,2,5)); `toggle off keeps the range and clears the controller loop`; `toggle on again loops the same range`; `toggle with no range loops the bar being played` (positionMs inside bar 3 → {3,3}); `toggle in the pre-roll loops bar 1` (positionMs before firstBarMs → {0,0}); `a range past the end is clamped after the grid shrinks` (range {8,9}, rerender with a 6-bar grid → setFromBars(grid, 5, 5)); `clear forgets the range`.
- [ ] **Step 2: Run** `cd web && rtk npm test -- useLoopRegion` → FAIL (module missing).
- [ ] **Step 3: Implement** `useLoopRegion` in `useLoopRegion.ts`.
- [ ] **Step 4: Wire the page**: `const loop = useLoopRegion(grid, controller)`; `SmartGrid` `loop={loop.enabled ? loop.range : null}` and `onSelect={loop.setRange}`; `ControlBar` gets `loop` (Task 4 consumes it). Update `PracticePage.test.tsx` loop tests to the new names; add `drag on the grid turns the loop on and the loop button turns it off` (the button is the existing loop control until Task 4 replaces it: assert through `controller` wrap behaviour as the current tests do).
- [ ] **Step 5: Run** `rtk npm test` → PASS; `rtk npm run lint` clean.
- [ ] **Step 6: Commit** `feat(web): loop region with an on/off switch, kept while off`.

### Task 2: Whole-song overview bar with the loop brace (`LoopOverview`)

**Files:**
- Create: `web/src/practice/LoopOverview.tsx`, `web/src/practice/LoopOverview.test.tsx`, `web/src/practice/useBraceDrag.ts`
- Modify: `web/src/i18n/messages.ts`

**Interfaces:**
- Consumes: `LoopRegion` (Task 1), `Grid`, `Transport`.
- Produces: `<LoopOverview grid transport loop={LoopRegion} onSeek(ms) raf? cancel? />`; root `role="group"` named `t.practice.overview.label` ("Toàn bài và vòng lặp"); brace handles `role="slider"` named "Điểm bắt đầu vòng lặp" / "Điểm kết thúc vòng lặp" (`aria-valuenow` = bar number, 1-based).

Behaviour (spec §6): full width = whole song (`0 … grid.durationMs`); bar numbers at a step from `labelStep(barCount, widthPx)` = smallest of 1, 2, 4, 8, 16, 32, 64 with ≥ 28 px between labels; cyan playhead moved in rAF by `style.left` (no React state); pointer down + drag ≥ 4 px creates a brace snapped to whole bars (`grid.barAtMs`) and calls `loop.setRange` on release; drag on a handle moves that end; drag on the brace body moves both ends keeping its length; a click (< 4 px) calls `onSeek(ms)`; handle focused + ←/→ moves that end one bar. Brace purple (`bg-brand-purple/35 border-brand-purple-light`), dimmed (`opacity-40`) when `loop.enabled` is false; minimum drawn width 8 px. Unknown rhythm: cells come from `grid.bars` (free cells) and no numbers are drawn.

- [ ] **Step 1: Failing tests** (fixed width via `getBoundingClientRect` mock = 800 px; 20-bar grid of 2 s bars → 40 px a bar): `dragging across the bar creates a brace snapped to bars` (down at x=90, up at x=330 → setRange(2, 8)); `a click seeks instead` (down/up at x=410 → onSeek(≈ 20500 ms), setRange not called); `dragging a handle moves that end` (range {2,8}; drag end handle to x=500 → setRange(2,12)); `dragging the brace moves both ends` (drag body +80 px → setRange(4,10)); `arrow keys move a focused end by one bar`; `the brace is dimmed while the loop is off`; `labels thin out on a long song` (900 bars → no two label `left`s closer than 28 px); `a one-bar loop stays at least 8 px wide`; `the playhead moves without re-rendering` (Profiler commit count unchanged over 30 frames, `style.left` changes); `unknown rhythm shows cells without numbers`.
- [ ] **Step 2: Run** `rtk npm test -- LoopOverview` → FAIL.
- [ ] **Step 3: Implement** `useBraceDrag` (pointer logic → `{mode: 'create'|'start'|'end'|'move', fromBar, toBar}`) and `LoopOverview`.
- [ ] **Step 4: Run** → PASS; lint clean.
- [ ] **Step 5: Commit** `feat(web): whole-song overview with an Ableton style loop brace`.

### Task 3: The central display (`TransportDisplay`), replacing the meter chip

**Files:**
- Create: `web/src/practice/TransportDisplay.tsx`, `web/src/practice/TransportDisplay.test.tsx`
- Delete: `web/src/practice/MeterChip.tsx` (its tests move into `TransportDisplay.test.tsx`; `RhythmNotice` tests stay in `RhythmNotice.test.tsx`)
- Modify: `web/src/i18n/messages.ts`

**Interfaces:**
- Consumes: `Chart`, `RhythmEdits | null`, `Grid`, `Transport`, `rhythm: { update; reset }` (as `MeterChip` today), `BeatLightsHandle` from `useMetronome`.
- Produces: `<TransportDisplay chart edits grid transport durationMs rhythm lights={metronome.lightsRef} pulses accents />`. Testids: `display-bar` ("9/87"), `display-meter` (button text "4/4"), `clock` (moved here, same "m:ss / m:ss" text), `beat-lights` (the `BeatLights` component moves inside).

Behaviour (spec §5): two rows in a dark panel (`bg-[#0b0b1a] border-brand-purple-light/35`): title · key; bar `n/total` · meter button · time · beat lights. Bar, meter and time written to the DOM every 250 ms (reuse the clock pattern). Meter button opens the menu `MeterChip` has today (METERS, ×2/÷2, "Về bản của AI (nhịp)"); "hoặc 12/8?" shown beside it when detected + alternative + no `edits.meter`. Unknown rhythm: meter "?", bar "–/–", no menu.

- [ ] **Step 1: Failing tests**: the five `MeterChip` tests moved (`alternative is offered and one click saves it`, `no alternative after the person chose`, `its menu offers every meter, ×2 / ÷2 and the AI rhythm`, `shows nothing to correct while the rhythm is unknown`, `shows the meter of the song`) plus `shows the title, the key and the bar being played out of the total` (pos inside bar 9 of a 87-bar grid → "9/87"), `time, bar and meter refresh four times a second without re-rendering` (fake timers + Profiler), the three `clock` tests moved from `ControlBar.test.tsx` (`shows position and length…`, `writes to the page at most four times a second`, `stops when the bar goes away`).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(web): Guitar Pro style display with bar, meter, time and beat lights`.

### Task 4: One-row header with Lucide icons and settings popovers

**Files:**
- Modify: `web/package.json` (+ `"lucide-react": "^1.39.0"`), `web/src/practice/ControlBar.tsx`, `web/src/practice/ControlBar.test.tsx`, `web/src/practice/BpmField.tsx`, `web/src/i18n/messages.ts`
- Create: `web/src/practice/HeaderPopover.tsx`, `web/src/practice/HeaderPopover.test.tsx`

**Interfaces:**
- Consumes: Task 1 `LoopRegion`, Task 3 `TransportDisplay`.
- Produces: `ControlBar` props = today's minus `loop/onClearLoop/meterChip`, plus `loop: LoopRegion`, `display: ReactNode`, `onStep(delta: 1 | -1)`, `pianoOpen: boolean`, `onPiano(): void`. `HeaderPopover({ icon, label, children, open, onOpenChange })`: button `aria-haspopup="dialog"` `aria-expanded`, panel `role="dialog"` named `label`; Esc / outside click close and return focus; only one open at a time (`ControlBar` holds `openPopover: 'metronome' | 'chords' | 'speed' | null`).

Layout (spec §4, mockup `header-gp-v2.html`): `SkipBack` · `StepBack` · Play/Pause (round, `bg-brand-purple`) · `StepForward` | display | `Metronome` switch · BPM field (label "BPM", no −/+; ↑/↓ ±1, Shift ±0.1; wheel; drag; typing) · "Tap" | `Repeat` loop toggle (+ "ô 9–17" when a range exists) · `Gauge` "1×" popover (0.5× / 0.75× / 1×, Pro badges) · "Count-in" toggle | `Volume2` + slider | right group: `SlidersHorizontal` popover "Cài đặt metronome" (Theo bài/Tự đặt radios, meter select for Tự đặt, Gỗ/Beep/Hi-hat, click volume, offset −/+/↺), `CaseSensitive` popover "Hiển thị hợp âm" (Cơ bản/Chi tiết, Pop/Jazz), "IV" toggle (harmony), `Piano` toggle. The ▾ second row and `localStorage` key `chordsense.controlBarOpen` are removed.

- [ ] **Step 1: Failing tests**: move every `ControlBar.test.tsx` test to the new places (the metronome-mode, timbre, volume and alignment tests open the "Cài đặt metronome" popover first; chord mode / harmony style tests open "Hiển thị hợp âm"; speed tests open the speed popover), delete the `expanded row…` tests, and add: `one row of icon buttons, each with a label` (every button in `control-row-1` has an accessible name; no `teal-` class in the bar's HTML); `step buttons move one bar` (onStep(-1)/(1)); `loop button toggles the region and shows its bars` (`loop.toggle` called with the transport position; "ô 9–17" visible when range {8,16}); `piano button reports open/closed` (`aria-pressed`); `bpm arrow keys` (↑ → 121, Shift+↓ → 120.9); `popovers: one at a time, Esc closes and refocuses the icon` (in `HeaderPopover.test.tsx`).
- [ ] **Step 2: Run** `rtk npm test -- ControlBar HeaderPopover` → FAIL. **Step 3:** `cd web && rtk npm install lucide-react@^1.39.0`; implement `HeaderPopover`, the new `ControlBar`, `BpmField` without −/+ (keep the drag handle and Tap). **Step 4: Run** → PASS; lint and `rtk npm run build` clean.
- [ ] **Step 5: Commit** `feat(web): one-row Guitar Pro style header with Lucide icons and settings popovers`.

### Task 5: Brand colours across the page, assembly, e2e and docs

**Files:**
- Modify: `web/src/practice/PracticePage.tsx`, `SmartGrid.tsx`, `WaveStrip.tsx` (colour constants), `BeatLights.tsx`, `BarMenu.tsx`, `SectionEditor.tsx`, `MeterSelect.tsx`, `RhythmNotice.tsx`, `web/e2e/practice.spec.ts`, `web/e2e/harmony.spec.ts`, `web/e2e/rhythm.spec.ts`, `.agents/context/context.md`, `.agents/memory/memory.md`

Page order: header (with the embedded player at its right on `lg`) → `LoopOverview` → `RhythmNotice` / notices → `WaveStrip` → lead-sheet grid → piano dock (open state now owned by the page and toggled from the header's `Piano` button). Colour sweep per Global Constraints: current bar `data-[current=true]:border-brand-cyan-light/70 bg-brand-cyan/10`; playhead lines and the strip's playhead `#67e8f9`; strip chord labels `#ede9fe` on `#7c3aed33`; beat lights per Global Constraints; menus/popovers `bg-[#11112a] border-brand-purple-light/35`, selected items purple.

- [ ] **Step 1: e2e first** (`E2E_BACKEND=1`): in `rhythm.spec.ts` add `drag on the overview makes a loop of bars 3–6 that wraps` (drag the overview, play from bar 6, playhead returns to bar 3 within 100 ms — reuse the wrap measurement of `practice.spec.ts`), `the loop button turns it off and on again keeping the range`, `settings live in popovers` (open "Hiển thị hợp âm", choose Cơ bản, chord names change); update existing selectors that moved (speed, Cơ bản/Chi tiết, Hòa âm → "IV", meter chip → `display-meter`, beat lights inside the display). Run → new tests FAIL until wired.
- [ ] **Step 2: Wire the page** and the colour sweep; add a vitest guard `no teal classes in practice components` (reads the `practice/*.tsx` sources with `import.meta.glob('./*.tsx', { query: '?raw', eager: true })` and asserts none contains `teal-`).
- [ ] **Step 3: Run** `rtk npm test`, `rtk npm run lint`, `rtk npm run build`, `E2E_BACKEND=1 npx playwright test` → all PASS. Screenshot 1440 px and 390 px (scratchpad) and look at them: one header row at 1440, no horizontal scroll at 390.
- [ ] **Step 4: Measure** chord edit on 400 bars (production preview, 4× throttle, `--workers=1`): not slower than 32–60 ms; record in `memory.md`.
- [ ] **Step 5: Docs** — `context.md` (header redesign done, loop A–B), `memory.md` (DECISION: Lucide in web, GP header, loop brace).
- [ ] **Step 6: Commit** `feat(web): brand colours on the practice page; overview loop and header wired; e2e; docs`.
