# AGENTS.md — Dual-Agent Operating Protocol (ChordSense Pro)

This document establishes the collaboration protocol between **Antigravity IDE (Google AI Pro)** and **Claude Code CLI (Anthropic Pro)** within the `ChordSensePro` workspace.

---

## 1. Project Context: ChordSense Pro

**ChordSense Pro** is an AI-powered, context-aware interactive practice workspace and harmonic analysis system for musicians.
- **Core Value Proposition**: Bridges the gap between raw AI chord recognition (ACR) and musician-grade harmonic comprehension (Roman Numeral Analysis, Modal/Scale mapping, interactive practice sync player).
- **Subsystems**:
  - `landing_page/`: React 19 + Vite 8 + Tailwind CSS v4 web application.
  - `DE/`: Data engineering and backend pipeline (FastAPI, PyTorch, Librosa, Demucs, Celery/Airflow DAGs, PostgreSQL/Asyncpg, uv).
  - `markdown/`: Music theory notes, architectural specifications, use case docs (`ChordSense.MD`, `Lý Thuyết Hợp Âm Jazz.md`).
  - `latex_last_project/`: Academic research papers, thesis documentation (`main.pdf`, `main.tex`).
  - `diagrams/` & `build_diagram/`: System architecture and data flow diagrams.

---

## 2. Division of Responsibilities (Phân Vai Hiệp Đồng)

| Agent | Core Persona | Primary Domain & Tasks | Key Tools & Interface |
| :--- | :--- | :--- | :--- |
| **Antigravity** *(Google AI Pro)* | **The Architect & Researcher** | • Comprehensive context ingestion (PDFs, multi-chapter research, large markdown specs).<br>• System architecture design & CodeGraph exploration (`codegraph`, `openflowkit`).<br>• Drafting detailed Task Specs & Implementation Plans for Claude Code.<br>• Global code review, UI testing via browser subagent, updating documentation. | IDE Chat Panel, Artifacts (`.md`), CodeGraph, OpenFlow, Browser Subagent. |
| **Claude Code** *(Anthropic Pro)* | **The Senior Craftsman & TDD Engineer** | • Deep algorithmic reasoning (Harmonic engine math, audio DSP, jazz chord voice-leading).<br>• Test-Driven Development (TDD): Write unit tests, implement logic, iterate until 100% pass.<br>• Refactoring complex modules, fixing subtle edge cases & tracebacks.<br>• Atomic Git commits and branch hygiene. | Terminal CLI (`claude`), Shell execution via RTK. |

---

## 3. RTK (Rust Token Killer) Mandatory Rule

Both agents **must** use RTK to preserve context window and prevent subscription rate-limit exhaustion:
1. **Command Prefix**: Every shell command must be prefixed with `rtk`:
   - `rtk git status`, `rtk git diff`, `rtk git commit -m "..."`
   - `rtk uv run pytest`, `rtk uv run ruff check .`
   - `rtk npm run build`, `rtk npm run lint`
2. **Command Output Treatment**: Output is condensed by design. Do not re-run commands unless the result is corrupted. Use `rtk proxy <cmd>` only if raw unfiltered output is strictly necessary.
3. **Telemetry & Economics**: Check token savings with `rtk gain` and Claude Code spending vs savings with `rtk cc-economics`.

---

## 4. The 4-Step Collaborative Workflow (Quy Trình Phối Hợp)

```
[ Step 1: Design (Antigravity) ]
  • Analyzes theory docs & codebase via CodeGraph.
  • Formulates Task Specification in a dedicated brief or chat prompt.
              │
              ▼
[ Step 2: Implementation (Claude Code) ]
  • Receives the Task Specification in the integrated terminal.
  • Writes tests first in `DE/tests/` or frontend tests.
  • Implements code and runs self-healing test loops (`rtk uv run pytest`).
  • Commits changes cleanly (`rtk git commit`).
              │
              ▼
[ Step 3: Review & Verification (Antigravity) ]
  • Reviews `rtk git diff`.
  • Validates cross-module integration and potential side-effects.
  • Tests visual/web components if applicable.
              │
              ▼
[ Step 4: Sync & Documentation (Both) ]
  • Antigravity updates Markdown / LaTeX documentation to reflect code changes.
  • Git branch is ready for deployment / merge.
```

---

## 5. Development & Verification Commands

### Backend (`DE/`)
```bash
# Navigate & run tests
rtk uv run pytest -v

# Code quality
rtk uv run ruff check .
rtk uv run ruff format --check .

# Auto-fix linting
rtk uv run ruff check --fix .
rtk uv run ruff format .
```

### Frontend (`landing_page/`)
```bash
# Code checking
rtk npm run lint

# Production build
rtk npm run build
```

---

## 6. Coding & Handoff Standards

1. **No Silent Breakages**: If modifying existing functions or data models (Pydantic models, API schemas, Harmonic notation), existing tests must pass or be explicitly migrated.
2. **Music Theory Accuracy**: Harmonic notation, Roman numerals, chord intervals, and jazz scales must strictly conform to `markdown/Lý Thuyết Hợp Âm Jazz.md`.
3. **Git Hygiene**:
   - Format: `<type>(<scope>): <short description>`
   - Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`.
   - Never commit sensitive keys, `.env`, or large raw media artifacts (`.wav`, `.mp3` dumps).

<!-- ceo-plugin:start -->
## Command Selection Guide
Use automatically when the user requests orchestration via the CEO workflow or when coordination is required.

### How to use ceo-plugin:
In Windows:

| Environment | Exact Execution Syntax |
| :--- | :--- |
| PowerShell | & "$HOME\.ceo-plugin\bin\ceo-plugin.exe" |
| CMD | "%USERPROFILE%\.ceo-plugin\bin\ceo-plugin.exe" |
| Git Bash | "$HOME/.ceo-plugin/bin/ceo-plugin.exe" |

Lane and reference commands return documentation; they do not create agents or execute the described workflow.

### Command Help & Discovery
Use these commands to inspect available capabilities, lane references, and usage rules directly from your terminal:

| When you need to... | Use command |
| :--- | :--- |
| View global help and full command catalog | `ceo-plugin help` (or `--help`, `-h`) |
| View subcommands and rules for a specific lane | `ceo-plugin help <lane>` (e.g. `ceo-plugin help ceo`, `ceo-plugin help qa`) |
| View lane help via flag | `ceo-plugin <lane> --help` |
| View workspace initialization guide | `ceo-plugin init --help` (or `ceo-plugin help init`) |

### Workspace Initialization — `ceo-plugin init`
Run explicitly from the project directory when you need to create or update content for `AGENTS.md` and `CLAUDE.md`. Git must be available in PATH; `init` accepts no extra arguments.

| Environment | Exact Execution Syntax |
| :--- | :--- |
| PowerShell | & "$HOME\.ceo-plugin\bin\ceo-plugin.exe" init |
| CMD | "%USERPROFILE%\.ceo-plugin\bin\ceo-plugin.exe" init |
| Git Bash | "$HOME/.ceo-plugin/bin/ceo-plugin.exe" init |

Uses the nearest valid Git workspace root, including worktrees and submodules; if no repository exists, runs `git init` in the current directory. Unsafe roots are rejected.
Ensures root `.gitignore` rules cover `/AGENTS.md` and `/CLAUDE.md`, then creates or updates the managed guide in both files while preserving user content outside the managed block. Repeated runs with unchanged content do not rewrite the files.
Already tracked context files remain tracked and produce a warning; `.gitignore` changes may appear in `git status`. The command does not stage or commit. Failures return a nonzero exit code and report completed changes if initialization was partial.

### 1. Primary Lane Commands (Loads Core SKILL.md Only)
| When you need to... | Use command |
| :--- | :--- |
| Load the ceo SKILL instructions | `ceo-plugin ceo` |
| Load the system-architect SKILL instructions | `ceo-plugin system-architect` |
| Load the architect SKILL instructions | `ceo-plugin architect` |
| Load the coder SKILL instructions | `ceo-plugin coder` |
| Load the qa SKILL instructions | `ceo-plugin qa` |
| Load the supervisor SKILL instructions | `ceo-plugin supervisor` |
| Load the mechanical-planner SKILL instructions | `ceo-plugin mechanical-planner` |
| Load the strategic-planner SKILL instructions | `ceo-plugin strategic-planner` |

### 2. CEO — Orchestration & Coordination Subcommands
| When you need to... | Use command |
| :--- | :--- |
| Read the session opening prompt template | `ceo-plugin ceo Template-Prompt-for-Opening-a-Session` |
| Read authority and command rules | `ceo-plugin ceo authority-and-command` |
| Read fast-block and fast-reject handling rules | `ceo-plugin ceo how-to-handle-fast-block-fast-reject` |
| Read lane spawning instructions for Antigravity | `ceo-plugin ceo how-to-spawn-lane-in-antigravity` |
| Read lane spawning instructions for Codex | `ceo-plugin ceo how-to-spawn-lane-in-codex` |
| Read lane and skill coordination rules | `ceo-plugin ceo lane-and-skill-coordination` |
| Read recovery and documentation rules | `ceo-plugin ceo recovery-and-documentation` |
| Read standby rules | `ceo-plugin ceo standby-rules` |
| Read subagent reporting and handoff rules | `ceo-plugin ceo subagent-reporting-and-handoff` |
| Read timer rules | `ceo-plugin ceo timer-rules` |
| Read user intervention rules | `ceo-plugin ceo user-intervention` |

### 3. System Architect — Architecture & SPEC Subcommands
| When you need to... | Use command |
| :--- | :--- |
| Read architect review coordination rules | `ceo-plugin system-architect architect-review-coordination` |
| Read interactive architecture discussion and alignment rules | `ceo-plugin system-architect mode-0-interactive-architecture-discussion` |
| Read specification authoring and architecture rules | `ceo-plugin system-architect mode-1-spec-authoring-and-architecture` |
| Read execution planning and job rules | `ceo-plugin system-architect mode-2-execution-planning-and-jobs` |
| Read architecture reporting and artifact lifecycle rules | `ceo-plugin system-architect reporting-and-artifact-lifecycle` |

### 4. QA — Verification Protocols & Quality Rules
| When you need to... | Use command |
| :--- | :--- |
| Read the backend QA protocol | `ceo-plugin qa backend-qa-protocol` |
| Read end-to-end data flow verification rules | `ceo-plugin qa e2e-data-flow` |
| Read QA evidence and blocker rules | `ceo-plugin qa evidence-and-blockers` |
| Read frontend automation and control sweep rules | `ceo-plugin qa frontend-automation-and-control-sweep` |
| Read the frontend coverage model | `ceo-plugin qa frontend-coverage-model` |
| Read frontend locale and internationalization rules | `ceo-plugin qa frontend-i18n-and-locale` |
| Read frontend runtime and build rules | `ceo-plugin qa frontend-runtime-and-build-rules` |
| Read QA reporting rules | `ceo-plugin qa reporting` |
| Read QA source of truth rules | `ceo-plugin qa source-of-truth-rules` |

### 5. Supervisor — Zero-Trust & Audit Rules
| When you need to... | Use command |
| :--- | :--- |
| Read claim and authority review rules | `ceo-plugin supervisor claim-and-authority` |
| Read evidence and source inspection rules | `ceo-plugin supervisor evidence-and-source-inspection` |
| Read invariant and resubmission rules | `ceo-plugin supervisor invariant-and-resubmission` |
| Read supervisor reporting rules | `ceo-plugin supervisor reporting` |

### 6. Strategic Planner — Plan & Ledger Templates
| When you need to... | Use command |
| :--- | :--- |
| Read the actual status ledger template | `ceo-plugin strategic-planner actual-status-template` |
| Read the benchmark ledger template | `ceo-plugin strategic-planner benchmark-template` |
| Read the evidence ledger template | `ceo-plugin strategic-planner evidence-template` |
| Read the strategic plan template | `ceo-plugin strategic-planner plan-template` |

`architect` shares references with `system-architect`; `mechanical-planner` shares templates with `strategic-planner`.
MCP roots initialization, explicit `ceo-plugin init`, and valid lane commands/tools/prompts each create missing AGENTS.md and CLAUDE.md files or update this guide in a resolved workspace, preserving user content outside the managed block. Deleted context files are recreated on the next valid sync. Help commands are read-only. This is not a file watcher and does not force an existing AI session to reload instructions.
<!-- ceo-plugin:end -->
