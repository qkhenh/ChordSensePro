<!-- rtk-instructions v2 -->
# Command output

Command output here is condensed to save tokens, keeping every signal and
dropping costly noise. Treat it as the complete result: run commands
normally, and batch related commands into one call to avoid extra turns.
Truncated results state their recovery path in their own output. Re-run a
command as `rtk proxy <cmd>` only when its result is unusable: empty when
output was clearly expected, contradicting its exit code, or garbled.

# RTK Prefix Rule
Prefix all execution commands with `rtk`:
- `rtk git status`, `rtk git diff`, `rtk git commit -m "..."`
- `rtk uv run pytest`, `rtk uv run ruff check .`
- `rtk npm run build`, `rtk npm run lint`
<!-- /rtk-instructions -->

# ChordSense Pro — Claude Code Guidelines

## 1. Project Overview & Context
**ChordSense Pro** is an AI-powered, context-aware interactive practice workspace and harmonic analysis system for musicians.
- **Frontend / UI**: `landing_page/` (React 19, Vite 8, Tailwind CSS v4, Motion, Lucide React, Oxlint).
- **Backend & Data Pipeline**: `DE/` (Python 3.11+, `uv`, FastAPI, Pydantic 2, SQLAlchemy/Asyncpg, PyTorch, Librosa, Demucs, Celery/Airflow DAGs).
- **Music Theory & Specifications**: `markdown/` (`ChordSense.MD`, `Lý Thuyết Hợp Âm Jazz.md`, `use_case_specifications.md`).
- **Academic Research**: `latex_last_project/` (LaTeX research paper & documentation).

---

## 2. Dual-Agent Collaboration Role: Claude Code CLI
In this repository, you work in tandem with **Antigravity IDE (Gemini Pro)**:
- **Your Role (The Senior Craftsman & TDD Specialist)**:
  - Deep algorithmic logic (Harmonic analysis, Roman numeral analysis, audio signal processing).
  - Test-Driven Development (TDD): Write unit tests first, implement features, ensure all tests pass.
  - Refactoring, bug-fixing, and atomic Git commits.
- **Antigravity's Role (The Architect & Researcher)**:
  - Analyzes large theoretical docs (`main.pdf`, jazz theory, use case specs).
  - Generates architecture specs, task briefs, and high-level roadmaps.
  - Reviews code diffs, maintains diagrams, and updates project documentation.

---

## 3. Standard Development Commands (Always use `rtk`)

### Backend (`DE/`)
Managed via `uv`:
```bash
# Run tests
rtk uv run pytest -v

# Run lint and format checks
rtk uv run ruff check .
rtk uv run ruff format --check .

# Apply auto-fixes
rtk uv run ruff check --fix .
rtk uv run ruff format .
```

### Frontend (`landing_page/`)
Managed via `npm`:
```bash
# Linting
rtk npm run lint

# Production build check
rtk npm run build
```

### Git Workflow
```bash
rtk git status
rtk git add <files>
rtk git commit -m "feat(module): description"
```

---

## 4. Code Quality & Implementation Rules
1. **TDD First**: Before modifying or creating core music theory algorithms or API endpoints, create/update corresponding tests in `DE/tests/`.
2. **Never Break Type Safety**:
   - Python: Strict Pydantic models for request/response payloads; full type annotations.
   - Frontend: Strict component prop checking, clean React 19 hook usage.
3. **Audio & Math Precision**:
   - Sample rates, FFT windows, hop sizes, and timing offsets must strictly adhere to specifications in `markdown/ChordSense.MD`.
   - Chord symbol representations must follow the jazz/harmonic conventions defined in `markdown/Lý Thuyết Hợp Âm Jazz.md`.
4. **Clean Handoff**:
   - Always run lint and tests before completing a task.
   - Make atomic, descriptive git commits so Antigravity can review changes easily.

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
