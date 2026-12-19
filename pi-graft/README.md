# pi-graft

**Agent Grafts** as a first-class [Pi coding agent](https://github.com/earendil-works/pi) extension (Option B runtime) and standalone TypeScript library.

`pi-graft` brings Graft's git-like branched timelines (`main`, `current`, and parallel `detached` branches), hierarchical state machine coordination (`@stateforward/hsm.ts`), deterministic pointer-based merges, and SQLite FTS5 committed-history recall directly into Pi — using Pi's active model, auth, thinking level, built-in tools, and TUI.

---

## Quick Start

Install directly from GitHub as a Pi package:

```bash
pi install git:github.com/gabewillen/graft
# or pin to the pi-graft branch:
pi install git:github.com/gabewillen/graft@pi-graft
```

Or try it ephemerally without installing:

```bash
pi -e git:github.com/gabewillen/graft
```

From a local clone:

```bash
pi install ./pi-graft
# or load directly:
pi -e ./pi-graft
```

---

## Architecture (Pi Co-Existence)

1. **Pi Prompt & Active Tools Preserved Untouched:**
   - Uses Pi's exact live system prompt (`ctx.getSystemPrompt()`, including `AGENTS.md`/`CLAUDE.md`, custom `SYSTEM.md`, tool guidelines, and `<available_skills>`) verbatim as the base prompt, appending only Graft's minimal coordination instructions (`fork`/`stop`/`search` on `main`; `merge`/`detached` + linked skill instructions on branches).
   - Wraps only Pi's active built-in tools (`pi.getActiveTools()`, honoring `--tools`, `--no-tools`, and settings) with `AbortSignal` cancellation propagation, keeping them directly available on **both** `main` and every forked branch.
2. **Input Interception & Real Pi Skills:**
   - `pi.on("input")` intercepts prompts (returning `{ action: "handled" }`) and routes them through `GraftAgent`, while letting slash commands and `/graft off` pass through normally to Pi.
   - Discovers Pi's real `SKILL.md` skills (via Pi's `loadSkills` and `pi.getCommands()`), syncing them directly into Graft's catalog. Fork with `skills: ["<pi-skill>"]` to load a Pi skill's full instructions into a clean branch, or omit `skills` / pass `skills: []` for plain isolated or parallel `detached` branches.
   - Routes `/skill:<name> [args]` (including `disable-model-invocation` manual-only skills) through Graft.
3. **Pi Provider Bridge (`PiModelProvider`):** Routes every Graft timeline call through `ctx.modelRegistry.streamSimple(...)`. Live `/model` and thinking-level changes apply immediately, and per-call-site overrides (`GRAFT_MODEL_ORIGINAL`, `GRAFT_MODEL_BRANCH`, `GRAFT_EFFORT_BRANCH`, etc.) resolve through Pi's registry.
4. **Live TUI Widgets & Background Detached Branches:**
   - Status bar (`graft: idle` / `graft: running` / `graft: N detached`)
   - Live streaming widget (`graft-live`) and active branch/tool widget (`graft-branches`)
   - Escape (`\x1b`) cancels the active Graft task and aborts in-flight streams and tools
   - Detached branches finish asynchronously in the background via `agent.subscribe(...)` and post `main`'s wake reply to the chat transcript when they merge
5. **Shared SQLite Store:** Persists sessions, append-only turns, context pointers, audit transactions, A2A event logs, and FTS5 search index in `<cwd>/.graft/sessions.db` (100% schema-compatible with Python `graft`).

---

## CLI Flags

| Flag | Type | Default | Description |
|---|---|---|---|
| `--no-graft` | boolean | `false` | Start Pi with Graft takeover disabled (enable later with `/graft on`) |
| `--graft-db <path>` | string | `<cwd>/.graft/sessions.db` | Override the SQLite database path |
| `--graft-skills-dir <dir>` | string | *(none)* | Load additional `SKILL.md` skills into Graft |
| `--graft-min-branch-skills <n\|none>` | string | `2` | Minimum child skills required for a branch to gain `fork` (`none` auto-links all) |

---

## Slash Commands

| Command | Description |
|---|---|
| `/graft [on \| off \| status \| skills]` | Toggle Graft mode, inspect session/model/tools/skills/branches, or list loaded Pi skills |
| `/branches` | Show `main` and all forked branches in the current session |
| `/search <query>` | Search committed FTS5 history across sessions in this project store |
| `/usage` | Show token counts, prompt cache hit rate, peak input, and per-role breakdown |
| `/sessions` | List all Graft sessions stored in the project SQLite DB |
| `/dump` | Dump raw SQLite timelines and turns for the current session |
| `/stop [branch-id...]` | Cancel the active Graft task (no args) or stop named running detached branches |

---

## Environment Variables

- `GRAFT_MODEL_<SITE>` / `GRAFT_EFFORT_<SITE>` where `<SITE>` is `ORIGINAL`, `BRANCH_CALL`, `BRANCH`, or `COMPACTION` (overrides model or reasoning effort per call site)
- `GRAFT_REASONING_EFFORT` (global effort override)
- `GRAFT_WINDOW_TOKENS` (override join-size context window; `0` disables size checks)

---

## Development & Verification

```bash
cd pi-graft
npm run typecheck
npm test
```

See [TELEMETRY.md](TELEMETRY.md) for OpenTelemetry spans, metrics, and cardinality bounds.
