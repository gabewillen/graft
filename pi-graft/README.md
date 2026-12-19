# pi-graft

**Agent Grafts** as a first-class [Pi coding agent](https://github.com/earendil-works/pi) extension (native `AgentSession` lifecycle integration) and standalone TypeScript library.

`pi-graft` brings Graft's git-like branched timelines (`main`, `current`, and parallel `detached` branches), hierarchical state machine coordination (`@stateforward/hsm.ts`), deterministic pointer-based merges, and SQLite FTS5 committed-history recall directly into Pi — using Pi's active model, auth, thinking level, built-in/extension/MCP tools, and TUI.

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

## Architecture (Native Pi Lifecycle & Composability)

1. **Native Pi Lifecycle & Extension Composability:**
   - Registers `graft_fork`, `graft_stop`, and `graft_search` as real Pi tools (`pi.registerTool`), intercepting `pi.on("input")` **only** for steering (`Enter` while busy) when a `current` branch is actively running — so idle prompts, `followUp`, slash commands, prompt templates, `/skill:...`, native Escape cancellation, `main`-level steering, and other extensions (`@kky42/pi-goal`, `pi-web-access`, MCP servers) compose cleanly (with zero collision against third-party tools named `search`, `fork`, `stop`, or `merge`).
   - Injects Graft's minimal `main` coordination instructions + progressive skill catalog into `before_agent_start`'s `systemPromptOptions.sections.graft` without modifying Pi's base system prompt (`AGENTS.md`/`CLAUDE.md`, custom `SYSTEM.md`, tool guidelines, `<available_skills>`, or other extensions' sections).
   - Keeps `main`'s append-only SQLite + FTS5 timeline in sync via `before_agent_start` and `message_end`, and projects Graft's deterministic pointer-joined working view via `pi.on("context")` (while preserving trailing custom messages injected by other extensions such as `pi-goal` reminders).
2. **Live Workspace Tools, Third-Party/MCP Tools & Real Pi Skills:**
   - Syncs Pi's live `ExtensionToolContext.tools` (built-ins honoring `--tools`/`--no-tools`, third-party extension tools like `web_search` or `search`, and MCP tools) into Graft's `Host` with `AbortSignal` cancellation propagation, keeping them available on **both** `main` and every `current` and `detached` branch (with `graft_search` and `graft_merge` always granted to branches).
   - Discovers Pi's real `SKILL.md` skills (via Pi's `loadSkills` and `pi.getCommands()`), syncing them directly into Graft's catalog. Call `graft_fork` with `skills: ["<pi-skill>"]` to load a Pi skill's full instructions into a clean branch, or omit `skills` / pass `skills: []` for plain isolated or parallel `detached` branches.
3. **Pi Provider Bridge (`PiModelProvider`):** Routes every forked branch call through `ctx.modelRegistry.streamSimple(...)`. Live `/model` and thinking-level changes apply immediately, and per-call-site overrides (`GRAFT_MODEL_ORIGINAL`, `GRAFT_MODEL_BRANCH`, `GRAFT_EFFORT_BRANCH`, etc.) resolve through Pi's registry.
4. **Native `graft_fork` Tool Card & Background Detached Branches:**
   - Live `current`-branch progress (step count, streamed thinking excerpt, active/recent tools, and streamed reply) streams directly into Pi's native `graft_fork` tool card via `onUpdate` — no duplicate live widget below it.
   - Status bar (`graft: idle` / `graft: branch:<id>` / `graft: N detached`) shows active work, and the `graft-branches` widget renders exclusively for concurrent `detached` background branches.
   - Pi's native Escape (`AbortSignal`) cancels the active `current` branch cleanly and aborts in-flight streams and tools, and steering (`Enter` while busy) steers the active `current` branch directly (skipping remaining queued tools in the batch, showing live steer feedback in the tool card, and merging both the steer and steered reply back into `main`).
   - Detached branches run concurrently on `@stateforward/hsm.ts` `BACKGROUND` state machines and wake `main` via hidden `graft-merge` follow-up messages (`triggerTurn: true, deliverAs: "followUp"`) when they merge.
5. **Shared SQLite Store:** Persists sessions, append-only turns, context pointers, audit transactions, A2A event logs, and FTS5 search index in `<cwd>/.graft/sessions.db` (100% schema-compatible with Python `graft`).

---

## CLI Flags

| Flag | Type | Default | Description |
|---|---|---|---|
| `--no-graft` | boolean | `false` | Start Pi with Graft disabled (enable later with `/graft on`) |
| `--graft-db <path>` | string | `<cwd>/.graft/sessions.db` | Override the SQLite database path |
| `--graft-skills-dir <dir>` | string | *(none)* | Load additional `SKILL.md` skills into Graft |
| `--graft-min-branch-skills <n\|none>` | string | `2` | Minimum child skills required for a branch to gain `graft_fork` (`none` auto-links all) |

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
