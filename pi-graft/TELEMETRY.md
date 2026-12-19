# Telemetry & Cardinality Analysis (`pi-graft`)

`pi-graft` emits OpenTelemetry (OTEL) traces and metrics under the instrumentation scope:

- **Scope Name:** `graft.pi`
- **Scope Version:** `0.1.0`
- **Implementation:** [src/telemetry.ts](src/telemetry.ts)

All telemetry obeys **CORE-OBS-001** (OTEL spans and metrics at every runtime and I/O boundary) and **CORE-OBS-002** (strictly bounded, low-cardinality attributes enforced both statically via TypeScript types and dynamically at runtime via `sanitizeAttributes`).

---

## Attribute Allowlist & Cardinality Bounds

Only five attribute keys exist in `GraftAttributes`. Any other key or any value outside its closed enum is stripped by `sanitizeAttributes()` before reaching the OTEL API.

| Attribute Key | Allowed Values | Cardinality |
|---|---|---:|
| `graft.timeline_kind` | `main`, `current`, `detached` | 3 |
| `graft.join_reason` | `done`, `out_of_scope`, `failed`, `cancelled` | 4 |
| `graft.outcome` | `ok`, `error`, `refused`, `cancelled` | 4 |
| `graft.tool_kind` | `fork`, `merge`, `stop`, `search`, `capability` | 5 |
| `graft.compaction_mode` | `turns`, `summary` | 2 |

### Explicitly Forbidden Attributes (Zero Unbounded Cardinality)

The following MUST NEVER appear on any span or metric attribute:

- `session_id`, `context_id`, `task_id`
- `timeline_id`, `branch_id`, `branch_name`
- `tool_name` (arbitrary host/MCP tool names), `tool_use_id`
- Model prompts, assistant outputs, tool arguments, tool outputs, file paths, or search queries
- Raw error messages (span error status carries only `Error.name`, e.g. `ModelCallTimeout`)

---

## Spans

| Span Name | Emitter | Attributes | Purpose |
|---|---|---|---|
| `graft.model.call` | `Host.complete` ([src/harness.ts](src/harness.ts)) | `graft.timeline_kind`, `graft.outcome` (on error) | Latency and failure tracking for every LLM call across `main`, `current`, and `detached` timelines |
| `graft.fork.commit` | `Host.commitBranch` ([src/harness.ts](src/harness.ts)) | `graft.timeline_kind`, `graft.tool_kind` (`fork`) | Atomic SQLite branch creation and skill linking |
| `graft.join.apply` | `Host.applyJoin` ([src/harness.ts](src/harness.ts)) | `graft.timeline_kind`, `graft.join_reason` | Deterministic pointer-based branch merge and FTS5 indexing |
| `graft.tool.call` | `Host.callTool` ([src/harness.ts](src/harness.ts)) | `graft.tool_kind` (`capability`) | Capability tool execution duration and error status |
| `graft.search` | `Host.search` ([src/harness.ts](src/harness.ts)) | `graft.tool_kind` (`search`) | Out-of-view committed FTS5 history recall |
| `graft.compaction` | `Host.maybeCompact` ([src/harness.ts](src/harness.ts)) | `graft.compaction_mode` | Extractive (`turns`) or `summary` view compaction |

---

## Metrics & Worst-Case Series Cardinality

| Metric Name | Instrument | Unit | Attributes Attached | Max Series |
|---|---|---|---|---:|
| `graft.fork.count` | Counter | `{forks}` | `graft.timeline_kind` (3) × `graft.outcome` (4) | 12 |
| `graft.join.count` | Counter | `{joins}` | `graft.timeline_kind` (3) × `graft.join_reason` (4) × `graft.outcome` (4) | 48 |
| `graft.steer.count` | Counter | `{steers}` | `graft.timeline_kind` (3) | 3 |
| `graft.tool.calls` | Counter | `{calls}` | `graft.tool_kind` (5) × `graft.outcome` (4) | 20 |
| `graft.tool.duration_ms` | Histogram | `ms` | `graft.tool_kind` (5) × `graft.outcome` (4) | 20 |
| `graft.compaction.count` | Counter | `{compactions}` | `graft.compaction_mode` (2) × `graft.outcome` (4) | 8 |
| `graft.search.count` | Counter | `{searches}` | `graft.outcome` (4) | 4 |
| `graft.db.tx.count` | Counter | `{transactions}` | `graft.outcome` (4) | 4 |

**Total bounded metric series ceiling:** ≤ 119 time series across the entire package, completely independent of user count, session count, branch count, repository size, or tool catalog size.

---

## No-Op Default Behavior

`pi-graft` depends only on `@opentelemetry/api` (never bundles an SDK or exporter). When Pi or the host application registers a `TracerProvider` / `MeterProvider`, `graft.pi` signals flow automatically; otherwise every span and metric call is a zero-overhead no-op.
