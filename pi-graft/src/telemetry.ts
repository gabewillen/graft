/**
 * OpenTelemetry wrapper for pi-graft (`graft.pi`).
 *
 * Enforces bounded, low-cardinality attributes on all spans and metrics (CORE-OBS-001 / CORE-OBS-002).
 * Unbounded keys (session_id, branch_id, prompts, file paths, search queries) are strictly forbidden
 * both at the TypeScript type level and via runtime allowlist sanitization.
 */

import {
  metrics,
  SpanStatusCode,
  trace,
  type Attributes,
  type Counter,
  type Histogram,
  type Meter,
  type Span,
  type Tracer,
} from "@opentelemetry/api";

export const INSTRUMENTATION_NAME = "graft.pi";
export const INSTRUMENTATION_VERSION = "0.1.0";

export type TimelineKind = "main" | "current" | "detached";
export type JoinReason = "done" | "out_of_scope" | "failed" | "cancelled";
export type Outcome = "ok" | "error" | "refused" | "cancelled";
export type ToolKind = "fork" | "merge" | "stop" | "search" | "capability";
export type CompactionMode = "turns" | "summary";

export interface GraftAttributes {
  "graft.timeline_kind"?: TimelineKind;
  "graft.join_reason"?: JoinReason;
  "graft.outcome"?: Outcome;
  "graft.tool_kind"?: ToolKind;
  "graft.compaction_mode"?: CompactionMode;
}

const ALLOWED_VALUES: Record<keyof GraftAttributes, ReadonlySet<string>> = {
  "graft.timeline_kind": new Set<TimelineKind>(["main", "current", "detached"]),
  "graft.join_reason": new Set<JoinReason>(["done", "out_of_scope", "failed", "cancelled"]),
  "graft.outcome": new Set<Outcome>(["ok", "error", "refused", "cancelled"]),
  "graft.tool_kind": new Set<ToolKind>(["fork", "merge", "stop", "search", "capability"]),
  "graft.compaction_mode": new Set<CompactionMode>(["turns", "summary"]),
};

/**
 * Runtime defense-in-depth: strips any key not in the bounded low-cardinality allowlist
 * and drops any value outside its enum set.
 */
export function sanitizeAttributes(attrs?: GraftAttributes | Record<string, unknown>): Attributes {
  const out: Attributes = {};
  if (!attrs) {
    return out;
  }
  for (const [key, allowed] of Object.entries(ALLOWED_VALUES) as Array<
    [keyof GraftAttributes, ReadonlySet<string>]
  >) {
    const val = (attrs as Record<string, unknown>)[key];
    if (typeof val === "string" && allowed.has(val)) {
      out[key] = val;
    }
  }
  return out;
}

export function getTracer(): Tracer {
  return trace.getTracer(INSTRUMENTATION_NAME, INSTRUMENTATION_VERSION);
}

export function getMeter(): Meter {
  return metrics.getMeter(INSTRUMENTATION_NAME, INSTRUMENTATION_VERSION);
}

export interface GraftMetrics {
  readonly forkCount: Counter;
  readonly joinCount: Counter;
  readonly steerCount: Counter;
  readonly toolCalls: Counter;
  readonly toolDurationMs: Histogram;
  readonly compactionCount: Counter;
  readonly searchCount: Counter;
  readonly dbTxCount: Counter;
}

let cachedMetrics: GraftMetrics | null = null;

export function getMetrics(): GraftMetrics {
  if (cachedMetrics) {
    return cachedMetrics;
  }
  const meter = getMeter();
  cachedMetrics = {
    forkCount: meter.createCounter("graft.fork.count", {
      description: "Number of graft fork operations by timeline kind and outcome",
    }),
    joinCount: meter.createCounter("graft.join.count", {
      description: "Number of graft join operations by timeline kind, join reason, and outcome",
    }),
    steerCount: meter.createCounter("graft.steer.count", {
      description: "Number of user steering messages delivered to active timelines by timeline kind",
    }),
    toolCalls: meter.createCounter("graft.tool.calls", {
      description: "Number of tool invocations by tool kind and outcome",
    }),
    toolDurationMs: meter.createHistogram("graft.tool.duration_ms", {
      description: "Tool invocation duration in milliseconds",
      unit: "ms",
    }),
    compactionCount: meter.createCounter("graft.compaction.count", {
      description: "Number of compaction operations by mode and outcome",
    }),
    searchCount: meter.createCounter("graft.search.count", {
      description: "Number of FTS5 history searches by outcome",
    }),
    dbTxCount: meter.createCounter("graft.db.tx.count", {
      description: "Number of SQLite store transactions by outcome",
    }),
  };
  return cachedMetrics;
}

/** Reset cached instruments (useful in tests that swap the global MeterProvider). */
export function resetMetricsCache(): void {
  cachedMetrics = null;
}

export async function withSpan<T>(
  name: string,
  attrs: GraftAttributes,
  fn: (span: Span) => Promise<T> | T,
): Promise<T> {
  const tracer = getTracer();
  return tracer.startActiveSpan(name, { attributes: sanitizeAttributes(attrs) }, async (span) => {
    try {
      const result = await fn(span);
      span.setStatus({ code: SpanStatusCode.OK });
      return result;
    } catch (err) {
      const errorName = err instanceof Error ? err.name : "Error";
      span.setStatus({ code: SpanStatusCode.ERROR, message: errorName });
      span.setAttribute("graft.outcome", "error");
      throw err;
    } finally {
      span.end();
    }
  });
}

export function withSpanSync<T>(
  name: string,
  attrs: GraftAttributes,
  fn: (span: Span) => T,
): T {
  const tracer = getTracer();
  return tracer.startActiveSpan(name, { attributes: sanitizeAttributes(attrs) }, (span) => {
    try {
      const result = fn(span);
      span.setStatus({ code: SpanStatusCode.OK });
      return result;
    } catch (err) {
      const errorName = err instanceof Error ? err.name : "Error";
      span.setStatus({ code: SpanStatusCode.ERROR, message: errorName });
      span.setAttribute("graft.outcome", "error");
      throw err;
    } finally {
      span.end();
    }
  });
}
