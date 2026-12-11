/**
 * Pi built-in tool wrappers and inspection formatters for `pi-graft`.
 *
 * Wraps Pi's active built-in tool factories (`read`, `grep`, `find`, `ls`, `edit`, `write`, `bash`)
 * without altering Pi's tool definitions or prompts.
 */

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { Store } from "./db.js";
import type { Provider } from "./providers.js";
import { BUILTIN } from "./skills.js";
import { CallToolResult, GraftTool, type ToolContext } from "./tools.js";

const BUILTIN_SET: ReadonlySet<string> = new Set(BUILTIN);

export interface ToolActivityEvent {
  phase: "start" | "end";
  branch: string;
  branchName: string | null;
  tool: string;
  toolUseId: string;
  summary: string;
  args: Record<string, unknown>;
  output?: string;
  isError?: boolean;
  durationMs?: number;
}

export type ToolEventHandler = (ev: ToolActivityEvent) => void | Promise<void>;

export interface PiCodingToolFactories {
  createReadTool: (cwd: string) => AgentTool<any>;
  createGrepTool: (cwd: string) => AgentTool<any>;
  createFindTool: (cwd: string) => AgentTool<any>;
  createLsTool: (cwd: string) => AgentTool<any>;
  createEditTool: (cwd: string) => AgentTool<any>;
  createWriteTool: (cwd: string) => AgentTool<any>;
  createBashTool: (cwd: string) => AgentTool<any>;
}

/**
 * Resolve the project SQLite store path: `<cwd>/.graft/sessions.db` (or `override` if provided).
 */
export function projectDbPath(cwd: string, override?: string | null): string {
  if (override && override.trim()) {
    const resolved = path.resolve(cwd, override.trim());
    fs.mkdirSync(path.dirname(resolved), { recursive: true });
    return resolved;
  }
  const graftDir = path.join(path.resolve(cwd), ".graft");
  try {
    fs.mkdirSync(graftDir, { recursive: true });
    return path.join(graftDir, "sessions.db");
  } catch {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "graft-sessions-"));
    return path.join(tmp, "sessions.db");
  }
}

export function summarizeToolArgs(
  tool: string,
  args: Record<string, unknown>,
  cwd: string,
): string {
  const root = path.resolve(cwd);
  const relPath = (raw: unknown): string => {
    const s = String(raw ?? "").trim();
    if (!s) return "?";
    const full = path.isAbsolute(s) ? path.resolve(s) : path.resolve(root, s);
    const rel = path.relative(root, full);
    return rel && !rel.startsWith("..") ? rel : s;
  };
  if (tool === "read" || tool === "edit" || tool === "write") {
    const fp = relPath(args.path ?? args.file_path);
    const offset =
      tool === "read" && typeof args.offset === "number" && args.offset > 0
        ? `:${args.offset}`
        : "";
    return `${tool} ${fp}${offset}`;
  }
  if (tool === "grep") {
    const pat = String(args.pattern ?? "").slice(0, 60);
    const where = args.path ? relPath(args.path) : ".";
    return `grep /${pat}/ in ${where}`;
  }
  if (tool === "find") {
    const pat = String(args.pattern ?? "").slice(0, 60);
    return `find ${pat}`;
  }
  if (tool === "ls") {
    const where = args.path ? relPath(args.path) : ".";
    return `ls ${where}`;
  }
  if (tool === "bash") {
    const cmd = String(args.command ?? "").replace(/\s+/g, " ").trim().slice(0, 80);
    return `bash: ${cmd}`;
  }
  return tool;
}

function normalizeSchema(raw: unknown): Record<string, unknown> {
  if (raw !== null && typeof raw === "object" && !Array.isArray(raw)) {
    const clone = JSON.parse(JSON.stringify(raw)) as Record<string, unknown>;
    if (clone.type === "object") {
      return clone;
    }
    return { type: "object", properties: {}, ...clone };
  }
  return { type: "object", properties: {} };
}

/**
 * Wrap one Pi `AgentTool` as a `GraftTool` with `AbortSignal` propagation and live `onToolEvent` hooks.
 */
export function wrapPiTool(
  piTool: AgentTool<any>,
  cwd: string,
  onToolEvent?: ToolEventHandler,
): GraftTool {
  const inputSchema = normalizeSchema(piTool.parameters);
  return new GraftTool({
    name: piTool.name,
    description: piTool.description,
    inputSchema,
    title: piTool.label ?? piTool.name,
    fn: async (args: Record<string, unknown>, call: ToolContext): Promise<CallToolResult> => {
      const started = Date.now();
      const summary = summarizeToolArgs(piTool.name, args, cwd);
      await onToolEvent?.({
        phase: "start",
        branch: call.branch,
        branchName: call.branchName,
        tool: piTool.name,
        toolUseId: call.toolUseId,
        summary,
        args: { ...args },
      });

      try {
        const res = await piTool.execute(
          call.toolUseId || `graft-${Date.now()}`,
          args,
          call.signal,
        );
        const blocks: Array<Record<string, unknown>> = [];
        for (const item of res.content ?? []) {
          if (item.type === "text") {
            blocks.push({ type: "text", text: item.text });
          } else if (item.type === "image") {
            blocks.push({ type: "text", text: `[image: ${item.mimeType}]` });
          }
        }
        const outText = blocks
          .filter((b) => b.type === "text" && typeof b.text === "string")
          .map((b) => b.text as string)
          .join("\n");
        const isError = res.isError === true;
        await onToolEvent?.({
          phase: "end",
          branch: call.branch,
          branchName: call.branchName,
          tool: piTool.name,
          toolUseId: call.toolUseId,
          summary,
          args: { ...args },
          output: outText,
          isError,
          durationMs: Date.now() - started,
        });
        return new CallToolResult({ content: blocks, isError });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        await onToolEvent?.({
          phase: "end",
          branch: call.branch,
          branchName: call.branchName,
          tool: piTool.name,
          toolUseId: call.toolUseId,
          summary,
          args: { ...args },
          output: call.signal?.aborted ? "Stopped while running." : msg,
          isError: true,
          durationMs: Date.now() - started,
        });
        if (call.signal?.aborted) {
          throw err;
        }
        return new CallToolResult({
          content: [{ type: "text", text: msg }],
          isError: true,
        });
      }
    },
  });
}

const DEFAULT_PI_TOOL_ORDER = ["read", "grep", "find", "ls", "edit", "write", "bash"] as const;

/**
 * Build Graft-wrapped Pi built-in tools from Pi's tool factories.
 *
 * When `activeToolNames` is provided (from `pi.getActiveTools()`), only the built-in tools
 * active in Pi are created (preserving Pi's `--tools`, `--no-tools`, and settings loadout in
 * Pi's active order). When omitted (`undefined` / `null`), all 7 Pi built-in tools are created.
 */
export function createPiCodingTools(
  cwd: string,
  factories: PiCodingToolFactories,
  onToolEvent?: ToolEventHandler,
  activeToolNames?: readonly string[] | null,
): GraftTool[] {
  const factoryByName: Record<string, (dir: string) => AgentTool<any>> = {
    read: factories.createReadTool,
    grep: factories.createGrepTool,
    find: factories.createFindTool,
    ls: factories.createLsTool,
    edit: factories.createEditTool,
    write: factories.createWriteTool,
    bash: factories.createBashTool,
  };

  const requested =
    activeToolNames === undefined || activeToolNames === null
      ? DEFAULT_PI_TOOL_ORDER
      : activeToolNames;

  const piTools: AgentTool<any>[] = [];
  const seen = new Set<string>();
  for (const name of requested) {
    if (seen.has(name)) {
      continue;
    }
    const factory = factoryByName[name];
    if (!factory) {
      continue;
    }
    seen.add(name);
    piTools.push(factory(cwd));
  }
  return piTools.map((t) => wrapPiTool(t, cwd, onToolEvent));
}

// ------------------------------------------------------------------ formatting utilities

export function formatBranches(store: Store, sessionId?: string | null): string {
  const rows = (
    sessionId === undefined || sessionId === null
      ? store.db
          .prepare(
            "SELECT timeline_id, source_id, name, status, join_reason FROM timelines ORDER BY created_at",
          )
          .all()
      : store.db
          .prepare(
            "SELECT timeline_id, source_id, name, status, join_reason FROM timelines " +
              "WHERE session_id=? ORDER BY created_at",
          )
          .all(sessionId)
  ) as Array<{
    timeline_id: string;
    source_id: string | null;
    name: string | null;
    status: string;
    join_reason: string | null;
  }>;

  if (rows.length === 0) {
    return "No branches yet.";
  }

  const lines = [
    "| ID | Name | Parent | Status | Skills | Turns |",
    "|---|---|---|---|---|---:|",
  ];
  const countStmt = store.db.prepare("SELECT COUNT(*) AS n FROM context WHERE timeline_id=?");
  for (const r of rows) {
    const tid = r.timeline_id;
    const name = r.name || (r.source_id === null ? "main" : tid);
    const parent = r.source_id || "-";
    const status = r.status + (r.join_reason ? ` (${r.join_reason})` : "");
    const skills =
      store
        .skillsFor(tid)
        .map((s) => s.name)
        .filter((n) => !BUILTIN_SET.has(n))
        .join(", ") || "-";
    const turns = (countStmt.get(tid) as { n: number }).n;
    lines.push(`| \`${tid}\` | \`${name}\` | \`${parent}\` | ${status} | ${skills} | ${turns} |`);
  }
  return lines.join("\n");
}

export function formatSessions(
  store: Store,
  currentSessionId?: string | null,
  limit = 20,
): string {
  const rows = store.sessions(limit);
  if (rows.length === 0) {
    return "No sessions recorded yet.";
  }
  const lines = [
    "| Session | Updated | Branches | Turns | Title |",
    "|---|---|---:|---:|---|",
  ];
  for (const r of rows) {
    const mark = r.session_id === currentSessionId ? " *(current)*" : "";
    const d = new Date(r.last_ts * 1000);
    const when = d.toISOString().slice(0, 16).replace("T", " ");
    const title = (r.title || "(untitled)").replace(/\|/g, "\\|");
    lines.push(
      `| \`${r.session_id}\`${mark} | ${when} | ${r.branches} | ${r.turns} | ${title} |`,
    );
  }
  return lines.join("\n");
}

export function formatUsage(provider: Provider | null | undefined): string {
  if (!provider || !provider.usage) {
    return "No provider usage recorded yet.";
  }
  const u = provider.usage;
  const callsLog = provider.callLog ?? [];
  const totalIn = u.input;
  const cached = u.cached;
  const cacheWrite = u.cacheWrite;
  const uncached = u.uncached;
  const out = u.output;
  const calls = u.calls || callsLog.length;
  const peak = callsLog.reduce((m, c) => Math.max(m, c.input), 0);
  const hit = totalIn > 0 ? (100 * cached) / totalIn : 0;
  const model = `${provider.name}:${provider.model}`;
  const lines = [
    `**Model:** \`${model}\``,
    `- **Calls:** ${calls}`,
    `- **Input:** ${totalIn.toLocaleString("en-US")} (cached ${cached.toLocaleString("en-US")} [${hit.toFixed(1)}%], cache_write ${cacheWrite.toLocaleString("en-US")}, uncached ${uncached.toLocaleString("en-US")})`,
    `- **Peak single-call input:** ${peak.toLocaleString("en-US")}`,
    `- **Output:** ${out.toLocaleString("en-US")}`,
  ];
  const byTag = provider.byTag ?? {};
  const tagKeys = Object.keys(byTag).sort();
  if (tagKeys.length > 0) {
    lines.push("");
    lines.push("| Role | Calls | Input | Cached | Output |");
    lines.push("|---|---:|---:|---:|---:|");
    for (const tag of tagKeys) {
      const t = byTag[tag];
      lines.push(
        `| \`${tag}\` | ${t.calls} | ${t.input.toLocaleString("en-US")} | ${t.cached.toLocaleString("en-US")} | ${t.output.toLocaleString("en-US")} |`,
      );
    }
  }
  return lines.join("\n");
}

export function formatSearch(
  store: Store,
  query: string,
  sessionId?: string | null,
  limit = 8,
  scope: "project" | "session" = "project",
): string {
  const q = query.trim();
  if (!q) {
    return "Usage: `/search <query>`";
  }
  const hits = store.search(q, { limit, sessionId: sessionId ?? null, scope });
  if (hits.length === 0) {
    return `No committed history matched \`${q}\`.`;
  }
  const lines = [`Found ${hits.length} match(es) for \`${q}\`:`];
  for (const h of hits) {
    const branch = h.source_id === null ? "main" : h.branch_name || h.owner_timeline;
    const hitSid = h.session_id || "default";
    let where: string;
    if (sessionId && hitSid !== sessionId) {
      const date = h.ts ? new Date(h.ts * 1000).toISOString().slice(0, 10) : "?";
      where = `session:${hitSid} ${date} ${branch}`;
    } else {
      where = branch;
    }
    const what = h.kind === "tool_result" && h.tool_name ? `tool:${h.tool_name}` : h.role;
    const snip = String(h.snippet).replace(/\s+/g, " ").trim();
    lines.push(`- \`[#${h.row_id}]\` (\`${where}\`, ${what}): ${snip}`);
  }
  return lines.join("\n");
}

export function formatDump(store: Store, sessionId?: string | null): string {
  return `\`\`\`text\n${store.dump(sessionId ?? null)}\n\`\`\``;
}
