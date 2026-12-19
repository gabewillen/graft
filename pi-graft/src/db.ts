/**
 * SQLite store for Agent Grafts (spec: "Everything is SQLite").
 *
 * 1-to-1 TypeScript port of `graft/db.py` using Node's built-in `node:sqlite` (`DatabaseSync`).
 * Produces and reads `.graft/*.db` files that are 100% schema-compatible with Python Graft.
 *
 * Row content encoding (provider-neutral):
 *   text         content = the text
 *   tool_use     content = {"id", "input"}            tool_name = tool
 *   tool_result  content = {"tool_use_id", "content", "is_error"}  tool_name = tool
 *   thinking     content = {"thinking", "signature"} or {"redacted": data}
 *
 * Rendering rule: consecutive rows with the same role form one message. That is the
 * only mapping from rows to messages; there is no other normalization at render time.
 */

import { DatabaseSync, type SQLInputValue } from "node:sqlite";
import { getMetrics, sanitizeAttributes } from "./telemetry.js";
import {
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_MERGE,
  type ToolDefinition,
} from "./tools.js";

const FTS_SIMPLE = /^[A-Za-z0-9_]+$/;

/** Extract clean searchable text from a stored turn row (null for non-searchable kinds). */
export function ftsText(kind: string, content: string): string | null {
  if (kind === "text") {
    return content || null;
  }
  if (kind === "tool_result") {
    let data: unknown;
    try {
      data = JSON.parse(content);
    } catch {
      return null;
    }
    if (data !== null && typeof data === "object" && !Array.isArray(data)) {
      const obj = data as Record<string, unknown>;
      if (obj.not_run) {
        return null;
      }
      const txt = obj.content === undefined || obj.content === null ? "" : String(obj.content);
      return txt || null;
    }
  }
  return null;
}

/**
 * Build a safe FTS5 MATCH expression so identifiers with hyphens, hashes, dots, or colons
 * (e.g. 'ERR-8492', 'us-east-2', '#sev1-platform') never trigger FTS5 syntax errors.
 */
export function ftsQuery(raw: string, useOr = false): string {
  const tokens = raw
    .trim()
    .split(/\s+/)
    .filter((t) => t.length > 0);
  if (tokens.length === 0) {
    return "";
  }
  const quoted = tokens.map((t) =>
    FTS_SIMPLE.test(t) ? t : `"${t.replace(/"/g, '""')}"`,
  );
  return quoted.join(useOr ? " OR " : " ");
}

export const SCHEMA = `
CREATE TABLE IF NOT EXISTS skills(
  skill_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL,
  description TEXT NOT NULL, instructions TEXT NOT NULL,
  parent TEXT);
CREATE TABLE IF NOT EXISTS tools(
  tool_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, input_schema TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS skill_tools(
  skill_id INTEGER NOT NULL REFERENCES skills, tool_id INTEGER NOT NULL REFERENCES tools,
  PRIMARY KEY(skill_id, tool_id));

CREATE TABLE IF NOT EXISTS sessions(
  session_id TEXT PRIMARY KEY,
  root_timeline TEXT UNIQUE NOT NULL,
  context_id TEXT NOT NULL,
  cwd TEXT,
  title TEXT,
  created_at REAL NOT NULL);

CREATE TABLE IF NOT EXISTS timelines(
  timeline_id TEXT PRIMARY KEY, source_id TEXT REFERENCES timelines,
  status TEXT NOT NULL, created_at REAL NOT NULL,
  session_id TEXT NOT NULL DEFAULT 'default',
  -- the id the model knows a graft by (\`fork\`'s \`id\`, or one drawn): unique per session, never reused
  name TEXT,
  join_reason TEXT, join_trigger INTEGER,
  UNIQUE(session_id, name));
CREATE TABLE IF NOT EXISTS timeline_skills(
  timeline_id TEXT NOT NULL REFERENCES timelines, skill_id INTEGER NOT NULL REFERENCES skills,
  PRIMARY KEY(timeline_id, skill_id));

CREATE TABLE IF NOT EXISTS turns(
  row_id INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_timeline TEXT NOT NULL REFERENCES timelines,
  role TEXT NOT NULL CHECK(role IN ('user','assistant')),
  kind TEXT NOT NULL CHECK(kind IN ('text','tool_use','tool_result','thinking')),
  tool_name TEXT, content TEXT NOT NULL, tokens INTEGER, ts REAL NOT NULL,
  -- 1: written by the harness (merge results, a branch's fork result, an implicit merge call and
  -- its result, a skipped join's note). Set only by the harness; a harness row is recognised by
  -- this mark, never by what its text says.
  harness INTEGER NOT NULL DEFAULT 0 CHECK(harness IN (0, 1)));

CREATE TABLE IF NOT EXISTS context(
  timeline_id TEXT NOT NULL REFERENCES timelines, pos INTEGER NOT NULL,
  row_id INTEGER NOT NULL REFERENCES turns,
  PRIMARY KEY(timeline_id, pos), UNIQUE(timeline_id, row_id));

CREATE TABLE IF NOT EXISTS transactions(
  tx_id INTEGER PRIMARY KEY AUTOINCREMENT, timeline_id TEXT NOT NULL REFERENCES timelines,
  kind TEXT NOT NULL CHECK(kind IN ('branch','join')),
  status TEXT NOT NULL, committed_sql TEXT,
  target TEXT, scratch TEXT);

-- Extractive compactions (spec: Compaction; see Store.workingView). Each row stores the new
-- working view as an ordered pointer list (kept rows + note rows + the fresh message) and
-- after_pos, the context position at commit; later turns (pos > after_pos) follow the list.
-- Compressed messages written by a compaction: row_id condenses the contiguous window
-- begin_row_id..end_row_id (inclusive, in the timeline's working-view order at compaction time).
CREATE TABLE IF NOT EXISTS compressions(
  row_id INTEGER PRIMARY KEY REFERENCES turns, timeline_id TEXT NOT NULL REFERENCES timelines,
  begin_row_id INTEGER NOT NULL REFERENCES turns, end_row_id INTEGER NOT NULL REFERENCES turns);
CREATE TABLE IF NOT EXISTS compactions(
  compaction_id INTEGER PRIMARY KEY AUTOINCREMENT, timeline_id TEXT NOT NULL REFERENCES timelines,
  view_row_ids TEXT NOT NULL, after_pos INTEGER NOT NULL, ts REAL NOT NULL);

-- User messages whose callers withdrew them after the row was written (spec: State machine), per
-- timeline that holds the conversation they were asked in. The row itself is never edited: in
-- that timeline's view the mark shows it as a withdrawn message, never a request, trigger or seed
-- candidate, and a marked row is never seeded. Another timeline points at the row only if it was
-- seeded before the withdrawal (a background graft made for that request, which stops); it sees
-- the row as it was.
CREATE TABLE IF NOT EXISTS withdrawals(
  timeline_id TEXT NOT NULL REFERENCES timelines, row_id INTEGER NOT NULL REFERENCES turns,
  ts REAL NOT NULL, PRIMARY KEY(timeline_id, row_id));

-- The host's event log (spec: Host Interface, Delivery): one A2A StreamResponse per row, at the
-- position the session gave it; append-only. \`task_id\` is the task it is about (NULL: context-level).
CREATE TABLE IF NOT EXISTS a2a_events(
  session_id TEXT NOT NULL DEFAULT 'default',
  seq INTEGER NOT NULL, task_id TEXT, body TEXT NOT NULL,
  PRIMARY KEY(session_id, seq));
CREATE TRIGGER IF NOT EXISTS a2a_events_no_update BEFORE UPDATE ON a2a_events
BEGIN SELECT RAISE(ABORT, 'a2a_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS a2a_events_no_delete BEFORE DELETE ON a2a_events
BEGIN SELECT RAISE(ABORT, 'a2a_events is append-only'); END;

CREATE TRIGGER IF NOT EXISTS turns_no_update BEFORE UPDATE ON turns
  BEGIN SELECT RAISE(ABORT, 'turns is append-only'); END;
CREATE TRIGGER IF NOT EXISTS turns_no_delete BEFORE DELETE ON turns
  BEGIN SELECT RAISE(ABORT, 'turns is append-only'); END;
CREATE TRIGGER IF NOT EXISTS context_no_update BEFORE UPDATE ON context
  BEGIN SELECT RAISE(ABORT, 'context is append-only'); END;
CREATE TRIGGER IF NOT EXISTS context_no_delete BEFORE DELETE ON context
  BEGIN SELECT RAISE(ABORT, 'context is append-only'); END;

-- Full-text search index over committed history (main's text rows + merged branches' text and
-- tool_result rows, minus withdrawn and harness rows). Maintained transactionally with turns,
-- commit_join, and mark_withdrawn.
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(content, tokenize='porter unicode61');
`;

export const TURN_COLS =
  "row_id, owner_timeline, role, kind, tool_name, content, tokens, ts, harness";

// The withdrawal mark, read with every row of a timeline's view (1: withdrawn in that timeline).
export const WITHDRAWN_COL =
  "EXISTS(SELECT 1 FROM withdrawals w WHERE w.timeline_id = c.timeline_id " +
  "AND w.row_id = t.row_id) AS withdrawn";

// How a withdrawn message is shown to the model: marked, so it is never read as a live request.
export const WITHDRAWN_NOTE =
  "(harness note: the user withdrew the following message; do not answer it or act on it) ";

export type TurnRole = "user" | "assistant";
export type TurnKind = "text" | "tool_use" | "tool_result" | "thinking";

export type SkillToolRef = ToolDefinition | string;

export interface Skill {
  name: string;
  description: string;
  instructions: string;
  tools: SkillToolRef[];
  parent?: string | null;
}

/**
 * One entry of a committed branch call: the new timeline, its seed pointers and skills.
 * A focus graft takes the conversation; the others run in the background.
 */
export interface Graft {
  child: string;
  seed: number[];
  skills: string[];
  focus?: boolean;
  name?: string | null;
  turn?: number[];
  result?: Record<string, unknown> | null;
}

export interface SkillRow {
  skill_id: number;
  name: string;
  description: string;
  instructions: string;
  parent: string | null;
}

export interface SessionRow {
  session_id: string;
  root_timeline: string;
  context_id: string;
  cwd: string | null;
  title: string | null;
  created_at: number;
}

export interface SessionSummaryRow extends SessionRow {
  branches: number;
  turns: number;
  last_ts: number;
}

export interface TimelineRow {
  timeline_id: string;
  source_id: string | null;
  status: string;
  created_at: number;
  session_id: string;
  name: string | null;
  join_reason: string | null;
  join_trigger: number | null;
}

export interface TurnRow {
  row_id: number;
  owner_timeline: string;
  role: TurnRole;
  kind: TurnKind;
  tool_name: string | null;
  content: string;
  tokens: number | null;
  ts: number;
  harness: number;
}

export interface ViewRow extends TurnRow {
  pos: number;
  withdrawn: number;
}

/** Minimal row shape accepted by `rowBlock`, `render`, and `validate`. */
export interface RenderableRow {
  row_id?: number | null;
  owner_timeline?: string | null;
  role: TurnRole;
  kind: TurnKind;
  tool_name?: string | null;
  content: string;
  harness?: number | boolean;
  withdrawn?: number | boolean;
  window?: [number, number];
}

export interface SearchHit {
  row_id: number;
  owner_timeline: string;
  source_id: string | null;
  session_id: string;
  branch_name: string | null;
  role: TurnRole;
  kind: TurnKind;
  tool_name: string | null;
  ts: number;
  snippet: string;
  rank: number;
}

export interface TextBlock {
  type: "text";
  text: string;
  harness?: boolean;
}

export interface ToolUseBlock {
  type: "tool_use";
  id: string;
  name: string;
  input: Record<string, unknown>;
}

export interface ToolResultBlock {
  type: "tool_result";
  tool_use_id: string;
  content: unknown;
  is_error: boolean;
}

export interface ThinkingBlock {
  type: "thinking";
  [key: string]: unknown;
}

export type ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock | ThinkingBlock;

export interface NeutralMessage {
  role: TurnRole;
  content: ContentBlock[];
}

export interface CommitJoinOptions {
  merge: number | null;
  implicit: { use: Record<string, unknown>; result: Record<string, unknown> } | null;
  result: Record<string, unknown> | null;
  note: string | null;
  trigger: number | null;
  tx: number;
  status: string;
  committedSql: string | null;
  scratch: unknown;
  closing?: ReadonlyArray<readonly [string, string, unknown]>;
}

export interface SearchOptions {
  limit?: number;
  excludeRows?: Iterable<number>;
  sessionId?: string | null;
  scope?: "project" | "session";
}

function nowSec(): number {
  return Date.now() / 1000;
}

function plainRow<T>(row: unknown): T {
  return { ...(row as Record<string, unknown>) } as T;
}

function plainRows<T>(rows: unknown[]): T[] {
  return rows.map((r) => plainRow<T>(r));
}

function safeJson(value: unknown): string {
  return JSON.stringify(value, (_k, v) => (typeof v === "bigint" ? v.toString() : v));
}

export class Store {
  readonly path: string;
  readonly db: DatabaseSync;

  constructor(path: string) {
    this.path = path;
    this.db = new DatabaseSync(path);
    this.db.exec("PRAGMA journal_mode=WAL");
    this.db.exec("PRAGMA synchronous=NORMAL");
    this.db.exec("PRAGMA busy_timeout=5000");
    this.db.exec("PRAGMA foreign_keys=ON");

    const turnCols = this.tableColumns("turns");
    if (turnCols.length > 0 && !turnCols.includes("harness")) {
      throw new Error(
        `${path} was written by an older graft: its turns carry no harness mark, so ` +
          "harness notes cannot be told from user messages. Re-run to produce a new store.",
      );
    }

    this.db.exec(SCHEMA);

    const skillCols = this.tableColumns("skills");
    if (skillCols.length > 0 && !skillCols.includes("parent")) {
      this.db.exec("ALTER TABLE skills ADD COLUMN parent TEXT");
    }
    const tlCols = this.tableColumns("timelines");
    if (tlCols.length > 0 && !tlCols.includes("session_id")) {
      this.db.exec("ALTER TABLE timelines ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'");
    }
    const a2aCols = this.tableColumns("a2a_events");
    if (a2aCols.length > 0 && !a2aCols.includes("session_id")) {
      this.db.exec("ALTER TABLE a2a_events ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'");
    }
  }

  close(): void {
    this.db.close();
  }

  private tableColumns(table: string): string[] {
    const rows = this.db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
    return rows.map((r) => r.name);
  }

  // ---------- skills ----------
  upsertTool(tool: ToolDefinition): number {
    const schema: Record<string, unknown> = { ...tool.inputSchema, description: tool.description };
    const serialized = JSON.stringify(schema);
    const existing = this.db
      .prepare("SELECT tool_id FROM tools WHERE name=?")
      .get(tool.name) as { tool_id: number } | undefined;
    if (existing) {
      this.db
        .prepare("UPDATE tools SET input_schema=? WHERE tool_id=?")
        .run(serialized, existing.tool_id);
      return existing.tool_id;
    }
    const ins = this.db
      .prepare("INSERT INTO tools(name, input_schema) VALUES (?,?)")
      .run(tool.name, serialized);
    return Number(ins.lastInsertRowid);
  }

  addSkill(skill: Skill): number {
    const res = this.db
      .prepare("INSERT INTO skills(name, description, instructions, parent) VALUES (?,?,?,?)")
      .run(skill.name, skill.description, skill.instructions, skill.parent ?? null);
    const sid = Number(res.lastInsertRowid);
    for (const t of skill.tools) {
      if (typeof t === "string") {
        throw new Error(`skill ${JSON.stringify(skill.name)} has unresolved tool name ${JSON.stringify(t)}`);
      }
      const schema: Record<string, unknown> = { ...t.inputSchema, description: t.description };
      const existing = this.db
        .prepare("SELECT tool_id FROM tools WHERE name=?")
        .get(t.name) as { tool_id: number } | undefined;
      let tid: number;
      if (existing) {
        tid = existing.tool_id;
      } else {
        const ins = this.db
          .prepare("INSERT INTO tools(name, input_schema) VALUES (?,?)")
          .run(t.name, JSON.stringify(schema));
        tid = Number(ins.lastInsertRowid);
      }
      this.db.prepare("INSERT INTO skill_tools VALUES (?,?)").run(sid, tid);
    }
    return sid;
  }

  /**
   * Idempotently insert or update a skill and its tool links without changing `skill_id`,
   * preserving all existing `timeline_skills` foreign keys.
   */
  upsertSkill(skill: Skill): number {
    const resolvedTools: ToolDefinition[] = [];
    for (const t of skill.tools) {
      if (typeof t === "string") {
        throw new Error(`skill ${JSON.stringify(skill.name)} has unresolved tool name ${JSON.stringify(t)}`);
      }
      resolvedTools.push(t);
    }

    const desiredToolIds: number[] = [];
    const desiredSet = new Set<number>();
    for (const t of resolvedTools) {
      const tid = this.upsertTool(t);
      if (!desiredSet.has(tid)) {
        desiredSet.add(tid);
        desiredToolIds.push(tid);
      }
    }

    const existing = this.db
      .prepare("SELECT skill_id FROM skills WHERE name=?")
      .get(skill.name) as { skill_id: number } | undefined;

    if (existing) {
      const sid = existing.skill_id;
      this.db
        .prepare("UPDATE skills SET description=?, instructions=?, parent=? WHERE skill_id=?")
        .run(skill.description, skill.instructions, skill.parent ?? null, sid);

      const currentRows = this.db
        .prepare("SELECT tool_id FROM skill_tools WHERE skill_id=?")
        .all(sid) as Array<{ tool_id: number }>;
      const currentSet = new Set(currentRows.map((r) => r.tool_id));

      const delStmt = this.db.prepare("DELETE FROM skill_tools WHERE skill_id=? AND tool_id=?");
      for (const tid of currentSet) {
        if (!desiredSet.has(tid)) {
          delStmt.run(sid, tid);
        }
      }
      const insStmt = this.db.prepare("INSERT OR IGNORE INTO skill_tools VALUES (?,?)");
      for (const tid of desiredToolIds) {
        if (!currentSet.has(tid)) {
          insStmt.run(sid, tid);
        }
      }
      return sid;
    }

    const res = this.db
      .prepare("INSERT INTO skills(name, description, instructions, parent) VALUES (?,?,?,?)")
      .run(skill.name, skill.description, skill.instructions, skill.parent ?? null);
    const sid = Number(res.lastInsertRowid);
    const insStmt = this.db.prepare("INSERT OR IGNORE INTO skill_tools VALUES (?,?)");
    for (const tid of desiredToolIds) {
      insStmt.run(sid, tid);
    }
    return sid;
  }

  /**
   * Remove skills not in `keepNames` that have zero rows in `timeline_skills`.
   * Historical skills still referenced by prior sessions' timelines remain intact for `dump()` and FK integrity.
   */
  pruneUnreferencedSkills(keepNames: Iterable<string>): string[] {
    const keep = new Set(keepNames);
    const rows = this.db
      .prepare(
        "SELECT s.skill_id, s.name FROM skills s " +
          "WHERE NOT EXISTS (SELECT 1 FROM timeline_skills ts WHERE ts.skill_id = s.skill_id) " +
          "ORDER BY s.skill_id",
      )
      .all() as Array<{ skill_id: number; name: string }>;
    const removed: string[] = [];
    const delTools = this.db.prepare("DELETE FROM skill_tools WHERE skill_id=?");
    const delSkill = this.db.prepare("DELETE FROM skills WHERE skill_id=?");
    for (const r of rows) {
      if (!keep.has(r.name)) {
        delTools.run(r.skill_id);
        delSkill.run(r.skill_id);
        removed.push(r.name);
      }
    }
    return removed;
  }

  skillNames(): string[] {
    const rows = this.db
      .prepare("SELECT name FROM skills ORDER BY skill_id")
      .all() as Array<{ name: string }>;
    return rows.map((r) => r.name);
  }

  parentOf(name: string): string | null {
    const row = this.db
      .prepare("SELECT parent FROM skills WHERE name=?")
      .get(name) as { parent: string | null } | undefined;
    return row ? row.parent : null;
  }

  topLevelSkills(exclude: Iterable<string> = []): string[] {
    const excluded = new Set(exclude);
    const rows = this.db
      .prepare("SELECT name FROM skills WHERE parent IS NULL ORDER BY skill_id")
      .all() as Array<{ name: string }>;
    return rows.map((r) => r.name).filter((n) => !excluded.has(n));
  }

  childrenOf(parents: Iterable<string>, exclude: Iterable<string> = []): string[] {
    const parentList = Array.from(new Set(parents));
    if (parentList.length === 0) {
      return [];
    }
    const excluded = new Set(exclude);
    const placeholders = parentList.map(() => "?").join(",");
    const rows = this.db
      .prepare(`SELECT name FROM skills WHERE parent IN (${placeholders}) ORDER BY skill_id`)
      .all(...parentList) as Array<{ name: string }>;
    return rows.map((r) => r.name).filter((n) => !excluded.has(n));
  }

  skillsFor(tl: string): SkillRow[] {
    return plainRows<SkillRow>(
      this.db
        .prepare(
          "SELECT s.* FROM skills s JOIN timeline_skills ts USING(skill_id) " +
            "WHERE ts.timeline_id=? ORDER BY s.skill_id",
        )
        .all(tl),
    );
  }

  /** Capabilities are exactly timeline_skills -> skill_tools (spec). */
  toolsFor(tl: string): ToolDefinition[] {
    const rows = this.db
      .prepare(
        "SELECT DISTINCT t.tool_id, t.name, t.input_schema FROM tools t JOIN skill_tools st " +
          "USING(tool_id) JOIN timeline_skills ts USING(skill_id) WHERE ts.timeline_id=? " +
          "ORDER BY t.tool_id",
      )
      .all(tl) as Array<{ tool_id: number; name: string; input_schema: string }>;
    return rows.map((r) => {
      const schema = JSON.parse(r.input_schema) as Record<string, unknown>;
      const desc = typeof schema.description === "string" ? schema.description : "";
      delete schema.description;
      return { name: r.name, description: desc, inputSchema: schema };
    });
  }

  // ---------- sessions ----------
  registerSession(
    sessionId: string,
    rootTimeline: string,
    contextId: string,
    cwd: string | null = null,
    title: string | null = null,
  ): void {
    this.db
      .prepare(
        "INSERT OR IGNORE INTO sessions(session_id, root_timeline, context_id, cwd, title, created_at) " +
          "VALUES (?,?,?,?,?,?)",
      )
      .run(sessionId, rootTimeline, contextId, cwd, title, nowSec());
  }

  setSessionTitle(sessionId: string, title: string, overwrite = false): void {
    const clean = title.trim().split(/\s+/).filter(Boolean).join(" ").slice(0, 100);
    if (!clean) {
      return;
    }
    if (overwrite) {
      this.db.prepare("UPDATE sessions SET title=? WHERE session_id=?").run(clean, sessionId);
    } else {
      this.db
        .prepare(
          "UPDATE sessions SET title=? WHERE session_id=? AND (title IS NULL OR title = '')",
        )
        .run(clean, sessionId);
    }
  }

  session(sessionId: string): SessionRow | null {
    const r = this.db.prepare("SELECT * FROM sessions WHERE session_id=?").get(sessionId);
    return r ? plainRow<SessionRow>(r) : null;
  }

  /** List sessions in this store, most recently active first. */
  sessions(limit = 20): SessionSummaryRow[] {
    const lim = Math.max(1, Math.trunc(limit));
    const rows = this.db
      .prepare(
        "SELECT s.session_id, s.root_timeline, s.context_id, s.cwd, s.title, s.created_at, " +
          "  (SELECT COUNT(*) FROM timelines tl WHERE tl.session_id = s.session_id AND tl.source_id IS NOT NULL) AS branches, " +
          "  (SELECT COUNT(*) FROM turns t JOIN timelines tl ON tl.timeline_id = t.owner_timeline " +
          "   WHERE tl.session_id = s.session_id AND t.harness = 0) AS turns, " +
          "  COALESCE((SELECT MAX(t.ts) FROM turns t JOIN timelines tl ON tl.timeline_id = t.owner_timeline " +
          "            WHERE tl.session_id = s.session_id), s.created_at) AS last_ts " +
          "FROM sessions s " +
          "ORDER BY last_ts DESC, s.created_at DESC " +
          "LIMIT ?",
      )
      .all(lim);
    return plainRows<SessionSummaryRow>(rows);
  }

  sessionOf(tl: string): string {
    const row = this.db
      .prepare("SELECT session_id FROM timelines WHERE timeline_id=?")
      .get(tl) as { session_id: string } | undefined;
    return row ? row.session_id : "default";
  }

  // ---------- timelines ----------
  createTimeline(
    tl: string,
    source: string | null,
    skills: Iterable<string>,
    status = "active",
    name: string | null = null,
    sessionId: string | null = null,
  ): void {
    const sid =
      sessionId !== null
        ? sessionId
        : source !== null
          ? this.sessionOf(source)
          : "default";
    this.db
      .prepare(
        "INSERT INTO timelines(timeline_id, source_id, status, created_at, session_id, name) VALUES (?,?,?,?,?,?)",
      )
      .run(tl, source, status, nowSec(), sid, name);
    this.linkSkills(tl, skills);
  }

  private linkSkills(tl: string, skills: Iterable<string>): void {
    const findSkill = this.db.prepare("SELECT skill_id FROM skills WHERE name=?");
    const insertLink = this.db.prepare("INSERT INTO timeline_skills VALUES (?,?)");
    for (const name of skills) {
      const row = findSkill.get(name) as { skill_id: number } | undefined;
      if (!row) {
        throw new Error(`unknown skill ${name}`);
      }
      insertLink.run(tl, row.skill_id);
    }
  }

  timeline(tl: string): TimelineRow | null {
    const row = this.db.prepare("SELECT * FROM timelines WHERE timeline_id=?").get(tl);
    return row ? plainRow<TimelineRow>(row) : null;
  }

  nameOf(tl: string): string | null {
    const row = this.db
      .prepare("SELECT name FROM timelines WHERE timeline_id=?")
      .get(tl) as { name: string | null } | undefined;
    return row ? row.name : null;
  }

  timelineNamed(name: string, sessionId = "default"): string | null {
    const row = this.db
      .prepare("SELECT timeline_id FROM timelines WHERE session_id=? AND name=?")
      .get(sessionId, name) as { timeline_id: string } | undefined;
    return row ? row.timeline_id : null;
  }

  /** Every graft name ever given in this session: an id is never reused within a session. */
  names(sessionId = "default"): Set<string> {
    const rows = this.db
      .prepare("SELECT name FROM timelines WHERE session_id=? AND name IS NOT NULL")
      .all(sessionId) as Array<{ name: string }>;
    return new Set(rows.map((r) => r.name));
  }

  setStatus(tl: string, status: string): void {
    this.db.prepare("UPDATE timelines SET status=? WHERE timeline_id=?").run(status, tl);
  }

  setJoin(tl: string, reason: string, trigger: number | null): void {
    this.db
      .prepare("UPDATE timelines SET join_reason=?, join_trigger=? WHERE timeline_id=?")
      .run(reason, trigger, tl);
  }

  /** Distinct ids for the n grafts of one branch call (none is committed yet). */
  nextBranchIds(n: number, sessionId = "default"): string[] {
    const row = this.db
      .prepare("SELECT count(*) AS cnt FROM timelines WHERE session_id=?")
      .get(sessionId) as { cnt: number };
    const first = row.cnt;
    const out: string[] = [];
    for (let i = 0; i < n; i++) {
      out.push(sessionId === "default" ? `c${first + i}` : `${sessionId}:c${first + i}`);
    }
    return out;
  }

  root(sessionId = "default"): string {
    const row = this.db
      .prepare(
        "SELECT timeline_id FROM timelines WHERE source_id IS NULL AND session_id=? ORDER BY created_at",
      )
      .get(sessionId) as { timeline_id: string } | undefined;
    if (!row) {
      throw new Error(`no root timeline for session ${JSON.stringify(sessionId)}`);
    }
    return row.timeline_id;
  }

  /** True if `candidate` is `ancestor` or a descendant timeline of `ancestor`. */
  isDescendantOrSelf(candidate: string, ancestor: string): boolean {
    let cur: string | null = candidate;
    const seen = new Set<string>();
    const stmt = this.db.prepare("SELECT source_id FROM timelines WHERE timeline_id=?");
    while (cur !== null && !seen.has(cur)) {
      if (cur === ancestor) {
        return true;
      }
      seen.add(cur);
      const row = stmt.get(cur) as { source_id: string | null } | undefined;
      cur = row ? row.source_id : null;
    }
    return false;
  }

  // ---------- turns & context ----------
  insertTurn(
    owner: string,
    role: TurnRole,
    kind: TurnKind,
    content: unknown,
    toolName: string | null = null,
    harness = false,
  ): number {
    const text = typeof content === "string" ? content : JSON.stringify(content);
    const res = this.db
      .prepare(
        "INSERT INTO turns(owner_timeline, role, kind, tool_name, content, tokens, ts, harness) " +
          "VALUES (?,?,?,?,?,?,?,?)",
      )
      .run(
        owner,
        role,
        kind,
        toolName,
        text,
        Math.max(1, Math.floor(text.length / 4)),
        nowSec(),
        harness ? 1 : 0,
      );
    const rid = Number(res.lastInsertRowid);
    // Index committed root text rows immediately (branches are indexed atomically on commitJoin).
    if (!harness && kind === "text" && text) {
      const tl = this.db
        .prepare("SELECT source_id FROM timelines WHERE timeline_id=?")
        .get(owner) as { source_id: string | null } | undefined;
      if (tl !== undefined && tl.source_id === null) {
        this.db
          .prepare("INSERT OR REPLACE INTO turns_fts(rowid, content) VALUES (?, ?)")
          .run(rid, text);
      }
    }
    return rid;
  }

  /** Append a pointer. Rows already pointed to are skipped (dedup by row_id). */
  append(tl: string, rowId: number): number | null {
    const existing = this.db
      .prepare("SELECT 1 FROM context WHERE timeline_id=? AND row_id=?")
      .get(tl, rowId);
    if (existing) {
      return null;
    }
    const posRow = this.db
      .prepare("SELECT coalesce(max(pos),-1)+1 AS next_pos FROM context WHERE timeline_id=?")
      .get(tl) as { next_pos: number };
    const pos = posRow.next_pos;
    this.db.prepare("INSERT INTO context VALUES (?,?,?)").run(tl, pos, rowId);
    return pos;
  }

  /** `harness=true` marks a row the harness wrote (a note); only the harness passes it. */
  addTurn(
    tl: string,
    role: TurnRole,
    kind: TurnKind,
    content: unknown,
    toolName: string | null = null,
    harness = false,
  ): number {
    const rid = this.insertTurn(tl, role, kind, content, toolName, harness);
    this.append(tl, rid);
    return rid;
  }

  turn(rowId: number): TurnRow | null {
    const r = this.db
      .prepare(`SELECT ${TURN_COLS} FROM turns WHERE row_id=?`)
      .get(rowId);
    return r ? plainRow<TurnRow>(r) : null;
  }

  /** The context view: SELECT t.* FROM context JOIN turns ... ORDER BY pos. */
  view(tl: string): ViewRow[] {
    const prefixedCols = `t.${TURN_COLS.replace(/, /g, ", t.")}`;
    return plainRows<ViewRow>(
      this.db
        .prepare(
          `SELECT c.pos, ${prefixedCols}, ${WITHDRAWN_COL} FROM context c ` +
            "JOIN turns t USING(row_id) WHERE c.timeline_id=? ORDER BY c.pos",
        )
        .all(tl),
    );
  }

  // ---------- the host's event log ----------
  /**
   * Append events at their positions, in one transaction: a position already written is
   * left as it is (a batch written twice is written once). Returns the last position written.
   */
  appendEvents(
    events: ReadonlyArray<readonly [number, Record<string, unknown>]>,
    sessionId = "default",
  ): number {
    this.db.exec("BEGIN");
    try {
      const stmt = this.db.prepare(
        "INSERT OR IGNORE INTO a2a_events(session_id, seq, task_id, body) VALUES (?,?,?,?)",
      );
      for (const [seq, event] of events) {
        const body = (event.task ?? event.statusUpdate ?? {}) as Record<string, unknown>;
        const task = ("task" in event ? body.id : body.taskId) as string | null | undefined;
        stmt.run(sessionId, seq, task ?? null, JSON.stringify(event));
      }
      this.db.exec("COMMIT");
    } catch (err) {
      this.db.exec("ROLLBACK");
      throw err;
    }
    return this.eventPosition(sessionId);
  }

  /** The last position written for this session (0: none). */
  eventPosition(sessionId = "default"): number {
    const row = this.db
      .prepare("SELECT COALESCE(MAX(seq), 0) AS pos FROM a2a_events WHERE session_id=?")
      .get(sessionId) as { pos: number };
    return row.pos;
  }

  /** The events after `cursor`, in order (of one task, if given). */
  eventsAfter(
    cursor: number,
    task: string | null = null,
    limit = 1000,
    sessionId = "default",
  ): Array<[number, Record<string, unknown>]> {
    let rows: Array<{ seq: number; body: string }>;
    if (task === null) {
      rows = this.db
        .prepare(
          "SELECT seq, body FROM a2a_events WHERE session_id = ? AND seq > ? ORDER BY seq LIMIT ?",
        )
        .all(sessionId, cursor, limit) as Array<{ seq: number; body: string }>;
    } else {
      rows = this.db
        .prepare(
          "SELECT seq, body FROM a2a_events WHERE session_id = ? AND seq > ? AND task_id = ? ORDER BY seq LIMIT ?",
        )
        .all(sessionId, cursor, task, limit) as Array<{ seq: number; body: string }>;
    }
    return rows.map((r) => [r.seq, JSON.parse(r.body) as Record<string, unknown>]);
  }

  /** Every event of one task, in order (up to a position, if given). */
  taskEvents(
    task: string,
    upto: number | null = null,
    sessionId = "default",
  ): Array<[number, Record<string, unknown>]> {
    const rows =
      upto === null
        ? (this.db
            .prepare(
              "SELECT seq, body FROM a2a_events WHERE session_id = ? AND task_id = ? ORDER BY seq",
            )
            .all(sessionId, task) as Array<{ seq: number; body: string }>)
        : (this.db
            .prepare(
              "SELECT seq, body FROM a2a_events WHERE session_id = ? AND task_id = ? AND seq <= ? ORDER BY seq",
            )
            .all(sessionId, task, upto) as Array<{ seq: number; body: string }>);
    return rows.map((r) => [r.seq, JSON.parse(r.body) as Record<string, unknown>]);
  }

  /** Every task in the session's log, most recently updated first: [taskId, lastSeq, state]. */
  taskIndex(sessionId = "default"): Array<[string, number, string]> {
    const rows = this.db
      .prepare(
        "SELECT e.task_id, e.seq, e.body FROM a2a_events e " +
          "JOIN (SELECT task_id, MAX(seq) AS last FROM a2a_events " +
          "      WHERE session_id = ? AND task_id IS NOT NULL GROUP BY task_id) m " +
          "  ON e.task_id = m.task_id AND e.seq = m.last " +
          "WHERE e.session_id = ? " +
          "ORDER BY e.seq DESC",
      )
      .all(sessionId, sessionId) as Array<{ task_id: string; seq: number; body: string }>;
    return rows.map((r) => {
      const event = JSON.parse(r.body) as {
        task?: { status: { state: string } };
        statusUpdate?: { status: { state: string } };
      };
      const payload = event.task ?? event.statusUpdate;
      return [r.task_id, r.seq, payload!.status.state];
    });
  }

  /** The conversation this session's log is of (null: no event yet). */
  contextId(sessionId = "default"): string | null {
    const row = this.db
      .prepare("SELECT body FROM a2a_events WHERE session_id = ? ORDER BY seq LIMIT 1")
      .get(sessionId) as { body: string } | undefined;
    if (!row) {
      return null;
    }
    const event = JSON.parse(row.body) as {
      task?: { contextId: string };
      statusUpdate?: { contextId: string };
      message?: { contextId: string };
    };
    const body = event.task ?? event.statusUpdate ?? event.message;
    return body ? body.contextId : null;
  }

  /** Every task in the session's log, in the order they were made. */
  taskIds(sessionId = "default"): string[] {
    const rows = this.db
      .prepare(
        "SELECT task_id FROM a2a_events WHERE session_id = ? AND task_id IS NOT NULL " +
          "GROUP BY task_id ORDER BY MIN(seq)",
      )
      .all(sessionId) as Array<{ task_id: string }>;
    return rows.map((r) => r.task_id);
  }

  /**
   * Mark user messages whose callers withdrew them, in the views of `timelines` (append-only,
   * one transaction; marking twice is a no-op).
   */
  markWithdrawn(timelines: readonly string[], rows: readonly number[]): void {
    this.db.exec("BEGIN");
    try {
      const insertStmt = this.db.prepare("INSERT OR IGNORE INTO withdrawals VALUES (?,?,?)");
      const ts = nowSec();
      for (const tl of timelines) {
        for (const r of rows) {
          insertStmt.run(tl, r, ts);
        }
      }
      if (rows.length > 0) {
        const delStmt = this.db.prepare("DELETE FROM turns_fts WHERE rowid=?");
        for (const r of rows) {
          delStmt.run(r);
        }
      }
      this.db.exec("COMMIT");
    } catch (err) {
      this.db.exec("ROLLBACK");
      throw err;
    }
  }

  /**
   * Record an extractive compaction of tl: its working view becomes exactly viewRowIds
   * (ordered pointers to rows already in tl's context), followed by turns appended later.
   * The full view and the timeline are unchanged.
   */
  markCompaction(tl: string, viewRowIds: readonly number[]): number {
    const have = this.pointed(tl);
    const missing = viewRowIds.filter((r) => !have.has(r));
    if (missing.length > 0) {
      throw new Error(`rows [${missing.join(", ")}] are not in ${tl}'s context`);
    }
    const afterRow = this.db
      .prepare("SELECT coalesce(max(pos), -1) AS max_pos FROM context WHERE timeline_id=?")
      .get(tl) as { max_pos: number };
    const res = this.db
      .prepare(
        "INSERT INTO compactions(timeline_id, view_row_ids, after_pos, ts) VALUES (?,?,?,?)",
      )
      .run(tl, JSON.stringify([...viewRowIds]), afterRow.max_pos, nowSec());
    return Number(res.lastInsertRowid);
  }

  /**
   * A compressed message: a new text row owned by tl (rendered as a normal turn in its role)
   * recording the window begin..end of tl's working view that it condenses.
   */
  addCompressedTurn(
    tl: string,
    role: TurnRole,
    text: string,
    beginRowId: number,
    endRowId: number,
  ): number {
    const rid = this.addTurn(tl, role, "text", text);
    this.db
      .prepare("INSERT INTO compressions VALUES (?,?,?,?)")
      .run(rid, tl, beginRowId, endRowId);
    return rid;
  }

  compressionWindow(rowId: number): [number, number] | null {
    const r = this.db
      .prepare("SELECT begin_row_id, end_row_id FROM compressions WHERE row_id=?")
      .get(rowId) as { begin_row_id: number; end_row_id: number } | undefined;
    return r ? [r.begin_row_id, r.end_row_id] : null;
  }

  /**
   * The context as it would be sent to the model (spec: Default join, Compaction): the full
   * view, or the latest compaction's pointer selection followed by the turns appended after
   * it. Without a compaction this is the full view.
   */
  workingView(tl: string): ViewRow[] {
    const rows = this.view(tl);
    const mark = this.db
      .prepare(
        "SELECT view_row_ids, after_pos FROM compactions WHERE timeline_id=? " +
          "ORDER BY compaction_id DESC LIMIT 1",
      )
      .get(tl) as { view_row_ids: string; after_pos: number } | undefined;
    if (!mark) {
      return rows;
    }
    const byId = new Map<number, ViewRow>();
    for (const r of rows) {
      byId.set(r.row_id, r);
    }
    const keptIds = JSON.parse(mark.view_row_ids) as number[];
    const kept: ViewRow[] = [];
    for (const rid of keptIds) {
      const found = byId.get(rid);
      if (found) {
        kept.push(found);
      }
    }
    const trailing = rows.filter((r) => r.pos > mark.after_pos);
    return [...kept, ...trailing];
  }

  pointed(tl: string): Set<number> {
    const rows = this.db
      .prepare("SELECT row_id FROM context WHERE timeline_id=?")
      .all(tl) as Array<{ row_id: number }>;
    return new Set(rows.map((r) => r.row_id));
  }

  // ---------- transactions ----------
  beginTx(tl: string, kind: "branch" | "join", target: string | null = null): number {
    const res = this.db
      .prepare("INSERT INTO transactions(timeline_id, kind, status, target) VALUES (?,?,?,?)")
      .run(tl, kind, "open", target);
    return Number(res.lastInsertRowid);
  }

  /** The transactions of tl of this kind that are still open, oldest first. */
  openTxs(tl: string, kind: "branch" | "join"): number[] {
    const rows = this.db
      .prepare(
        "SELECT tx_id FROM transactions WHERE timeline_id=? AND kind=? AND status='open' ORDER BY tx_id",
      )
      .all(tl, kind) as Array<{ tx_id: number }>;
    return rows.map((r) => r.tx_id);
  }

  txStatus(txId: number): string {
    const row = this.db
      .prepare("SELECT status FROM transactions WHERE tx_id=?")
      .get(txId) as { status: string } | undefined;
    if (!row) {
      throw new Error(`unknown tx_id ${txId}`);
    }
    return row.status;
  }

  /**
   * 'committed' or 'rolled_back' if child's join has been written to its source (the
   * outcome of its audit record), else null. A join attempt that failed and wrote nothing is
   * recorded as 'failed' and does not count.
   */
  joinOutcome(child: string): string | null {
    const row = this.db
      .prepare(
        "SELECT status FROM transactions WHERE kind='join' AND target=? AND status IN " +
          "('committed','rolled_back') ORDER BY tx_id DESC LIMIT 1",
      )
      .get(child) as { status: string } | undefined;
    return row ? row.status : null;
  }

  endTx(txId: number, status: string, committedSql: string | null, scratch: unknown): void {
    this.db
      .prepare("UPDATE transactions SET status=?, committed_sql=?, scratch=? WHERE tx_id=?")
      .run(status, committedSql, safeJson(scratch ?? null), txId);
  }

  /**
   * One SQL transaction for the whole branch call: every graft's timelines row, seed and
   * branch-turn pointers, fork result row and timeline_skills links, and the `committed` outcome
   * of its audit records (`audits`: [txId, committedSql, scratch]), or none of it.
   */
  commitBranch(
    source: string,
    grafts: readonly Graft[],
    audits: ReadonlyArray<readonly [number, string, unknown]> = [],
  ): void {
    this.db.exec("BEGIN");
    try {
      for (const g of grafts) {
        const focus = g.focus ?? true;
        this.createTimeline(
          g.child,
          source,
          g.skills,
          focus ? "active" : "background",
          g.name ?? null,
        );
        for (const rid of [...g.seed, ...(g.turn ?? [])]) {
          this.append(g.child, rid);
        }
        if (g.result !== undefined && g.result !== null) {
          this.addTurn(g.child, "user", "tool_result", g.result, GRAFT_TOOL_FORK, true);
        }
      }
      for (const [tx, sql, scratch] of audits) {
        this.endTx(tx, "committed", sql, scratch);
      }
      this.db.exec("COMMIT");
      getMetrics().dbTxCount.add(1, sanitizeAttributes({ "graft.outcome": "ok" }));
    } catch (err) {
      this.db.exec("ROLLBACK");
      getMetrics().dbTxCount.add(1, sanitizeAttributes({ "graft.outcome": "error" }));
      throw err;
    }
  }

  /**
   * One join, one SQL transaction: the branch's close-out (`closing`), the harness's implicit
   * merge call and its result (`implicit`), remembered pointers (`rows`) + merge pointer +
   * source's merge result (`result`) OR a skipped-join note (`note`), optional trigger pointer,
   * audit record update, and atomic FTS5 indexing of the merged branch's non-harness,
   * non-withdrawn text and tool_result rows.
   */
  commitJoin(
    source: string,
    child: string,
    rows: readonly number[],
    options: CommitJoinOptions,
  ): number {
    const {
      implicit,
      result,
      note,
      trigger,
      tx,
      status,
      committedSql,
      scratch,
      closing = [],
    } = options;
    let merge = options.merge;

    if (
      (note === null) === (result === null) ||
      (result !== null && merge === null && implicit === null)
    ) {
      throw new Error(
        "a join appends a note, or a merge result with a merge call (its own or the harness's)",
      );
    }

    this.db.exec("BEGIN");
    try {
      for (const [tl, toolName, block] of closing) {
        this.addTurn(tl, "user", "tool_result", block, toolName);
      }
      if (implicit !== null) {
        const written = this.addTurn(
          child,
          "assistant",
          "tool_use",
          implicit.use,
          GRAFT_TOOL_MERGE,
          true,
        );
        this.addTurn(child, "user", "tool_result", implicit.result, GRAFT_TOOL_MERGE, true);
        if (merge === null) {
          merge = written;
        }
      }
      let rec: number;
      if (note !== null) {
        rec = this.addTurn(source, "user", "text", note, null, true);
      } else {
        for (const rid of [...rows, merge!]) {
          this.append(source, rid);
        }
        rec = this.addTurn(source, "user", "tool_result", result, GRAFT_TOOL_MERGE, true);
      }
      if (trigger !== null) {
        this.append(source, trigger);
      }
      this.endTx(tx, status, committedSql, scratch);

      // Index the merged branch's non-harness, non-withdrawn text and tool_result rows
      // atomically with the join commit (never unmerged running branches, never search echoes).
      if (status === "committed") {
        const toIndex = this.db
          .prepare(
            "SELECT row_id, kind, content FROM turns " +
              "WHERE owner_timeline=? AND harness=0 AND kind IN ('text', 'tool_result') " +
              "AND (tool_name IS NULL OR tool_name NOT IN ('search', 'graft_search')) " +
              "AND NOT EXISTS (SELECT 1 FROM withdrawals w WHERE w.row_id = turns.row_id)",
          )
          .all(child) as Array<{ row_id: number; kind: string; content: string }>;
        const ftsStmt = this.db.prepare(
          "INSERT OR REPLACE INTO turns_fts(rowid, content) VALUES (?, ?)",
        );
        for (const r of toIndex) {
          const txt = ftsText(r.kind, r.content);
          if (txt) {
            ftsStmt.run(r.row_id, txt);
          }
        }
      }
      this.db.exec("COMMIT");
      getMetrics().dbTxCount.add(1, sanitizeAttributes({ "graft.outcome": "ok" }));
      return rec;
    } catch (err) {
      this.db.exec("ROLLBACK");
      getMetrics().dbTxCount.add(1, sanitizeAttributes({ "graft.outcome": "error" }));
      throw err;
    }
  }

  /**
   * Full-text search (SQLite FTS5) over committed history: main's text rows plus merged
   * branches' text and tool_result rows, minus withdrawn, harness, and `excludeRows`
   * (the caller's already-visible working view). Never returns unmerged/running branches.
   *
   * `scope`: 'project' (default) searches across all sessions in this store; 'session'
   * restricts results to `sessionId`.
   */
  search(query: string, options: SearchOptions = {}): SearchHit[] {
    const scope = options.scope ?? "project";
    if (scope !== "project" && scope !== "session") {
      throw new Error(`search scope must be 'project' or 'session', got ${JSON.stringify(scope)}`);
    }
    const q = ftsQuery(query, false);
    if (!q) {
      return [];
    }
    const limit = Math.max(1, Math.min(Math.trunc(options.limit ?? 5), 10));
    const excluded = Array.from(
      new Set(Array.from(options.excludeRows ?? [], (r) => Math.trunc(r))),
    ).sort((a, b) => a - b);
    const exclSql =
      excluded.length > 0 ? ` AND t.row_id NOT IN (${excluded.map(() => "?").join(",")})` : "";
    const sessionId = options.sessionId ?? null;
    const rootFilter = scope === "session" && sessionId !== null ? " AND session_id = ?" : "";
    const rootParams: SQLInputValue[] = rootFilter ? [sessionId] : [];

    const sql =
      "WITH RECURSIVE committed_tls(timeline_id) AS (" +
      `  SELECT timeline_id FROM timelines WHERE source_id IS NULL${rootFilter} ` +
      "  UNION ALL " +
      "  SELECT t.timeline_id FROM timelines t " +
      "  JOIN committed_tls ct ON t.source_id = ct.timeline_id " +
      "  WHERE t.status = 'joined' " +
      "     OR EXISTS(SELECT 1 FROM transactions tx WHERE tx.kind = 'join' " +
      "               AND tx.target = t.timeline_id AND tx.status = 'committed')" +
      ") " +
      "SELECT t.row_id, t.owner_timeline, tl.source_id, tl.session_id, tl.name AS branch_name, " +
      "       t.role, t.kind, t.tool_name, t.ts, " +
      "       snippet(turns_fts, 0, '', '', '...', 64) AS snippet, " +
      "       bm25(turns_fts) AS rank " +
      "FROM turns_fts " +
      "JOIN turns t ON t.row_id = turns_fts.rowid " +
      "JOIN timelines tl ON tl.timeline_id = t.owner_timeline " +
      "JOIN committed_tls ct ON ct.timeline_id = t.owner_timeline " +
      "WHERE turns_fts MATCH ? " +
      "  AND t.harness = 0 " +
      "  AND t.kind IN ('text', 'tool_result') " +
      "  AND (t.tool_name IS NULL OR t.tool_name NOT IN ('search', 'graft_search')) " +
      "  AND NOT EXISTS(SELECT 1 FROM withdrawals w WHERE w.row_id = t.row_id)" +
      `${exclSql} ` +
      "ORDER BY rank, t.row_id DESC " +
      "LIMIT ?";

    const stmt = this.db.prepare(sql);
    const run = (expr: string): SearchHit[] =>
      plainRows<SearchHit>(stmt.all(...rootParams, expr, ...excluded, limit));

    let hits: SearchHit[];
    try {
      hits = run(q);
    } catch {
      hits = [];
    }
    const tokenCount = query
      .trim()
      .split(/\s+/)
      .filter((t) => t.length > 0).length;
    if (hits.length === 0 && tokenCount > 1) {
      const qOr = ftsQuery(query, true);
      try {
        hits = run(qOr);
      } catch {
        hits = [];
      }
    }
    getMetrics().searchCount.add(1, sanitizeAttributes({ "graft.outcome": "ok" }));
    return hits;
  }

  dump(sessionId: string | null = null): string {
    const out: string[] = [];
    const tls =
      sessionId === null
        ? plainRows<TimelineRow>(
            this.db.prepare("SELECT * FROM timelines ORDER BY created_at").all(),
          )
        : plainRows<TimelineRow>(
            this.db
              .prepare("SELECT * FROM timelines WHERE session_id=? ORDER BY created_at")
              .all(sessionId),
          );
    const tlIds = new Set(tls.map((t) => t.timeline_id));
    for (const t of tls) {
      const skills = this.skillsFor(t.timeline_id)
        .map((s) => s.name)
        .join(",");
      const sessTag = t.session_id !== "default" ? ` session=${t.session_id}` : "";
      out.push(
        `== timeline ${t.timeline_id}${sessTag} source=${t.source_id} status=${t.status} ` +
          `skills=[${skills}] join_reason=${t.join_reason} trigger=${t.join_trigger}`,
      );
      for (const r of this.view(t.timeline_id)) {
        const body = r.content.replace(/\n/g, " ");
        out.push(
          `  pos=${String(r.pos).padEnd(3)} row=${String(r.row_id).padEnd(4)} ` +
            `owner=${r.owner_timeline.padEnd(4)} ${r.role.padEnd(9)} ${r.kind.padEnd(11)} ` +
            `${(r.tool_name ?? "").padEnd(16)} ${body.slice(0, 110)}`,
        );
      }
    }
    const txs = plainRows<{
      tx_id: number;
      timeline_id: string;
      kind: string;
      status: string;
      target: string | null;
      committed_sql: string | null;
    }>(
      this.db
        .prepare("SELECT tx_id, timeline_id, kind, status, target, committed_sql FROM transactions")
        .all(),
    );
    for (const x of txs) {
      if (sessionId !== null && !tlIds.has(x.timeline_id)) {
        continue;
      }
      out.push(
        `-- tx ${x.tx_id} ${x.kind} on ${x.timeline_id} target=${x.target} ` +
          `status=${x.status} committed=${x.committed_sql}`,
      );
    }
    return out.join("\n");
  }
}

// ---------------------------------------------------------------- rendering
export function rowBlock(r: RenderableRow, tagIds = false): ContentBlock {
  const kind = r.kind;
  if (kind === "text") {
    if (r.withdrawn) {
      return { type: "text", text: WITHDRAWN_NOTE + r.content, harness: true };
    }
    if (r.harness) {
      return { type: "text", text: r.content, harness: true };
    }
    // Never inject [#id] into assistant message text: autoregressive models mimic prior
    // assistant prefixes and echo [#N] in replies. User text rows carry [#id], and preceding
    // assistant text row ids are carried in a user-side harness block by render().
    const text =
      tagIds && r.row_id !== undefined && r.row_id !== null && r.role === "user"
        ? `[#${r.row_id}] ${r.content}`
        : r.content;
    return { type: "text", text };
  }
  const data = JSON.parse(r.content) as Record<string, unknown>;
  if (kind === "tool_use") {
    return {
      type: "tool_use",
      id: data.id as string,
      name: r.tool_name ?? "",
      input: (data.input ?? {}) as Record<string, unknown>,
    };
  }
  if (kind === "tool_result") {
    return {
      type: "tool_result",
      tool_use_id: data.tool_use_id as string,
      content: data.content,
      is_error: Boolean(data.is_error),
    };
  }
  return { type: "thinking", ...data };
}

/**
 * Neutral messages `[{role, content:[blocks]}]`: consecutive same-role rows merge.
 * `tagIds=true` prefixes each non-harness user text row with its immutable `[#<row_id>]`
 * pointer and carries preceding non-harness assistant text row ids in a user-side harness block
 * (used on main so `fork` can pass integer row ids on the first try without injecting `[#id]`
 * into assistant turns or breaking prefix cache).
 */
export function render(rows: readonly RenderableRow[], tagIds = false): NeutralMessage[] {
  const msgs: NeutralMessage[] = [];
  const pendingAssistantIds: number[] = [];
  for (const r of rows) {
    const block = rowBlock(r, tagIds);
    const extra: ContentBlock[] = [];
    if (tagIds) {
      if (
        r.role === "assistant" &&
        r.kind === "text" &&
        !r.harness &&
        !r.withdrawn &&
        r.row_id !== undefined &&
        r.row_id !== null
      ) {
        pendingAssistantIds.push(r.row_id);
      } else if (r.role === "user" && r.kind === "text" && pendingAssistantIds.length > 0) {
        const note =
          pendingAssistantIds.length === 1
            ? `(harness note: previous assistant message id: #${pendingAssistantIds[0]})`
            : `(harness note: previous assistant message ids: ${pendingAssistantIds.map((rid) => `#${rid}`).join(", ")})`;
        extra.push({ type: "text", text: note, harness: true });
        pendingAssistantIds.length = 0;
      }
    }
    const blocks = extra.length > 0 ? [...extra, block] : [block];
    if (msgs.length > 0 && msgs[msgs.length - 1].role === r.role) {
      msgs[msgs.length - 1].content.push(...blocks);
    } else {
      msgs.push({ role: r.role, content: blocks });
    }
  }
  return msgs;
}

// ---------------------------------------------------------------- validation
const EXPECTED_ROLE: Partial<Record<TurnKind, TurnRole>> = {
  tool_use: "assistant",
  thinking: "assistant",
  tool_result: "user",
};

/** Validate a (pending) context view. Returns violations; empty means valid. */
export function validate(
  rows: readonly RenderableRow[],
  viewer: string,
  trigger: number | null = null,
  requireUserEnd = true,
): string[] {
  const v: string[] = [];
  if (rows.length === 0) {
    return ["view is empty"];
  }
  const seen = new Set<number>();
  for (const r of rows) {
    const rid = r.row_id;
    if (rid !== undefined && rid !== null) {
      if (seen.has(rid)) {
        v.push(`row ${rid} appears twice`);
      }
      seen.add(rid);
    }
    const expect = EXPECTED_ROLE[r.kind];
    if (expect && r.role !== expect) {
      v.push(`row ${rid}: ${r.kind} must have role ${expect}`);
    }
    if (r.kind === "thinking" && r.owner_timeline !== viewer) {
      v.push(
        `row ${rid}: thinking block owned by ${r.owner_timeline} is bound to its ` +
          `own conversation; exclude it from ${viewer}'s view`,
      );
    }
  }

  // Group into messages (consecutive same role)
  const groups: RenderableRow[][] = [];
  for (const r of rows) {
    if (groups.length > 0 && groups[groups.length - 1][0].role === r.role) {
      groups[groups.length - 1].push(r);
    } else {
      groups.push([r]);
    }
  }

  for (let i = 0; i < groups.length; i++) {
    const g = groups[i];
    if (g[0].role === "assistant") {
      if (!g.some((r) => r.kind === "text" || r.kind === "tool_use")) {
        const ids = g.map((r) => r.row_id ?? null);
        v.push(`assistant message at rows [${ids.join(", ")}] has no text or tool_use`);
      }
      const uses = new Map<string, number | null | undefined>();
      for (const r of g) {
        if (r.kind === "tool_use") {
          const parsed = JSON.parse(r.content) as { id: string };
          uses.set(parsed.id, r.row_id);
        }
      }
      const nxt = i + 1 < groups.length ? groups[i + 1] : [];
      const results = new Set<string>();
      for (const r of nxt) {
        if (r.kind === "tool_result") {
          const parsed = JSON.parse(r.content) as { tool_use_id: string };
          results.add(parsed.tool_use_id);
        }
      }
      for (const [uid, rid] of uses.entries()) {
        if (!results.has(uid)) {
          v.push(`tool_use row ${rid} (${uid}) has no tool_result in the next user turn`);
        }
      }
    } else {
      const prev = i > 0 ? groups[i - 1] : [];
      const prevUses = new Set<string>();
      for (const r of prev) {
        if (r.kind === "tool_use") {
          const parsed = JSON.parse(r.content) as { id: string };
          prevUses.add(parsed.id);
        }
      }
      let textSeen = false;
      for (const r of g) {
        if (r.kind === "text") {
          textSeen = true;
        } else if (r.kind === "tool_result") {
          const parsed = JSON.parse(r.content) as { tool_use_id: string };
          const uid = parsed.tool_use_id;
          if (!prevUses.has(uid)) {
            v.push(
              `tool_result row ${r.row_id} (${uid}) has no tool_use in the preceding assistant turn`,
            );
          }
          if (textSeen) {
            v.push(`tool_result row ${r.row_id} must come before text in its user turn`);
          }
        }
      }
    }
  }

  const last = rows[rows.length - 1];
  if (requireUserEnd && last.role !== "user") {
    v.push(
      `view must end on a user turn to be continuable (last row ${last.row_id} is assistant)`,
    );
  }
  if (trigger !== null) {
    const userText = rows.filter((r) => r.role === "user" && r.kind === "text");
    if (
      userText.length === 0 ||
      userText[userText.length - 1].row_id !== trigger ||
      last.row_id !== trigger
    ) {
      v.push(`trigger row ${trigger} must be the last row (the last user turn)`);
    }
  }
  return v;
}
