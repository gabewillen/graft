/**
 * The machines' host (`src/machine/`): internal. The public host interface is `GraftAgent`.
 *
 * Faithful TypeScript port of `graft/harness.py`, wired to `Machines` (`@stateforward/hsm.ts`),
 * `Store` (`node:sqlite`), `Provider` (`PiModelProvider` / `FakeProvider`), and OTEL telemetry.
 */

import * as crypto from "node:crypto";
import * as callsites from "./callsites.js";
import * as compaction from "./compaction.js";
import {
  render,
  validate,
  type ContentBlock,
  type Graft,
  type NeutralMessage,
  type RenderableRow,
  type Store,
  type TurnRole,
} from "./db.js";
import {
  Branch,
  CANCELLED,
  Cancel,
  CancelCall,
  CancelledError,
  MAX_JOIN_ATTEMPTS,
  Machines,
  ToolCall,
  Unwritten,
  described,
  makeMode,
  makeQueuedJoin,
  makeRunOutcome,
  type BranchResult,
  type CancelResult,
  type Deferred,
  type Host as MachineHost,
  type Prepared,
  type QueuedJoin,
  type RunOutcome,
  type Timeline,
  type TimelineRole,
  type ToolUseLike,
} from "./machine/index.js";
import {
  prefixNonce,
  windowTokensFor,
  type CallStats,
  type Provider,
} from "./providers.js";
import {
  BASE_SYSTEM,
  BRANCH_ID_PATTERN,
  BUILTIN,
  COEXIST_BACKGROUND_INSTRUCTIONS,
  COEXIST_BRANCH_INSTRUCTIONS,
  COEXIST_JOIN_INSTRUCTIONS,
  MAX_MESSAGES,
  MIN_BRANCH_SKILLS_TO_FORK,
  FORK_REASON_CHARS,
  REASON_CHARS,
  SUB_BRANCH_INSTRUCTIONS,
  SUB_DETACHED_BRANCH_INSTRUCTIONS,
  coexistForkTool,
  skillInstructions,
  skillListing,
} from "./skills.js";
import {
  getMetrics,
  sanitizeAttributes,
  withSpan,
  withSpanSync,
  type CompactionMode,
  type JoinReason,
  type TimelineKind,
} from "./telemetry.js";
import {
  CallToolResult,
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_MERGE,
  GRAFT_TOOL_SEARCH,
  GRAFT_TOOL_STOP,
  byName,
  createToolContext,
  invokeTool,
  type GraftTool,
  type ToolDefinition,
} from "./tools.js";

// Seconds one model call may take before it is abandoned as a mechanical failure.
export const MODEL_CALL_TIMEOUT = 300.0;
// A join must leave the source's working view under this fraction of the model window.
export const JOIN_WINDOW_FRACTION = 0.85;
// What a branch id (a graft's name, as the model knows it) looks like.
export const GRAFT_ID = new RegExp(`^(?:${BRANCH_ID_PATTERN.replace(/^\^|\$$/g, "")})$`);
export const MAX_NAME_DRAWS = 16;
export const MAIN = "main";

export const ERROR_CHARS = 200;
export const ECHO_CHARS = 24;
export const INDEX_CHARS = 100;
export const INDEX_ROWS = 40;
export const MAX_PROBLEMS = 12;

export const MERGED = "merged";

export const NOT_A_DRAWN_ID = "the id source returned {got}, which is not a branch id";
export const NO_FREE_ID = "no free branch id after {draws} draws";
export const WITHDRAWN_SEED =
  "row {row} is a message the user withdrew; it is not a request and cannot be seeded";

export const SKIPPED_NOTE =
  "(harness note: your branch {name} merged, but its messages were skipped (they would not " +
  "make a valid conversation here); they stay in that branch's frozen timeline. {running})";

const BUILTIN_SET: ReadonlySet<string> = new Set(BUILTIN);

/** Default branch id generator: 6 random lowercase hex characters per draw. */
export function newNames(rng?: () => number): () => string {
  if (rng) {
    return () => {
      const val = Math.floor(rng() * 0x1000000) & 0xffffff;
      return val.toString(16).padStart(6, "0");
    };
  }
  return () => crypto.randomBytes(3).toString("hex");
}

/** Marker wrapper for a tool call the harness did not execute. */
export class NotRun {
  readonly text: string;
  constructor(text: string) {
    this.text = text;
  }
  toString(): string {
    return this.text;
  }
  valueOf(): string {
    return this.text;
  }
}

/** Marker wrapper for a tool call the harness executed. */
export class Ran {
  readonly text: string;
  constructor(text: string) {
    this.text = text;
  }
  toString(): string {
    return this.text;
  }
  valueOf(): string {
    return this.text;
  }
}

export const NOT_RUN_INTERRUPTED = new NotRun("not executed: the turn was interrupted");
export const NOT_RUN_JOINING = new NotRun("not executed: this branch is merging");
export const NOT_RUN_BESIDE_BRANCH = new NotRun(`not executed: call ${GRAFT_TOOL_FORK} on its own`);
export const SKIPPED_STEERED = new NotRun("skipped: steered by user");
/** How much of a branch's error its merge result quotes. */
export const FAILURE_CHARS = 600;
export const LONE_DETACHED =
  "a single branch goes in `current`, not `detached`: use `detached` only when one call starts two or more branches";

export const CANCELLED_WHILE_RUNNING = new Ran(
  "stopped while running: it may have acted, or may still act",
);
export const CANCELLED_BY_THE_TOOL = new Ran("interrupted by the tool: it may have acted");
export const FAILED_AFTER_INVOKED = new Ran("failed after it was invoked: it may have acted");

const NOT_RUN_SENTINELS: ReadonlySet<string> = new Set([
  NOT_RUN_INTERRUPTED.text,
  NOT_RUN_JOINING.text,
  NOT_RUN_BESIDE_BRANCH.text,
  SKIPPED_STEERED.text,
]);

const RAN_SENTINELS: ReadonlySet<string> = new Set([
  CANCELLED_WHILE_RUNNING.text,
  CANCELLED_BY_THE_TOOL.text,
  FAILED_AFTER_INVOKED.text,
]);

export interface ToolResultRecord {
  use: ToolUseLike;
  content: string | NotRun | Ran;
  isError: boolean;
  mark?: "ran" | "not_run";
}

export class ModelCallTimeout extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelCallTimeout";
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export function isCandidate(row: Pick<RenderableRow, "kind" | "harness" | "withdrawn">): boolean {
  return row.kind === "text" && !row.harness && !row.withdrawn;
}

export function mergeInputProblem(args: unknown): string | null {
  if (args !== null && typeof args === "object" && !Array.isArray(args)) {
    const obj = args as Record<string, unknown>;
    const keys = Object.keys(obj);
    if (
      keys.every((k) => k === "reason") &&
      (!Object.prototype.hasOwnProperty.call(obj, "reason") ||
        (typeof obj.reason === "string" && obj.reason.length <= REASON_CHARS))
    ) {
      return null;
    }
  }
  return (
    `merged without your reason: ${GRAFT_TOOL_MERGE} takes only an optional \`reason\`, a string of at most ` +
    `${REASON_CHARS} characters`
  );
}

export interface MergeResultOptions {
  name: string;
  reason: string;
  focus: boolean;
  ran: string[];
  dropped: string | null;
  running: string;
  empty?: boolean;
  error?: string | null;
}

export function mergeResult(opts: MergeResultOptions): string {
  const { name, reason, focus, ran, dropped, running, empty = false, error = null } = opts;
  const above = empty ? "" : " above";
  let head: string;
  if (reason === CANCELLED) {
    head =
      `${name} was stopped before it finished. Before it was stopped you had run there: ` +
      `${ran.length > 0 ? ran.join(", ") : "no tools"}. Nothing you did there outside this conversation was ` +
      "undone; a tool that returned an error may still have acted before it failed. Tell the user it " +
      "was stopped and what you had already done there.";
  } else if (reason === "failed") {
    head =
      `${name} merged after it failed` +
      (error ? ` (${error})` : "") +
      (empty ? "." : ": what you did there before it failed is in the messages above.") +
      " Tell the user, in your own words, what happened.";
  } else if (reason === "out_of_scope") {
    head =
      `${name} merged without answering the user's last message: that message is yours to ` +
      `answer now (answer it here, or call \`${GRAFT_TOOL_FORK}\` for it).`;
  } else if (focus) {
    head =
      `${name} merged. Its replies${above} already reached the user: do not repeat them. If it asked the ` +
      "user something, say nothing now: the answer will come to you, and your still-running branches " +
      "go on meanwhile (never stop them for this).";
  } else if (empty && dropped) {
    head = `${name} merged.`;
  } else if (empty) {
    head = `${name} merged; it brings back no messages you do not already have.`;
  } else {
    head =
      `${name} merged. What you did there is in the messages above, and the user has not seen ` +
      "it: tell the user, in your own words and in the first person, what you did there.";
  }
  const tail =
    "Do not describe still-running work as finished. Go on with what the user asked for that is " +
    `still to do (call \`${GRAFT_TOOL_FORK}\` for it), unless a still-running branch of yours is already doing it; if ` +
    "nothing is left to do or say, end your turn without saying anything.";
  return [head, dropped, running, tail].filter(Boolean).join(" ");
}

export interface ForkResultOptions {
  name: string;
  focus: boolean;
  skills: string[];
  reason: string | null;
  parentName?: string | null;
}

export function forkResult(opts: ForkResultOptions): string {
  const target = opts.parentName || MAIN;
  const where = opts.focus
    ? `current: you are talking with the user, and when this turn ends you merge back into ${target}`
    : "detached: nothing you write here reaches the user, and your final reply is " +
      "what you will remember of this work";
  const holding =
    opts.skills.length > 0
      ? `holding: ${opts.skills.join(", ")}`
      : "holding the workspace tools";
  const part = opts.reason
    ? `Your part: the reason you wrote for ${opts.name} above.`
    : opts.skills.length > 0
      ? "Your part: what the messages above ask for that your skills cover."
      : "Your part: what the messages above ask for.";
  return `You are now on branch ${opts.name} (${where}), ${holding}. ${part}`;
}

export function allowedForkSkills(
  store: Store,
  source: string,
  catalogSkills?: ReadonlySet<string> | null,
): string[] {
  const tl = store.timeline(source);
  let skills: string[];
  if (tl === null || tl.source_id === null) {
    skills = store.topLevelSkills(BUILTIN);
  } else {
    const linked = store.skillsFor(source).map((s) => s.name);
    const linkedSet = new Set(linked);
    const caps = linked.filter((n) => !BUILTIN_SET.has(n) && n !== "search");
    const exclude = new Set([...linkedSet, ...BUILTIN]);
    const children = store.childrenOf(caps, exclude);
    if (linkedSet.has("search") && !children.includes("search")) {
      children.push("search");
    }
    skills = children;
  }
  if (catalogSkills !== undefined && catalogSkills !== null) {
    return skills.filter((s) => catalogSkills.has(s));
  }
  return skills;
}

export interface CheckSkillLinkOptions {
  allowEmptySkills?: boolean;
  catalogSkills?: ReadonlySet<string> | null;
}

export function checkSkillLink(
  store: Store,
  source: string,
  skills: readonly string[],
  options?: CheckSkillLinkOptions,
): string[] {
  const v: string[] = [];
  const allowEmptySkills = options?.allowEmptySkills ?? false;
  const catalogSkills = options?.catalogSkills ?? null;
  const known = new Set(store.skillNames());
  const allowed = new Set(allowedForkSkills(store, source, catalogSkills));
  const tl = store.timeline(source);
  const isRoot = tl === null || tl.source_id === null;
  if (skills.length === 0 && !allowEmptySkills) {
    v.push("select at least one skill");
  }
  for (const s of skills) {
    if (s === "merge" || s === "detached") {
      v.push(
        `'${s}' is linked by the harness (merge to a current branch, detached to a detached branch); do not select it`,
      );
    } else if (s === "fork") {
      v.push(
        "'fork' cannot be held by a branch directly (the harness links it when a branch holds child skills)",
      );
    } else if (!known.has(s) || (catalogSkills !== null && !catalogSkills.has(s))) {
      v.push(`unknown skill ${echo(s)}`);
    } else if (!allowed.has(s)) {
      if (isRoot) {
        const parent = store.parentOf(s);
        v.push(`skill ${echo(s)} is nested under ${JSON.stringify(parent)}; fork ${JSON.stringify(parent)} first`);
      } else {
        v.push(`skill ${echo(s)} is not in this branch's child skill catalog`);
      }
    }
  }
  return v;
}

export interface BranchEntry {
  label: string;
  raw: Record<string, unknown>;
  name: string | null;
  skills: string[];
  focus: boolean;
  messages: number[];
  reason: string | null;
  wake: boolean;
  steps: number | null;
}

export type ForkEntry = BranchEntry;

const ENTRY_FIELDS: ReadonlySet<string> = new Set(["id", "skills", "messages", "reason", "steps"]);
const CURRENT_ENTRY_FIELDS: ReadonlySet<string> = new Set([
  "id",
  "skills",
  "messages",
  "reason",
  "wake",
]);
const ENTRY_SHAPE = "{id?, skills, messages, reason?, steps?}";
const CURRENT_ENTRY_SHAPE = "{id?, skills, messages, reason?, wake?}";

function echo(value: unknown): string {
  if (typeof value !== "string") {
    const kind = value === null ? "null" : Array.isArray(value) ? "array" : typeof value;
    return `a ${kind}`;
  }
  return value.length <= ECHO_CHARS
    ? JSON.stringify(value)
    : `${JSON.stringify(value.slice(0, ECHO_CHARS))}...`;
}

function formatRowId(value: number): string {
  const s = String(value);
  return s.length <= ECHO_CHARS ? s : `${s.slice(0, ECHO_CHARS)}...`;
}

function shownError(error: unknown): string {
  if (error instanceof Error) {
    const msg = error.message || "";
    return msg ? `: ${msg.slice(0, ERROR_CHARS)}` : "";
  }
  try {
    const text = String(error);
    return text ? `: ${text.slice(0, ERROR_CHARS)}` : "";
  } catch {
    return "";
  }
}

function parseStrings(
  entry: Record<string, unknown>,
  name: string,
  label: string,
  violations: string[],
): string[] {
  const value = entry[name];
  if (value === undefined || value === null) {
    return [];
  }
  if (!Array.isArray(value) || !value.every((x) => typeof x === "string")) {
    violations.push(`${label}: ${name} must be a list of strings`);
    return [];
  }
  return [...value];
}

function parseMessages(
  entry: Record<string, unknown>,
  label: string,
  violations: string[],
): number[] {
  const value = entry.messages;
  if (!Array.isArray(value)) {
    violations.push(
      `${label}: messages must be a list of integer row ids (the [#id] numbers shown on ` +
        "messages; it may be empty if you give a reason)",
    );
    return [];
  }
  if (value.length > MAX_MESSAGES) {
    violations.push(`${label}: messages names ${value.length} items; give at most ${MAX_MESSAGES}`);
    return [];
  }
  const items = value.filter((x): x is number => typeof x === "number" && Number.isInteger(x));
  if (items.length !== value.length) {
    violations.push(`${label}: each item of messages must be a row id (an integer)`);
  }
  return items;
}

function parseEntry(
  raw: unknown,
  label: string,
  focus: boolean,
  violations: string[],
): BranchEntry | null {
  const fields = focus ? CURRENT_ENTRY_FIELDS : ENTRY_FIELDS;
  const shape = focus ? CURRENT_ENTRY_SHAPE : ENTRY_SHAPE;
  if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
    violations.push(`${label}: must be an object ${shape}`);
    return null;
  }
  const e = raw as Record<string, unknown>;
  const extra = Object.keys(e)
    .filter((k) => !fields.has(k))
    .sort();
  if (extra.length > 0) {
    violations.push(
      `${label}: unknown field${extra.length > 1 ? "s" : ""} ${extra.map(echo).join(", ")} (a branch is ${shape})`,
    );
  }
  let name: string | null = e.id === undefined || e.id === null ? null : (e.id as string);
  if (name !== null && (typeof name !== "string" || !GRAFT_ID.test(name))) {
    violations.push(
      `${label}: id ${echo(name)} is not a branch id (lowercase letters, digits and -, ` +
        "starting with a letter or digit, at most 32 characters)",
    );
    name = null;
  } else if (name === MAIN) {
    violations.push(
      `${label}: id 'main' is the line you hold, not a branch; give the branch another id`,
    );
    name = null;
  }
  const skills = parseStrings(e, "skills", label, violations);
  const seenSkills = new Set<string>();
  const repeatedSet = new Set<string>();
  for (const s of skills) {
    if (seenSkills.has(s)) {
      repeatedSet.add(s);
    }
    seenSkills.add(s);
  }
  if (repeatedSet.size > 0) {
    const repeated = [...repeatedSet].sort();
    violations.push(`${label}: skills lists ${repeated.map(echo).join(", ")} more than once`);
  }
  const messages = parseMessages(e, label, violations);
  const rawReason = e.reason;
  const given = rawReason !== undefined && rawReason !== null;
  let reason: string | null = null;
  if (given && typeof rawReason !== "string") {
    violations.push(`${label}: reason must be a string (your own words for what this branch is for)`);
  } else if (typeof rawReason === "string") {
    if (rawReason.length > FORK_REASON_CHARS) {
      violations.push(
        `${label}: reason is ${rawReason.length} characters long; give at most ${FORK_REASON_CHARS}`,
      );
    } else if (rawReason.trim().length > 0) {
      reason = rawReason;
    }
  }
  const blank = typeof rawReason === "string" && rawReason.trim().length === 0;
  if (
    Object.prototype.hasOwnProperty.call(e, "messages") &&
    Array.isArray(e.messages) &&
    e.messages.length === 0 &&
    reason === null &&
    (!given || blank)
  ) {
    violations.push(
      `${label}: give it messages, a reason, or both: with neither it would start from nothing`,
    );
  }
  let wake = true;
  if (focus && Object.prototype.hasOwnProperty.call(e, "wake") && e.wake !== undefined) {
    if (typeof e.wake === "boolean") {
      wake = e.wake;
    } else {
      violations.push(`${label}: wake must be a boolean (true or false)`);
    }
  }
  let steps: number | null = null;
  if (!focus && e.steps !== undefined && e.steps !== null) {
    if (typeof e.steps === "number" && Number.isInteger(e.steps) && e.steps >= 1) {
      steps = e.steps;
    } else {
      violations.push(`${label}: steps must be a whole number of at least 1 (or left out for no limit)`);
    }
  }
  return { label, raw: e, name, skills, focus, messages, reason, wake, steps };
}

export function branchEntries(args: unknown): [BranchEntry[], string[]] {
  if (args === null || typeof args !== "object" || Array.isArray(args)) {
    return [
      [],
      [
        `\`${GRAFT_TOOL_FORK}\` takes \`current\` (one branch), \`detached\` (a list of branches), or both; each branch is ${ENTRY_SHAPE}`,
      ],
    ];
  }
  const obj = args as Record<string, unknown>;
  const extra = Object.keys(obj)
    .filter((k) => k !== "current" && k !== "detached")
    .sort();
  const current = obj.current;
  const detached = obj.detached;
  if (detached !== undefined && detached !== null && !Array.isArray(detached)) {
    return [[], [`\`detached\` must be a list of branches, each ${ENTRY_SHAPE}`]];
  }
  const rawList: Array<[string, unknown, boolean]> = [];
  if (current !== undefined && current !== null) {
    rawList.push(["current", current, true]);
  }
  if (Array.isArray(detached)) {
    detached.forEach((e, i) => rawList.push([`detached[${i}]`, e, false]));
  }
  if (rawList.length === 0) {
    return [
      [],
      [`\`${GRAFT_TOOL_FORK}\` needs \`current\`, a non-empty \`detached\`, or both; each branch is ${ENTRY_SHAPE}`],
    ];
  }
  const v: string[] = extra.map(
    (k) => `unknown field ${echo(k)} (\`${GRAFT_TOOL_FORK}\` takes \`current\` and \`detached\`)`,
  );
  const entries: BranchEntry[] = [];
  for (const [label, raw, focus] of rawList) {
    const parsed = parseEntry(raw, label, focus, v);
    if (parsed !== null) {
      entries.push(parsed);
    }
  }
  const nameCounts = new Map<string, number>();
  for (const e of entries) {
    if (e.name !== null) {
      nameCounts.set(e.name, (nameCounts.get(e.name) ?? 0) + 1);
    }
  }
  for (const [n, count] of [...nameCounts.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    if (count > 1) {
      v.push(`id ${echo(n)} is given to more than one branch`);
    }
  }
  for (let i = 0; i < entries.length; i++) {
    for (let j = i + 1; j < entries.length; j++) {
      const a = entries[i];
      const b = entries[j];
      if (a.skills.length > 0 && sameSet(a.skills, b.skills) && (a.name === null || b.name === null)) {
        v.push(`${a.label} and ${b.label} hold the same skills: give each an id to tell them apart`);
      }
    }
  }
  return [entries, v];
}

function sameSet(a: readonly string[], b: readonly string[]): boolean {
  const sa = new Set(a);
  const sb = new Set(b);
  if (sa.size !== sb.size) return false;
  for (const x of sa) {
    if (!sb.has(x)) return false;
  }
  return true;
}

export function cancelIds(args: unknown): [string[], string[]] {
  const raw =
    args !== null && typeof args === "object" && !Array.isArray(args)
      ? (args as Record<string, unknown>).ids
      : null;
  if (!Array.isArray(raw) || raw.length === 0) {
    return [[], ['`ids` must be a list of one or more branch ids, for example ["c2"]']];
  }
  const ids: string[] = [];
  const problems: string[] = [];
  raw.forEach((x, i) => {
    if (typeof x !== "string" || !GRAFT_ID.test(x)) {
      problems.push(
        `ids[${i}]: not stopped: ${echo(x)} is not a branch id (ids look like "site")`,
      );
    } else if (!ids.includes(x)) {
      ids.push(x);
    }
  });
  return [ids, problems];
}

function normalizeReason(reason: string): string {
  return reason === "done" || reason === "out_of_scope" || reason === "failed" ? reason : "failed";
}

function toTimelineKind(role: TimelineRole): TimelineKind {
  if (role === "original") return "main";
  if (role === "focus") return "current";
  return "detached";
}

function toJoinReason(reason: string): JoinReason {
  if (
    reason === "done" ||
    reason === "out_of_scope" ||
    reason === "failed" ||
    reason === "cancelled"
  ) {
    return reason;
  }
  return "failed";
}

export interface ForkContext {
  readonly source: string;
  readonly entries: readonly BranchEntry[];
  readonly seeds: ReadonlyArray<readonly number[]>;
  readonly forksThisMessage: number;
  readonly liveBranches: number;
  readonly totalBranches: number;
  readonly store: Store;
  readonly metadata: Readonly<Record<string, unknown>>;
}

export type BeforeForkDecision = string | readonly string[] | null | undefined | void;
export type BeforeForkHook = (
  ctx: ForkContext,
) => BeforeForkDecision | Promise<BeforeForkDecision>;

export interface TextDeltaEvent {
  timeline: string;
  branchName: string | null;
  kind: TimelineRole;
  delta: string;
}

export interface ThinkingDeltaEvent {
  timeline: string;
  branchName: string | null;
  kind: TimelineRole;
  delta: string;
}

export interface BranchLifecycleEvent {
  type:
    | "fork_committed"
    | "branch_joined"
    | "model_call_start"
    | "model_call_end"
    | "tool_activity"
    | "branch_steered";
  source?: string;
  timeline?: string;
  branchName?: string | null;
  focus?: boolean;
  skills?: string[];
  reason?: string;
  kind?: TimelineRole;
  step?: number;
  tool?: string;
  summary?: string;
  phase?: "start" | "end";
  isError?: boolean;
  durationMs?: number;
  text?: string;
}

export interface SeederCandidate {
  row_id: number;
  role: TurnRole;
  text: string;
}

export interface SeederResult {
  scores: Record<number, number>;
  model?: string;
  latency?: number;
  inputTokens?: number;
  requests?: number;
  truncated?: boolean;
  error?: string | null;
}

export interface Seeder {
  readonly name?: string;
  score(task: string, candidates: SeederCandidate[], triggerText: string): Promise<SeederResult>;
}

interface BranchBatch {
  grafts: Graft[];
  audits: Array<[number, string, Record<string, unknown>]>;
  text: string;
  txs: number[];
}

export interface HostOptions {
  store: Store;
  provider: Provider;
  tools?: readonly GraftTool[];
  baseTools?: readonly string[];
  allowEmptySkills?: boolean;
  alwaysGrantSearch?: boolean;
  catalogSkills?: readonly string[] | null;
  trace?: (line: string) => void;
  maxSteps?: number;
  persona?: string | (() => string);
  nonce?: string | null;
  compactTokens?: number | null;
  compactionMode?: CompactionMode;
  seeder?: Seeder | null;
  windowTokens?: number | null | "auto";
  callTimeout?: number | null;
  names?: () => string;
  beforeFork?: BeforeForkHook | null;
  minBranchSkillsToFork?: number | null;
  sessionId?: string;
  cwd?: string | null;
  onTextDelta?: (ev: TextDeltaEvent) => void;
  onThinkingDelta?: (ev: ThinkingDeltaEvent) => void;
  onBranchEvent?: (ev: BranchLifecycleEvent) => void;
}

export class Host implements MachineHost {
  readonly store: Store;
  readonly sessionId: string;
  readonly cwd: string | null;
  readonly names: () => string;
  readonly beforeFork: BeforeForkHook | null;
  readonly minBranchSkillsToFork: number | null;
  readonly persona: string | (() => string);
  readonly provider: Provider;
  private _tools: Record<string, GraftTool>;
  private _baseTools: readonly string[];
  readonly allowEmptySkills: boolean;
  readonly alwaysGrantSearch: boolean;
  readonly catalogSkills: ReadonlySet<string> | null;
  readonly machines: Machines;
  readonly trace: (line: string) => void;
  readonly maxSteps: number;
  readonly callTimeout: number | null;
  readonly seeder: Seeder | null;
  readonly seederLog: Array<Record<string, unknown>> = [];
  readonly wakes: Array<{ source: string; joined: Array<[string, string]> }> = [];
  readonly nonce: string | null;
  readonly compactTokens: number | null;
  readonly compactionMode: CompactionMode;
  readonly compactions: string[] = [];
  readonly compactionLog: Array<Record<string, unknown>> = [];
  readonly compactionFailures: string[] = [];
  readonly compactionFailureCalls: Array<Record<string, unknown>> = [];
  readonly windowTokens: number | null;
  readonly joinFallbacks: Array<Record<string, unknown>> = [];
  private readonly _afterCompaction = new Map<string, Record<string, unknown>>();
  private readonly _ranToolIds = new Set<string>();
  private readonly _steers = new Map<string, string[]>();
  /** The step limit a fork gave each detached branch (its entry's `steps`); a branch absent here has `maxSteps`. */
  private readonly stepLimits = new Map<string, number>();
  /** Why a branch's run failed (its error, or a spent step budget), kept until its merge result reports it. */
  private readonly failures = new Map<string, string>();
  private readonly _onTextDelta?: (ev: TextDeltaEvent) => void;
  private readonly _onThinkingDelta?: (ev: ThinkingDeltaEvent) => void;
  private readonly _onBranchEvent?: (ev: BranchLifecycleEvent) => void;

  constructor(options: HostOptions) {
    this.store = options.store;
    this.sessionId = options.sessionId || "default";
    this.cwd = options.cwd ?? null;
    this.names = options.names ?? newNames();
    this.beforeFork = options.beforeFork ?? null;
    const minSkills =
      options.minBranchSkillsToFork === undefined
        ? MIN_BRANCH_SKILLS_TO_FORK
        : options.minBranchSkillsToFork;
    if (minSkills !== null && minSkills < 1) {
      throw new Error(`minBranchSkillsToFork must be >= 1 or null, got ${minSkills}`);
    }
    this.minBranchSkillsToFork = minSkills;
    this.persona = options.persona ?? BASE_SYSTEM;
    this.provider = options.provider;
    this._tools = byName(options.tools ?? []);
    this._baseTools = options.baseTools ? [...new Set(options.baseTools)] : [];
    this.allowEmptySkills = options.allowEmptySkills ?? this._baseTools.length > 0;
    this.alwaysGrantSearch = options.alwaysGrantSearch ?? false;
    this.catalogSkills =
      options.catalogSkills !== undefined && options.catalogSkills !== null
        ? new Set(options.catalogSkills)
        : null;
    this.machines = new Machines(this);
    this.trace = options.trace ?? (() => {});
    this.maxSteps = options.maxSteps ?? 10;
    const callTimeout =
      options.callTimeout === undefined ? MODEL_CALL_TIMEOUT : options.callTimeout;
    if (callTimeout !== null && callTimeout <= 0) {
      throw new Error(`callTimeout must be positive or null, got ${callTimeout}`);
    }
    this.callTimeout = callTimeout;
    this.seeder = options.seeder ?? null;
    this.nonce = options.nonce ?? null;
    this.compactTokens = options.compactTokens ?? null;
    const mode = options.compactionMode ?? "turns";
    if (mode !== "turns" && mode !== "summary") {
      throw new Error(`compactionMode must be 'turns' or 'summary', got ${JSON.stringify(mode)}`);
    }
    this.compactionMode = mode;
    this.windowTokens =
      options.windowTokens === undefined || options.windowTokens === "auto"
        ? windowTokensFor(this.provider)
        : options.windowTokens;
    this._onTextDelta = options.onTextDelta;
    this._onThinkingDelta = options.onThinkingDelta;
    this._onBranchEvent = options.onBranchEvent;
  }

  get tools(): Record<string, GraftTool> {
    return this._tools;
  }

  get baseTools(): readonly string[] {
    return this._baseTools;
  }

  /**
   * Dynamically replace the active workspace base tools (e.g. from Pi's live
   * `ExtensionToolContext.tools`, including third-party extension and MCP tools)
   * while preserving any non-base custom skill tools.
   */
  setRuntimeTools(tools: readonly GraftTool[], baseToolNames?: readonly string[]): void {
    const incoming = byName(tools);
    const nextTools: Record<string, GraftTool> = { ...this._tools };
    for (const oldBase of this._baseTools) {
      if (!Object.prototype.hasOwnProperty.call(incoming, oldBase)) {
        delete nextTools[oldBase];
      }
    }
    Object.assign(nextTools, incoming);
    this._tools = nextTools;
    this._baseTools = baseToolNames
      ? [...new Set(baseToolNames)]
      : [...new Set(tools.map((t) => t.name))];
  }

  emitBranchEvent(ev: BranchLifecycleEvent): void {
    this._onBranchEvent?.(ev);
  }

  enqueueSteer(tl: string, text: string): void {
    const trimmed = text.trim();
    if (!trimmed) {
      return;
    }
    const queue = this._steers.get(tl);
    if (queue) {
      queue.push(trimmed);
    } else {
      this._steers.set(tl, [trimmed]);
    }
  }

  hasPendingSteers(tl: string): boolean {
    const queue = this._steers.get(tl);
    return queue !== undefined && queue.length > 0;
  }

  drainSteers(tl: string): string[] {
    const queue = this._steers.get(tl);
    if (!queue || queue.length === 0) {
      return [];
    }
    this._steers.delete(tl);
    return queue;
  }

  clearSteers(tl: string): void {
    this._steers.delete(tl);
  }

  private _flushSteers(tl: string, kind: TimelineRole): boolean {
    const queued = this.drainSteers(tl);
    let flushed = false;
    for (const raw of queued) {
      const text = raw.trim();
      if (!text) {
        continue;
      }
      const rid = this.store.addTurn(tl, "user", "text", text);
      this.trace(`[${tl}] steer (row ${rid}): ${text}`);
      getMetrics().steerCount.add(
        1,
        sanitizeAttributes({ "graft.timeline_kind": toTimelineKind(kind) }),
      );
      this._onBranchEvent?.({
        type: "branch_steered",
        timeline: tl,
        branchName: this.shown(tl),
        kind,
        text,
      });
      flushed = true;
    }
    return flushed;
  }

  storeBlocks(tl: string, blocks: readonly ContentBlock[]): void {
    this._storeBlocks(tl, blocks);
  }

  storeResults(tl: string, results: readonly ToolResultRecord[]): void {
    this._storeResults(tl, results);
  }

  missingResults(
    tl: string,
    known: Record<string, [string, boolean]> | null = null,
  ): ToolResultRecord[] {
    return this._missingResults(tl, known);
  }

  runningNote(running: readonly string[]): string {
    return this._runningNote(running);
  }

  role(tl: string): string {
    const row = this.store.timeline(tl);
    return row === null || row.source_id === null ? "original" : `branch:${tl}`;
  }

  async complete(
    tag: string,
    system: string,
    messages: readonly NeutralMessage[],
    tools: readonly ToolDefinition[],
    opts: {
      maxTokens?: number;
      signal?: AbortSignal;
      timeline?: string;
      kind?: TimelineRole;
      step?: number;
    } = {},
  ): Promise<[ContentBlock[], CallStats | null]> {
    const cs = callsites.settings(tag, messages);
    const effortExplicit = Boolean(
      (cs.site && process.env[`GRAFT_EFFORT_${cs.site.toUpperCase()}`]) ||
        (cs.site === "branch_call" && process.env.GRAFT_EFFORT_ORIGINAL) ||
        process.env.GRAFT_REASONING_EFFORT,
    );
    const sent = prefixNonce(messages, this.nonce);

    const ac = new AbortController();
    let timedOut = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const onParentAbort = (): void => {
      ac.abort(opts.signal?.reason ?? new CancelledError("aborted"));
    };
    if (opts.signal) {
      if (opts.signal.aborted) {
        onParentAbort();
      } else {
        opts.signal.addEventListener("abort", onParentAbort, { once: true });
      }
    }
    if (this.callTimeout !== null) {
      timer = setTimeout(() => {
        timedOut = true;
        ac.abort(new ModelCallTimeout(`the model call for ${tag} did not return within ${this.callTimeout}s`));
      }, this.callTimeout * 1000);
    }

    const timelineKind: TimelineKind = opts.kind
      ? toTimelineKind(opts.kind)
      : tag === "original" || tag.startsWith("original:")
        ? "main"
        : "detached";

    const tl = opts.timeline;
    const branchName = tl ? this.store.nameOf(tl) : null;
    if (tl && opts.kind) {
      this._onBranchEvent?.({
        type: "model_call_start",
        timeline: tl,
        branchName,
        kind: opts.kind,
        step: opts.step,
      });
    }

    try {
      return await withSpan(
        "graft.model.call",
        { "graft.timeline_kind": timelineKind },
        async () => {
          const resp = await this.provider.call(system, sent, tools, {
            maxTokens: opts.maxTokens,
            model: cs.model,
            effort: cs.effort,
            effortExplicit,
            site: cs.site,
            tag,
            signal: ac.signal,
            onTextDelta:
              this._onTextDelta && tl && opts.kind
                ? (delta) =>
                    this._onTextDelta!({
                      timeline: tl,
                      branchName,
                      kind: opts.kind!,
                      delta,
                    })
                : undefined,
            onThinkingDelta:
              this._onThinkingDelta && tl && opts.kind
                ? (delta) =>
                    this._onThinkingDelta!({
                      timeline: tl,
                      branchName,
                      kind: opts.kind!,
                      delta,
                    })
                : undefined,
          });
          return [resp.blocks, resp.call];
        },
      );
    } catch (err) {
      if (timedOut) {
        throw new ModelCallTimeout(
          `the model call for ${tag} did not return within ${this.callTimeout}s`,
        );
      }
      throw err;
    } finally {
      if (timer !== null) {
        clearTimeout(timer);
      }
      if (opts.signal) {
        opts.signal.removeEventListener("abort", onParentAbort);
      }
      if (tl && opts.kind) {
        this._onBranchEvent?.({
          type: "model_call_end",
          timeline: tl,
          branchName,
          kind: opts.kind,
          step: opts.step,
        });
      }
    }
  }

  // ------------------------------------------------------------------ setup
  async start(root?: string | null, contextId = "context", position = 0): Promise<void> {
    const resolvedRoot =
      root ?? (this.sessionId === "default" ? "o" : `${this.sessionId}:o`);
    if (this.store.timeline(resolvedRoot) === null) {
      const skills = this.store.skillNames().includes("search") ? ["fork", "search"] : ["fork"];
      this.store.createTimeline(resolvedRoot, null, skills, "active", null, this.sessionId);
    }
    this.store.registerSession(this.sessionId, resolvedRoot, contextId, this.cwd);
    await this.machines.startRoot(resolvedRoot, contextId, position);
  }

  async close(): Promise<void> {
    await this.machines.close();
  }

  async run(tl: string): Promise<string> {
    return await this.machines.ask<string>(tl, "turn_request", (reply) => [
      makeMode("turn", { user: true }),
      reply,
    ]);
  }

  async untilRest(tl: string): Promise<string> {
    return await this.machines.ask<string>(tl, "rest_request", (reply) => reply);
  }

  async beginTurn(tl: string): Promise<void> {
    await this.machines.ask<void>(tl, "turn_request", (reply) => [
      makeMode("external"),
      reply,
    ]);
  }

  async endTurn(tl: string): Promise<void> {
    await this.machines.ask<void>(tl, "driven_done", (reply) => reply);
  }

  async drainAndWake(src: string): Promise<void> {
    await this.machines.ask<void>(src, "drain_request", (reply) => reply);
  }

  joinQueued(child: string): Promise<unknown> {
    return this.machines.ask(child, "when_queued", (reply) => reply);
  }

  async doJoin(child: string, reason: string): Promise<void> {
    const join = this.joinOf(child, normalizeReason(reason));
    await this.machines.ask<void>(child, "join", (reply) => [join, reply]);
  }

  // ------------------------------------------------------------------ MachineHost callbacks
  report(
    kind: string,
    src: string | null,
    branches: string[],
    error: unknown,
    quiet: boolean,
    background: boolean,
    fails: readonly string[] = [],
  ): [string | null, readonly string[]] {
    const err = described(error);
    let shown: string[] = [];
    try {
      shown = branches.map((c) => this.shown(c));
    } catch {
      shown = [];
    }
    const names = Host.formatBranchNames(shown, background);
    let line: string;
    if (kind === "wake") {
      line =
        branches.length > 0
          ? `(harness error: ${names} merged, but reporting the result failed: ${err})`
          : `(harness error: a wake run failed: ${err})`;
    } else if (kind === "commit") {
      line =
        `(harness error: committing the merge of ${names} failed: ${err}; ` +
        "the result is kept and the merge will be retried)";
    } else if (kind === "abandon") {
      line =
        `(harness error: the merge of ${names} could not be applied after ${MAX_JOIN_ATTEMPTS} attempts ` +
        `(${err}); it is abandoned. What was done there stays in its frozen timeline and is not part of the ` +
        "conversation's memory.)";
    } else if (kind === "cancel") {
      line =
        `(harness error: ${names} was cancelled and stopped, but recording that failed: ${err}; ` +
        "its merge is queued and will still be applied)";
    } else if (kind === "cancel_result") {
      const what =
        branches.length > 0
          ? `${names} was cancelled and stopped by that call`
          : "no branch was stopped by that call";
      line = `(harness error: writing the result of a cancel call failed: ${err}; ${what})`;
    } else {
      line =
        branches.length > 0
          ? `(harness error: ${names} stopped with an error: ${err})`
          : `(harness error: ${err})`;
    }
    this.trace(`[${src}] ${kind.toUpperCase()} FAILED for [${branches.join(", ")}]: ${err}`);
    return [quiet ? null : line, [...fails]];
  }

  flush(): void {
    // nothing to flush
  }

  appendEvents(events: Array<[number, Record<string, unknown>]>): number {
    return this.store.appendEvents(events, this.sessionId);
  }

  async runBusy(
    tl: string,
    kind: TimelineRole,
    woken: Array<[string, string]> | null,
    tasks: readonly string[],
    signal: AbortSignal,
  ): Promise<RunOutcome> {
    if (woken !== null) {
      this.wakes.push({ source: tl, joined: [...woken] });
      this.trace(
        `[${tl}] WAKE for joins: ${woken.map(([c, r]) => `${this.shown(c)} (${r})`).join(", ")}`,
      );
    }
    return await this._loop(tl, kind, tasks, signal);
  }

  async runBackground(tl: string, signal: AbortSignal): Promise<RunOutcome> {
    return await this._loop(tl, "background", [], signal);
  }

  traceLine(text: string): void {
    this.trace(text);
  }

  mirror(tl: string, status: string): void {
    this.store.setStatus(tl, status);
  }

  beginRequest(tl: string, text: string): number {
    const rid = this.store.addTurn(tl, "user", "text", text);
    this.trace(`[${tl}] user (row ${rid}): ${text}`);
    return rid;
  }

  markWithdrawn(timelines: string[], rows: number[]): void {
    this.store.markWithdrawn(timelines, rows);
    if (timelines.length > 0) {
      this.trace(`[${timelines[0]}] withdrawn: rows [${rows.join(", ")}]`);
    }
  }

  commitBranch(src: string, branch: Branch): string {
    const batch = branch.data as BranchBatch;
    return withSpanSync(
      "graft.fork.commit",
      {
        "graft.timeline_kind": batch.grafts.some((g) => g.focus) ? "current" : "detached",
        "graft.tool_kind": "fork",
      },
      () => {
        this.store.commitBranch(src, batch.grafts, batch.audits);
        for (const g of batch.grafts) {
          getMetrics().forkCount.add(
            1,
            sanitizeAttributes({
              "graft.timeline_kind": g.focus ? "current" : "detached",
              "graft.outcome": "ok",
            }),
          );
          const nonBuiltinSkills = g.skills.filter((s) => !BUILTIN_SET.has(s));
          this.trace(
            `[${src}] COMMIT branch -> ${g.child} (${g.focus ? "focus" : "background"}) ` +
              `seed=[${g.seed.join(",")}] skills=[${nonBuiltinSkills.join(",")}]`,
          );
          this._onBranchEvent?.({
            type: "fork_committed",
            source: src,
            timeline: g.child,
            branchName: g.name ?? g.child,
            focus: Boolean(g.focus),
            skills: nonBuiltinSkills,
          });
        }
        return batch.text;
      },
    );
  }

  storeResult(tl: string, use: ToolUseLike, content: string, isError: boolean): void {
    const key = `${tl}:${use.id}`;
    let mark: "ran" | "not_run" | undefined;
    if (RAN_SENTINELS.has(content) || this._ranToolIds.has(key)) {
      mark = "ran";
      this._ranToolIds.delete(key);
    } else if (NOT_RUN_SENTINELS.has(content)) {
      mark = "not_run";
    }
    this._storeResults(tl, [{ use, content, isError, mark }]);
  }

  private _activeMetadata(tl: string): Record<string, unknown> {
    const seen = new Set<string>();
    let cur: string | null = tl;
    while (cur !== null && !seen.has(cur)) {
      seen.add(cur);
      const sm: Timeline | undefined = this.machines.timelines[cur];
      if (!sm) {
        return {};
      }
      if (sm.req.answering !== null) {
        return { ...sm.req.answering.metadata };
      }
      if (sm.req.wokenFor.length > 0) {
        return { ...sm.req.wokenFor[sm.req.wokenFor.length - 1].metadata };
      }
      if (sm.madeFor.length > 0) {
        return { ...sm.madeFor[sm.madeFor.length - 1].metadata };
      }
      cur = sm.sourceId;
    }
    return {};
  }

  private _forksThisMessage(src: string): number {
    const rows = this.store.workingView(src);
    let lastUser = -1;
    for (let i = 0; i < rows.length; i++) {
      if (rows[i].role === "user" && isCandidate(rows[i])) {
        lastUser = i;
      }
    }
    let count = 0;
    for (const r of rows.slice(lastUser + 1)) {
      if (r.kind === "tool_result" && r.tool_name === GRAFT_TOOL_FORK) {
        try {
          const data = JSON.parse(r.content) as Record<string, unknown>;
          if (data && typeof data === "object" && !data.is_error) {
            count += 1;
          }
        } catch {
          // ignore malformed
        }
      }
    }
    return count;
  }

  async callTool(
    tl: string,
    use: ToolUseLike,
    signal: AbortSignal,
  ): Promise<[string, boolean]> {
    const toolName = use.name ?? "";
    const tool = this.tools[toolName];
    const started = Date.now();
    const key = `${tl}:${use.id}`;
    if (!tool) {
      this._ranToolIds.add(key);
      getMetrics().toolCalls.add(
        1,
        sanitizeAttributes({ "graft.tool_kind": "capability", "graft.outcome": "error" }),
      );
      return [`tool '${toolName}' is not available`, true];
    }

    const callCtx = createToolContext({
      branch: tl,
      branchName: this.store.nameOf(tl),
      toolUseId: String(use.id ?? ""),
      metadata: this._activeMetadata(tl),
      signal,
    });

    this._ranToolIds.add(key);

    return await withSpan(
      "graft.tool.call",
      { "graft.tool_kind": "capability" },
      async () => {
        let outcome: unknown;
        try {
          const rawInput =
            use.input && typeof use.input === "object" && !Array.isArray(use.input)
              ? (use.input as Record<string, unknown>)
              : {};
          outcome = await invokeTool(tool.fn, rawInput, callCtx);
        } catch (error) {
          if (
            signal.aborted ||
            error instanceof CancelledError ||
            (error instanceof Error && error.name === "AbortError")
          ) {
            getMetrics().toolCalls.add(
              1,
              sanitizeAttributes({ "graft.tool_kind": "capability", "graft.outcome": "cancelled" }),
            );
            throw error;
          }
          const durationMs = Date.now() - started;
          getMetrics().toolCalls.add(
            1,
            sanitizeAttributes({ "graft.tool_kind": "capability", "graft.outcome": "error" }),
          );
          getMetrics().toolDurationMs.record(
            durationMs,
            sanitizeAttributes({ "graft.tool_kind": "capability", "graft.outcome": "error" }),
          );
          const errName = error instanceof Error ? error.name : "Error";
          return [`raised ${errName}${shownError(error)}; it may have acted`, true];
        }

        try {
          const parsed = CallToolResult.fromValue(outcome);
          const durationMs = Date.now() - started;
          if (parsed === null) {
            getMetrics().toolCalls.add(
              1,
              sanitizeAttributes({ "graft.tool_kind": "capability", "graft.outcome": "error" }),
            );
            getMetrics().toolDurationMs.record(
              durationMs,
              sanitizeAttributes({ "graft.tool_kind": "capability", "graft.outcome": "error" }),
            );
            return [`returned a ${typeof outcome}, not a tool result; it may have acted`, true];
          }
          const isErr = parsed.isError === true;
          getMetrics().toolCalls.add(
            1,
            sanitizeAttributes({
              "graft.tool_kind": "capability",
              "graft.outcome": isErr ? "error" : "ok",
            }),
          );
          getMetrics().toolDurationMs.record(
            durationMs,
            sanitizeAttributes({
              "graft.tool_kind": "capability",
              "graft.outcome": isErr ? "error" : "ok",
            }),
          );
          return [parsed.text(), isErr];
        } catch (error) {
          const errName = error instanceof Error ? error.name : "Error";
          return [`returned a result that could not be read (${errName}); it may have acted`, true];
        }
      },
    );
  }

  closeToolUses(tl: string, known: Record<string, [string, boolean]>): void {
    this._closeToolUses(tl, known);
  }

  recordJoin(child: string, reason: string): void {
    this.store.setJoin(child, reason, null);
  }

  applyJoin(src: string, join: QueuedJoin, running: string[]): [boolean, boolean] {
    const focus = this.store
      .skillsFor(join.child)
      .some((k) => k.name === "merge");
    const kind: TimelineKind = focus ? "current" : "detached";
    const reason = toJoinReason(join.reason);

    return withSpanSync(
      "graft.join.apply",
      { "graft.timeline_kind": kind, "graft.join_reason": reason },
      () => {
        this.trace(
          `JOIN {branch: ${join.child}, reason: ${join.reason}, trigger: ${join.trigger}} -> ${src}`,
        );
        this.store.setJoin(join.child, join.reason, join.trigger);
        const committed = this.defaultJoin(
          src,
          join.child,
          join.reason,
          join.trigger,
          running,
          join.closing ?? null,
        );
        getMetrics().joinCount.add(
          1,
          sanitizeAttributes({
            "graft.timeline_kind": kind,
            "graft.join_reason": reason,
            "graft.outcome": committed ? "ok" : "error",
          }),
        );
        this._onBranchEvent?.({
          type: "branch_joined",
          source: src,
          timeline: join.child,
          branchName: this.shown(join.child),
          focus,
          reason: join.reason,
        });
        return [committed, this._endsOnUserMessage(src)];
      },
    );
  }

  graftFailed(tl: string, error: unknown): void {
    const text = described(error);
    this.trace(`[${tl}] run failed -> join failed: ${text}`);
    this.failures.set(
      tl,
      `its run raised: ${text.length > FAILURE_CHARS ? `${text.slice(0, FAILURE_CHARS)}…` : text}`,
    );
  }

  abandonBranch(src: string, grafts: string[]): void {
    for (const g of grafts) {
      this.store.setStatus(g, "abandoned");
    }
    this.trace(`[${src}] branch undone: [${grafts.join(", ")}] abandoned`);
  }

  recover(
    tl: string,
    known: Record<string, [string, boolean]>,
    closeCalls: boolean,
    viewers: string[],
    rows: number[],
    cancels: Array<[CancelCall, Record<string, string>]>,
  ): void {
    const txs = this.store.openTxs(tl, "branch");
    if (txs.length > 0) {
      this._rollBack(tl, txs, {
        error: "a step of the machine failed while the call was open",
      });
      this.trace(`[${tl}] branch not executed: a step of the machine failed`);
    }
    if (closeCalls) {
      const merged: Record<string, [string, boolean]> = { ...known };
      for (const [call, outcomes] of cancels) {
        merged[call.use.id] = this.cancelText(call, outcomes);
      }
      this._closeToolUses(tl, merged);
    }
    if (rows.length > 0) {
      this.markWithdrawn(viewers, rows);
    }
  }

  joinOf(tl: string, reason: string, focus = false): QueuedJoin {
    let finalReason = reason;
    if (focus && reason === "done" && !this.replied(tl)) {
      finalReason = "out_of_scope";
    }
    return makeQueuedJoin(tl, finalReason, this.computeTrigger(tl, finalReason));
  }

  shown(tl: string): string {
    const name = this.store.nameOf(tl);
    return name !== null ? name : tl;
  }

  cancelText(call: CancelCall, outcomes: Record<string, string>): [string, boolean] {
    const stopped = call.ids.filter((c) => outcomes[c] === CANCELLED);
    const lines = [...call.problems];
    for (const c of call.ids) {
      let outcome = outcomes[c];
      if (outcome === CANCELLED) {
        continue;
      }
      if (outcome === "done" || outcome === "failed" || outcome === "out_of_scope") {
        outcome = "it had already finished; nothing to stop";
      }
      lines.push(`${this.shown(c)}: not stopped: ${outcome}`);
    }
    if (stopped.length > 0) {
      const head =
        `stopped -> ${stopped.map((c) => this.shown(c)).join(", ")} (what you did in ${stopped.length === 1 ? "it" : "them"} ` +
        "so far merges when this turn ends, and nothing already done outside this conversation " +
        "is undone)";
      lines.unshift(head);
    }
    this.trace(`cancel [${call.ids.join(", ")}]: stopped [${stopped.join(", ")}]`);
    return [lines.join("\n") || "nothing to stop", stopped.length === 0];
  }

  private _resolvePersona(): string {
    return typeof this.persona === "function" ? this.persona() : this.persona;
  }

  private _toolsFor(tl: string): ToolDefinition[] {
    const out: ToolDefinition[] = [];
    const seen = new Set<string>();
    for (const name of this.baseTools) {
      if (!seen.has(name) && Object.prototype.hasOwnProperty.call(this.tools, name)) {
        seen.add(name);
        out.push(this.tools[name].definition());
      }
    }
    for (const t of this.store.toolsFor(tl)) {
      if (seen.has(t.name)) {
        continue;
      }
      seen.add(t.name);
      if (this.allowEmptySkills && t.name === GRAFT_TOOL_FORK) {
        out.push(coexistForkTool(t));
      } else {
        out.push(t);
      }
    }
    return out;
  }

  graftInstructions(tl: string): string {
    const names = this.store.skillsFor(tl).map((s) => s.name);
    const tlRow = this.store.timeline(tl);
    const isRoot = tlRow === null || tlRow.source_id === null;
    const coexist = this.baseTools.length > 0 || this.allowEmptySkills;
    let instr: string;
    if (coexist) {
      const blocks: string[] = [];
      for (const n of names) {
        if (n === "fork") {
          if (isRoot) {
            blocks.push(`## fork\n${COEXIST_BRANCH_INSTRUCTIONS}`);
          } else {
            const subFork = names.includes("detached")
              ? SUB_DETACHED_BRANCH_INSTRUCTIONS
              : SUB_BRANCH_INSTRUCTIONS;
            blocks.push(`## fork\n${subFork}`);
          }
        } else if (n === "merge") {
          blocks.push(`## merge\n${COEXIST_JOIN_INSTRUCTIONS}`);
        } else if (n === "detached") {
          blocks.push(`## detached\n${COEXIST_BACKGROUND_INSTRUCTIONS}`);
        } else {
          const single = skillInstructions(this.store, [n]);
          if (single) {
            blocks.push(single);
          }
        }
      }
      instr = blocks.join("\n\n");
    } else if (isRoot || !names.includes("fork")) {
      instr = skillInstructions(this.store, names);
    } else {
      const other = names.filter((n) => n !== "fork");
      const subFork = names.includes("detached")
        ? SUB_DETACHED_BRANCH_INSTRUCTIONS
        : SUB_BRANCH_INSTRUCTIONS;
      instr = [skillInstructions(this.store, other), `## fork\n${subFork}`]
        .filter(Boolean)
        .join("\n\n");
    }
    const parts = [instr];
    const name = this.store.nameOf(tl);
    if (name !== null) {
      parts.push(`This branch of yours has the id ${name}.`);
    }
    if (names.includes("fork")) {
      const catalog = allowedForkSkills(this.store, tl, this.catalogSkills);
      if (catalog.length > 0) {
        const heading = isRoot
          ? "Skill catalog (the skills a branch of yours can hold):"
          : "Child skill catalog (the skills a child branch of yours can hold):";
        parts.push(skillListing(this.store, catalog, heading));
      }
    }
    return parts.filter(Boolean).join("\n\n");
  }

  system(tl: string): string {
    return [this._resolvePersona(), this.graftInstructions(tl)].filter(Boolean).join("\n\n");
  }

  search(tl: string, rawInput: unknown): [string, boolean] {
    return withSpanSync("graft.search", { "graft.tool_kind": "search" }, () => {
      if (rawInput === null || typeof rawInput !== "object" || Array.isArray(rawInput)) {
        return [`${GRAFT_TOOL_SEARCH} input must be an object with a non-empty string 'query'`, true];
      }
      const inp = rawInput as Record<string, unknown>;
      const query = inp.query;
      if (typeof query !== "string" || !query.trim()) {
        return [`${GRAFT_TOOL_SEARCH} requires a non-empty string 'query'`, true];
      }
      const limit = inp.limit === undefined ? 5 : inp.limit;
      if (typeof limit !== "number" || !Number.isInteger(limit) || limit < 1) {
        return [`${GRAFT_TOOL_SEARCH} 'limit' must be a positive integer`, true];
      }
      const scope = inp.scope === undefined ? "project" : inp.scope;
      if (scope !== "project" && scope !== "session") {
        return [`${GRAFT_TOOL_SEARCH} 'scope' must be 'project' or 'session'`, true];
      }
      const visible = new Set(this.store.workingView(tl).map((r) => r.row_id));
      const hits = this.store.search(query, {
        limit: Math.min(limit, 10),
        excludeRows: visible,
        sessionId: this.sessionId,
        scope,
      });
      if (hits.length === 0) {
        return ["No matching history found.", false];
      }
      const lines: string[] = [];
      for (const h of hits) {
        const branch =
          h.source_id === null ? MAIN : h.branch_name || this.shown(h.owner_timeline);
        const hitSid = h.session_id || "default";
        let where: string;
        if (hitSid !== this.sessionId) {
          const date = h.ts ? new Date(h.ts * 1000).toISOString().slice(0, 10) : "?";
          where = `session:${hitSid} ${date} ${branch}`;
        } else {
          where = branch;
        }
        const what = h.kind === "tool_result" && h.tool_name ? `tool:${h.tool_name}` : h.role;
        const snip = String(h.snippet).replace(/\s+/g, " ").trim();
        lines.push(`[#${h.row_id}] (${where}, ${what}): ${snip}`);
      }
      return [lines.join("\n"), false];
    });
  }

  say(tl: string, text: string, background: boolean, tasks: readonly string[]): void {
    if (background) {
      this.trace(`[${tl}] (background, not shown to the user) assistant: ${text}`);
      return;
    }
    this.machines.post("session", "said", [text, [...tasks]]);
    this.trace(`[${tl}] assistant: ${text}`);
  }

  static formatBranchNames(branches: string[], background: boolean): string {
    if (branches.length === 0) {
      return "a branch";
    }
    let word = background ? "detached branch" : "branch";
    if (branches.length !== 1) {
      word += "es";
    }
    return `${word} ${branches.join(", ")}`;
  }

  // ------------------------------------------------------------------ main loop
  private static _resultBlock(result: ToolResultRecord): Record<string, unknown> {
    const text =
      result.content instanceof NotRun || result.content instanceof Ran
        ? result.content.text
        : result.content;
    const block: Record<string, unknown> = {
      tool_use_id: result.use.id,
      content: text,
      is_error: result.isError,
    };
    if (result.content instanceof NotRun || result.mark === "not_run") {
      block.not_run = true;
    }
    if (result.content instanceof Ran || result.mark === "ran") {
      block.ran = true;
    }
    return block;
  }

  private _storeResults(tl: string, results: readonly ToolResultRecord[]): void {
    for (const r of results) {
      this.store.addTurn(
        tl,
        "user",
        "tool_result",
        Host._resultBlock(r),
        r.use.name ?? null,
      );
    }
  }

  private _storeBlocks(tl: string, blocks: readonly ContentBlock[]): void {
    for (const b of blocks) {
      if (b.type === "text") {
        this.store.addTurn(tl, "assistant", "text", b.text);
      } else if (b.type === "tool_use") {
        this.store.addTurn(tl, "assistant", "tool_use", { id: b.id, input: b.input }, b.name);
      } else if (b.type === "thinking") {
        const payload: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(b)) {
          if (k !== "type") {
            payload[k] = v;
          }
        }
        this.store.addTurn(tl, "assistant", "thinking", payload);
      }
    }
  }

  async maybeCompact(tl: string, signal?: AbortSignal): Promise<void> {
    const rows = this.store.workingView(tl);
    if (rows.length < 2 || !compaction.needsCompaction(render(rows), this.compactTokens)) {
      return;
    }
    const prefix = rows.slice(0, -1);
    const fresh = rows[rows.length - 1];

    await withSpan(
      "graft.compaction",
      { "graft.compaction_mode": this.compactionMode },
      async () => {
        if (this.compactionMode === "summary") {
          await this.mayContinue(tl);
          await this._summaryCompact(tl, rows, signal);
          getMetrics().compactionCount.add(
            1,
            sanitizeAttributes({ "graft.compaction_mode": "summary", "graft.outcome": "ok" }),
          );
          return;
        }

        let violations: string[] | null = null;
        const calls: CallStats[] = [];
        const budget = Math.floor(this.compactTokens! * compaction.BUDGET_FRACTION);

        for (let attempt = 0; attempt < 2; attempt++) {
          await this.mayContinue(tl);
          const [blocks, last] = await this.complete(
            `${this.role(tl)}:compaction`,
            this.system(tl),
            compaction.extractRequest(
              render(prefix),
              prefix,
              violations,
              budget,
              compaction.estimateTokens(render(rows)),
            ),
            [compaction.COMPACT_TOOL],
            { maxTokens: 4000, signal },
          );
          await this.mayContinue(tl);
          if (last) {
            calls.push(last);
          }
          const items = compaction.parseItems(blocks);
          if (items === null) {
            violations = ["call the compact tool (no tool call was made)"];
            continue;
          }
          const [newRows, problems] = compaction.partition(prefix, items);
          for (const it of newRows) {
            if (it.row_id === null || it.row_id === undefined) {
              it.owner_timeline = tl;
            }
          }
          violations = problems.length > 0 ? problems : validate([...newRows, fresh], tl);
          if (violations.length === 0) {
            const size = compaction.estimateTokens(render([...newRows, fresh]));
            if (size > budget) {
              violations = [
                `the compacted conversation is about ${size} tokens, over the budget of ${budget}; compress more rows into windows`,
              ];
            }
          }
          if (violations.length > 0) {
            this.trace(`[${tl}] compaction refused (attempt ${attempt + 1}): ${violations.join("; ")}`);
            continue;
          }
          const viewIds = [
            ...newRows.map((it) =>
              it.row_id !== null && it.row_id !== undefined
                ? it.row_id
                : this.store.addCompressedTurn(
                    tl,
                    it.role,
                    it.content,
                    it.window![0],
                    it.window![1],
                  ),
            ),
            fresh.row_id,
          ];
          this.store.markCompaction(tl, viewIds);
          this._logCompaction(tl, rows, viewIds, attempt + 1, calls);
          this.trace(`[${tl}] COMPACTED: ${newRows.length} items for ${prefix.length} rows`);
          getMetrics().compactionCount.add(
            1,
            sanitizeAttributes({ "graft.compaction_mode": "turns", "graft.outcome": "ok" }),
          );
          return;
        }
        this.compactionFailures.push(tl);
        this.compactionFailureCalls.push({
          timeline: tl,
          outputTokens: calls.reduce((a, c) => a + c.output, 0),
          calls: calls.length,
        });
        getMetrics().compactionCount.add(
          1,
          sanitizeAttributes({ "graft.compaction_mode": "turns", "graft.outcome": "refused" }),
        );
        this.trace(`[${tl}] compaction abandoned after 2 attempts: ${(violations ?? []).join("; ")}`);
      },
    );
  }

  private async _summaryCompact(
    tl: string,
    rows: ReturnType<Store["workingView"]>,
    signal?: AbortSignal,
  ): Promise<void> {
    const prefix = rows.slice(0, -1);
    const fresh = rows[rows.length - 1];
    const said = prefix.filter((r) => !r.withdrawn);
    const [blocks, last] = await this.complete(
      `${this.role(tl)}:compaction`,
      this.system(tl),
      compaction.request(render(said)),
      [],
      { maxTokens: 2000, signal },
    );
    await this.mayContinue(tl);
    const sid = this.store.addCompressedTurn(
      tl,
      "user",
      compaction.summaryTurn(blocks),
      prefix[0].row_id,
      prefix[prefix.length - 1].row_id,
    );
    const viewIds = [sid, fresh.row_id];
    this.store.markCompaction(tl, viewIds);
    this._logCompaction(tl, rows, viewIds, 1, last ? [last] : []);
    this.trace(`[${tl}] COMPACTED (summary) -> row ${sid}`);
  }

  private _logCompaction(
    tl: string,
    rows: ReturnType<Store["workingView"]>,
    viewIds: number[],
    attempts: number,
    calls: CallStats[] = [],
  ): void {
    const prefix = rows.slice(0, -1);
    const ids = prefix.map((r) => r.row_id);
    const idSet = new Set(ids);
    const windows: Array<Record<string, unknown>> = [];
    for (const rid of viewIds) {
      const w = !idSet.has(rid) ? this.store.compressionWindow(rid) : null;
      if (w) {
        const covered = ids.slice(ids.indexOf(w[0]), ids.indexOf(w[1]) + 1);
        windows.push({
          row_id: rid,
          begin: w[0],
          end: w[1],
          covers: covered,
          text: this.store.turn(rid)?.content ?? "",
        });
      }
    }
    this.compactions.push(tl);
    const prefixView = viewIds.slice(0, -1);
    const firstNonKept = prefixView.findIndex((rid) => !idSet.has(rid));
    const entry: Record<string, unknown> = {
      timeline: tl,
      before_tokens: compaction.estimateTokens(render(rows)),
      after_tokens: compaction.estimateTokens(render(this.store.workingView(tl))),
      rows_before: rows.length,
      kept_ids: prefixView.filter((i) => idSet.has(i)),
      windows,
      prefix: prefix.map((r) => [r.row_id, r.content]),
      fresh: rows[rows.length - 1].content,
      attempts,
      output_tokens: calls.reduce((a, c) => a + c.output, 0),
      calls: calls.length,
      kept_head: firstNonKept === -1 ? prefixView.length : firstNonKept,
      first_call_after: null,
    };
    this.compactionLog.push(entry);
    this._afterCompaction.set(tl, entry);
  }

  private _closeToolUses(tl: string, known?: Record<string, [string, boolean]> | null): void {
    const missing = this._missingResults(tl, known ?? null);
    if (missing.length > 0) {
      this._storeResults(tl, missing);
    }
  }

  private _missingResults(
    tl: string,
    known: Record<string, [string, boolean]> | null,
  ): ToolResultRecord[] {
    const rows = this.store.view(tl);
    let last = -1;
    for (let i = 0; i < rows.length; i++) {
      if (rows[i].role === "assistant") {
        last = i;
      }
    }
    if (last === -1) {
      return [];
    }
    let first = last;
    while (first > 0 && rows[first - 1].role === "assistant") {
      first -= 1;
    }
    const answered: string[] = [];
    for (const r of rows.slice(last + 1)) {
      if (r.kind === "tool_result") {
        try {
          const parsed = JSON.parse(r.content) as Record<string, unknown>;
          if (typeof parsed.tool_use_id === "string") {
            answered.push(parsed.tool_use_id);
          }
        } catch {
          // ignore
        }
      }
    }
    const missing: ToolResultRecord[] = [];
    for (const r of rows.slice(first, last + 1)) {
      if (r.kind !== "tool_use") {
        continue;
      }
      const parsed = JSON.parse(r.content) as { id: string };
      const useId = parsed.id;
      const ansIdx = answered.indexOf(useId);
      if (ansIdx !== -1) {
        answered.splice(ansIdx, 1);
        continue;
      }
      if (known && Object.prototype.hasOwnProperty.call(known, useId)) {
        const [content, err] = known[useId];
        const key = `${tl}:${useId}`;
        const mark: "ran" | "not_run" | undefined =
          RAN_SENTINELS.has(content) || this._ranToolIds.has(key)
            ? "ran"
            : NOT_RUN_SENTINELS.has(content)
              ? "not_run"
              : undefined;
        missing.push({
          use: { id: useId, name: r.tool_name ?? undefined },
          content,
          isError: err,
          mark,
        });
      } else {
        missing.push({
          use: { id: useId, name: r.tool_name ?? undefined },
          content: NOT_RUN_INTERRUPTED,
          isError: true,
        });
      }
    }
    return missing;
  }

  async mayContinue(tl: string): Promise<void> {
    await this.machines.ask<void>(tl, "may_continue", (reply) => reply);
  }

  private async _loop(
    tl: string,
    kind: TimelineRole,
    tasks: readonly string[],
    signal: AbortSignal,
  ): Promise<RunOutcome> {
    const background = kind === "background";
    try {
      await this.mayContinue(tl);
      await this.maybeCompact(tl, signal);

      const given = this.stepLimits.get(tl);
      const limit = given ?? this.maxSteps;
      for (let step = 0; step < limit; step++) {
        await this.mayContinue(tl);
        this._flushSteers(tl, kind);
        const rows = this.store.workingView(tl);
        const violations = validate(rows, tl);
        if (violations.length > 0) {
          throw new Error(`${tl} view invalid before model call: ${violations.join("; ")}`);
        }
        const tools = this._toolsFor(tl);
        const tagIds = tools.some((t) => t.name === GRAFT_TOOL_FORK);
        const [blocks, last] = await this.complete(
          this.role(tl),
          this.system(tl),
          render(rows, tagIds),
          tools,
          { signal, timeline: tl, kind, step: step + 1 },
        );
        await this.mayContinue(tl);

        const pending = this._afterCompaction.get(tl);
        if (pending !== undefined) {
          this._afterCompaction.delete(tl);
          if (last) {
            pending.first_call_after = {
              input: last.input,
              cached: last.cached,
              cache_write: last.cacheWrite,
              uncached: last.uncached,
            };
          }
        }

        if (!blocks.some((b) => b.type === "text" || b.type === "tool_use")) {
          if (this._flushSteers(tl, kind)) {
            continue;
          }
          this.trace(`[${tl}] (empty response)`);
          return makeRunOutcome("empty");
        }

        this._storeBlocks(tl, blocks);
        for (const b of blocks) {
          if (b.type === "text") {
            this.say(tl, b.text, background, tasks);
            await this.mayContinue(tl);
          }
        }

        const uses: ToolUseLike[] = blocks
          .filter((b): b is Extract<ContentBlock, { type: "tool_use" }> => b.type === "tool_use")
          .map((b) => ({ id: b.id, name: b.name, input: b.input }));
        if (uses.length === 0) {
          if (this._flushSteers(tl, kind)) {
            continue;
          }
          return makeRunOutcome("replied");
        }

        const allowed = new Set(tools.map((t) => t.name));
        const joinUse = uses.find((u) => u.name === GRAFT_TOOL_MERGE && allowed.has(GRAFT_TOOL_MERGE));
        const branchUse = uses.find((u) => u.name === GRAFT_TOOL_FORK && allowed.has(GRAFT_TOOL_FORK));

        if (joinUse) {
          if (this.hasPendingSteers(tl)) {
            const skipped: ToolResultRecord[] = uses.map((u) => ({
              use: u,
              content: SKIPPED_STEERED,
              isError: true,
            }));
            this._storeResults(tl, skipped);
            this._flushSteers(tl, kind);
            continue;
          }
          const results: ToolResultRecord[] = uses
            .filter((u) => u !== joinUse)
            .map((u) => ({ use: u, content: NOT_RUN_JOINING, isError: true }));
          const bad = mergeInputProblem(joinUse.input);
          results.push({ use: joinUse, content: bad ?? MERGED, isError: bad !== null });
          this._storeResults(tl, results);
          return makeRunOutcome("join", "done");
        }

        if (branchUse) {
          if (this.hasPendingSteers(tl)) {
            const skipped: ToolResultRecord[] = uses.map((u) => ({
              use: u,
              content: SKIPPED_STEERED,
              isError: true,
            }));
            this._storeResults(tl, skipped);
            this._flushSteers(tl, kind);
            continue;
          }
          if (this.provider.retag) {
            this.provider.retag(last, `${this.role(tl)}:branch_tx`);
          }
          const cancels = uses.filter((u) => u !== branchUse && u.name === GRAFT_TOOL_STOP);
          const others: ToolResultRecord[] = uses
            .filter((u) => u !== branchUse && u.name !== GRAFT_TOOL_STOP)
            .map((u) => ({ use: u, content: NOT_RUN_BESIDE_BRANCH, isError: true }));
          this._storeResults(tl, others);
          const cancel = cancels.length > 0 ? this._cancelRequest(tl, cancels) : null;
          await this.branchCall(tl, branchUse, true, cancel);
          if (cancel !== null) {
            await this._cancelAnswered(tl, cancels, cancel.reply);
          }
          this._flushSteers(tl, kind);
          continue;
        }

        const cancels: ToolUseLike[] = [];
        let steeredMidBatch = false;
        for (let i = 0; i < uses.length; i++) {
          const u = uses[i];
          await this.mayContinue(tl);
          if (this.hasPendingSteers(tl)) {
            const skipped: ToolResultRecord[] = [
              ...cancels.map((c) => ({ use: c, content: SKIPPED_STEERED, isError: true })),
              ...uses.slice(i).map((rem) => ({ use: rem, content: SKIPPED_STEERED, isError: true })),
            ];
            cancels.length = 0;
            this._storeResults(tl, skipped);
            this._flushSteers(tl, kind);
            steeredMidBatch = true;
            break;
          }
          const toolName = u.name ?? "";
          if (toolName === GRAFT_TOOL_STOP) {
            cancels.push(u);
          } else if (!allowed.has(toolName)) {
            const absent = new NotRun(`tool '${toolName}' is not available to you`);
            this._storeResults(tl, [{ use: u, content: absent, isError: true }]);
          } else if (toolName === GRAFT_TOOL_SEARCH) {
            const started = Date.now();
            const query =
              u.input && typeof u.input === "object" && !Array.isArray(u.input)
                ? String((u.input as Record<string, unknown>).query ?? "").trim().slice(0, 60)
                : "";
            const summary = query ? `${GRAFT_TOOL_SEARCH} "${query}"` : GRAFT_TOOL_SEARCH;
            const branchName = this.store.nameOf(tl);
            this._onBranchEvent?.({
              type: "tool_activity",
              timeline: tl,
              branchName,
              kind,
              tool: GRAFT_TOOL_SEARCH,
              summary,
              phase: "start",
            });
            const [content, err] = this.search(tl, u.input);
            const durationMs = Date.now() - started;
            this._onBranchEvent?.({
              type: "tool_activity",
              timeline: tl,
              branchName,
              kind,
              tool: GRAFT_TOOL_SEARCH,
              summary,
              phase: "end",
              isError: err,
              durationMs,
            });
            this.trace(
              `[${tl}] ${GRAFT_TOOL_SEARCH}(${JSON.stringify(u.input)}) -> ${err ? "error" : `${content.length} chars`}`,
            );
            await this._storeRan(tl, { use: u, content: new Ran(content), isError: err });
          } else {
            await this.machines.ask<void>(
              tl,
              "tool_request",
              (reply) =>
                new ToolCall({
                  use: u,
                  reply,
                  interrupted: CANCELLED_WHILE_RUNNING.text,
                  cancelled: CANCELLED_BY_THE_TOOL.text,
                  failed: FAILED_AFTER_INVOKED.text,
                }),
            );
          }
        }
        if (steeredMidBatch) {
          continue;
        }
        if (cancels.length > 0) {
          await this.mayContinue(tl);
          if (this.hasPendingSteers(tl)) {
            this._storeResults(
              tl,
              cancels.map((c) => ({ use: c, content: SKIPPED_STEERED, isError: true })),
            );
            this._flushSteers(tl, kind);
            continue;
          }
          await this._cancels(tl, cancels);
        }
        this._flushSteers(tl, kind);
      }

      this.trace(`[${tl}] step budget exhausted`);
      this.failures.set(
        tl,
        given !== undefined
          ? `it used all ${limit} model steps you gave it (\`steps\`) before it finished; call \`${GRAFT_TOOL_FORK}\` again, with more steps or none, to go on`
          : `it used all ${limit} model steps a turn may take before it finished; call \`${GRAFT_TOOL_FORK}\` again to go on`,
      );
      return makeRunOutcome("exhausted");
    } finally {
      this._steers.delete(tl);
    }
  }

  private async _storeRan(tl: string, result: ToolResultRecord): Promise<void> {
    try {
      this._storeResults(tl, [result]);
    } catch (err) {
      const content =
        result.content instanceof Ran || result.content instanceof NotRun
          ? result.content.text
          : result.content;
      this._ranToolIds.add(`${tl}:${result.use.id}`);
      await this.machines.send(tl, "result_unstored", [result.use, content, result.isError]);
      throw err;
    }
  }

  private _cancelRequest(_tl: string, uses: readonly ToolUseLike[]): Cancel {
    return new Cancel({
      calls: uses.map((u) => this._stopCall(u)),
      reply: this.machines.future<CancelResult>(),
    });
  }

  private _stopCall(use: ToolUseLike): CancelCall {
    const [names, problems] = cancelIds(use.input);
    const ids: string[] = [];
    for (const name of names) {
      const tl = this.store.timelineNamed(name, this.sessionId);
      if (tl === null) {
        problems.push(`${name}: not stopped: no such branch`);
      } else {
        ids.push(tl);
      }
    }
    return new CancelCall({ use, ids, problems });
  }

  private async _cancels(tl: string, uses: readonly ToolUseLike[]): Promise<void> {
    const cancel = this._cancelRequest(tl, uses);
    this.machines.post(tl, "cancel_request", cancel);
    await this._cancelAnswered(tl, uses, cancel.reply);
  }

  private async _cancelAnswered(
    tl: string,
    uses: readonly ToolUseLike[],
    reply: Deferred<CancelResult>,
  ): Promise<void> {
    const answer = await reply.promise;
    if (typeof answer === "string") {
      this.trace(`[${tl}] cancel refused: ${answer}`);
      const results: ToolResultRecord[] = [];
      for (const u of uses) {
        const call = this._stopCall(u);
        const outcomes: Record<string, string> = {};
        for (const c of call.ids) {
          outcomes[c] = answer;
        }
        const [content, err] = this.cancelText(call, outcomes);
        results.push({ use: u, content, isError: err });
      }
      this._storeResults(tl, results);
    }
  }

  // ------------------------------------------------------------------ cancel record, parts
  toolsRun(child: string, closing: readonly ToolResultRecord[] = []): string[] {
    const ran: string[] = [];
    const blocks: Array<[string | null, Record<string, unknown>]> = [];
    for (const r of this.store.view(child)) {
      if (r.owner_timeline === child && r.kind === "tool_result") {
        try {
          blocks.push([r.tool_name, JSON.parse(r.content) as Record<string, unknown>]);
        } catch {
          // ignore
        }
      }
    }
    for (const result of closing) {
      blocks.push([result.use.name ?? null, Host._resultBlock(result)]);
    }
    for (const [name, data] of blocks) {
      if (data.ran && name) {
        ran.push(name + (data.is_error ? " (returned an error)" : ""));
      }
    }
    return ran;
  }

  partOf(child: string): Set<string> {
    return new Set(
      this.store
        .skillsFor(child)
        .map((k) => k.name)
        .filter((n) => !BUILTIN_SET.has(n)),
    );
  }

  // ------------------------------------------------------------------ after joins
  private _endsOnUserMessage(tl: string): boolean {
    const rows = this.store.workingView(tl);
    return rows.length > 0 && rows[rows.length - 1].role === "user" && isCandidate(rows[rows.length - 1]);
  }

  private _runningNote(running: readonly string[]): string {
    const live: string[] = [];
    for (const c of running) {
      const skills = this.store
        .skillsFor(c)
        .map((k) => k.name)
        .filter((n) => !BUILTIN_SET.has(n));
      live.push(
        skills.length > 0
          ? `${this.shown(c)} (skills: ${skills.join(", ")})`
          : this.shown(c),
      );
    }
    return live.length > 0
      ? `Still running: ${live.join(", ")}.`
      : "No other branch of yours is still running.";
  }

  // ------------------------------------------------------------------ join event
  replied(tl: string): boolean {
    let answered = false;
    for (const r of this.store.workingView(tl)) {
      if (r.role === "user" && isCandidate(r)) {
        answered = false;
      } else if (
        r.role === "assistant" &&
        r.kind === "text" &&
        this.store.isDescendantOrSelf(r.owner_timeline, tl)
      ) {
        answered = true;
      }
    }
    return answered;
  }

  computeTrigger(child: string, reason: string): number | null {
    const rows = this.store.workingView(child);
    let lastUser: number | null = null;
    let answered = false;
    for (const r of rows) {
      if (r.role === "user" && isCandidate(r)) {
        lastUser = r.row_id;
        answered = false;
      } else if (
        r.role === "assistant" &&
        r.kind === "text" &&
        this.store.isDescendantOrSelf(r.owner_timeline, child)
      ) {
        answered = true;
      }
    }
    if (lastUser === null) {
      return null;
    }
    if (reason === "out_of_scope" || !answered) {
      return lastUser;
    }
    return null;
  }

  // ------------------------------------------------------------------ default join
  defaultJoinRows(src: string, child: string, trigger: number | null): number[] {
    const have = this.store.pointed(src);
    return this.store
      .workingView(child)
      .filter((r) => r.kind === "text" && !have.has(r.row_id) && r.row_id !== trigger)
      .map((r) => r.row_id);
  }

  mergeCall(child: string, closing: boolean): [RenderableRow, boolean] {
    const rows = this.store.view(child);
    let end = rows.length;
    while (end > 0 && rows[end - 1].kind === "tool_result") {
      end -= 1;
    }
    let start = end;
    while (start > 0 && rows[start - 1].role === "assistant") {
      start -= 1;
    }
    const merged = new Set<string>();
    for (const r of rows.slice(end)) {
      try {
        const data = JSON.parse(r.content) as Record<string, unknown>;
        if (data.content === MERGED && !data.not_run && typeof data.tool_use_id === "string") {
          merged.add(data.tool_use_id);
        }
      } catch {
        // ignore
      }
    }
    if (!closing) {
      for (const r of rows.slice(start, end)) {
        if (r.kind === "tool_use" && r.tool_name === GRAFT_TOOL_MERGE) {
          try {
            const parsed = JSON.parse(r.content) as { id?: string };
            if (parsed.id && merged.has(parsed.id)) {
              return [r, false];
            }
          } catch {
            // ignore
          }
        }
      }
    }
    const use = { id: `merge-${this.shown(child)}`, input: {} };
    const row: RenderableRow = {
      row_id: null,
      owner_timeline: child,
      role: "assistant",
      kind: "tool_use",
      tool_name: GRAFT_TOOL_MERGE,
      content: JSON.stringify(use),
      harness: 1,
    };
    return [row, true];
  }

  private _joinTail(
    src: string,
    rows: readonly number[],
    merge: RenderableRow,
    result: string,
    trigger: number | null,
  ): RenderableRow[] {
    const tail: RenderableRow[] = [];
    for (const r of rows) {
      const turn = this.store.turn(r);
      if (turn) {
        tail.push(turn);
      }
    }
    const mergeUse = JSON.parse(merge.content) as { id: string };
    tail.push(
      merge,
      Host._virtual(
        src,
        "user",
        "tool_result",
        JSON.stringify({ tool_use_id: mergeUse.id, content: result, is_error: false }),
      ),
    );
    if (trigger !== null) {
      const trigTurn = this.store.turn(trigger);
      if (trigTurn) {
        tail.push(trigTurn);
      }
    }
    return tail;
  }

  fitJoin(
    src: string,
    child: string,
    reason: string,
    opts: {
      rows: number[];
      merge: RenderableRow;
      trigger: number | null;
      running: readonly string[];
      closing?: readonly ToolResultRecord[];
    },
  ): [number[], string] {
    const { rows, merge, trigger, running, closing = [] } = opts;
    const name = this.shown(child);
    const focus = this.store.skillsFor(child).some((k) => k.name === "merge");
    const ran = reason === CANCELLED ? this.toolsRun(child, closing) : [];
    const runningNote = this._runningNote(running);
    const error = reason === "failed" ? (this.failures.get(child) ?? null) : null;
    this.failures.delete(child);
    const fullResult = mergeResult({
      name,
      reason,
      focus,
      ran,
      dropped: null,
      running: runningNote,
      empty: rows.length === 0,
      error,
    });
    if (this.windowTokens === null) {
      return [rows, fullResult];
    }
    const limit = Math.floor(this.windowTokens * JOIN_WINDOW_FRACTION);
    const base = this.store.workingView(src);
    let lastAssistant: number | null = null;
    for (let i = rows.length - 1; i >= 0; i--) {
      if (this.store.turn(rows[i])?.role === "assistant") {
        lastAssistant = rows[i];
        break;
      }
    }
    const tiers: Array<[number, number[], string]> = [[0, rows, fullResult]];
    if (lastAssistant !== null && !(rows.length === 1 && rows[0] === lastAssistant)) {
      tiers.push([
        1,
        [lastAssistant],
        mergeResult({
          name,
          reason,
          focus,
          ran,
          running: runningNote,
          empty: false,
          error,
          dropped:
            `Only your last reply there is above: the rest of what you did in ${name} did not fit in your ` +
            "context and stays in that branch's frozen timeline; say so if asked.",
        }),
      ]);
    }
    if (rows.length > 0) {
      tiers.push([
        2,
        [],
        mergeResult({
          name,
          reason,
          focus,
          ran,
          running: runningNote,
          empty: true,
          error,
          dropped:
            `What you did in ${name} did not fit in your context and stays in that branch's frozen ` +
            "timeline; say so if asked.",
        }),
      ]);
    }
    const before = compaction.estimateTokens(
      render([...base, ...this._joinTail(src, rows, merge, fullResult, trigger)]),
    );
    for (let i = 0; i < tiers.length; i++) {
      const [tier, kept, res] = tiers[i];
      const size = compaction.estimateTokens(
        render([...base, ...this._joinTail(src, kept, merge, res, trigger)]),
      );
      if (size <= limit || i === tiers.length - 1) {
        if (tier > 0) {
          this.joinFallbacks.push({ branch: child, tier, before, after: size });
          this.trace(
            `[${src}] join of ${child} is about ${before} tokens, over ${limit}: tier ${tier} keeps rows [${kept.join(",")}] (${size} tokens)`,
          );
        }
        return [kept, res];
      }
    }
    return [rows, fullResult];
  }

  defaultJoin(
    src: string,
    child: string,
    reason: string,
    trigger: number | null,
    running: readonly string[],
    closing: Record<string, [string, boolean]> | null = null,
  ): boolean {
    const applied = this.store.joinOutcome(child);
    if (applied !== null) {
      return applied === "committed";
    }
    const closed = closing !== null ? this._missingResults(child, closing) : [];
    const closes: Array<[string, string, Record<string, unknown>]> = closed.map((r) => [
      child,
      r.use.name ?? "",
      Host._resultBlock(r),
    ]);
    if (closes.length > 0) {
      this.trace(
        `[${src}] join of ${child} writes its close-out: [${closes.map((c) => String(c[2].tool_use_id)).join(", ")}]`,
      );
    }
    const [merge, implicit] = this.mergeCall(child, closes.length > 0);
    const pointed = this.store.pointed(src);
    const trig = trigger !== null && !pointed.has(trigger) ? trigger : null;
    const wanted = this.defaultJoinRows(src, child, trigger);
    const [rows, result] = this.fitJoin(src, child, reason, {
      rows: wanted,
      merge,
      trigger: trig,
      running,
      closing: closed,
    });
    const pending: RenderableRow[] = [
      ...this.store.view(src),
      ...this._joinTail(src, rows, merge, result, trig),
    ];
    const v = validate(pending, src, trig);
    const use = JSON.parse(merge.content) as { id: string; input: Record<string, unknown> };
    const written = implicit
      ? {
          use,
          result: { tool_use_id: use.id, content: MERGED, is_error: false },
        }
      : null;
    const tx = this.store.beginTx(src, "join", child);
    const sql = `DEFAULT JOIN ${child} reason=${reason} rows=[${rows.join(",")}] merge=${use.id}`;
    try {
      if (v.length > 0) {
        this.trace(`[${src}] default join invalid: ${v.join("; ")}; appending a note + trigger only`);
        const note = SKIPPED_NOTE.replace("{name}", this.shown(child)).replace(
          "{running}",
          this._runningNote(running),
        );
        this.store.commitJoin(src, child, [], {
          merge: null,
          implicit: written,
          result: null,
          note,
          trigger: trig,
          tx,
          status: "rolled_back",
          committedSql: null,
          scratch: { default: true, violations: v },
          closing: closes,
        });
        return false;
      }
      this.store.commitJoin(src, child, rows, {
        merge: implicit ? null : (merge.row_id as number),
        implicit: written,
        result: { tool_use_id: use.id, content: result, is_error: false },
        note: null,
        trigger: trig,
        tx,
        status: "committed",
        committedSql: sql,
        scratch: { default: true },
        closing: closes,
      });
    } catch (err) {
      this.store.endTx(tx, "failed", null, { default: true, error: described(err) });
      throw err;
    }
    this.trace(`[${src}] ${sql}`);
    return true;
  }

  private static _virtual(
    owner: string,
    role: TurnRole,
    kind: RenderableRow["kind"],
    content: string,
  ): RenderableRow {
    return {
      row_id: null,
      owner_timeline: owner,
      role,
      kind,
      tool_name: null,
      content,
      harness: 1,
    };
  }

  // ------------------------------------------------------------------ one-shot branch
  branchTurn(
    src: string,
    use: ToolUseLike,
  ): [ReturnType<Store["workingView"]>, ReturnType<Store["workingView"]>] | null {
    const rows = this.store.workingView(src);
    let at = -1;
    for (let i = rows.length - 1; i >= 0; i--) {
      if (rows[i].kind === "tool_use") {
        try {
          const parsed = JSON.parse(rows[i].content) as { id?: string };
          if (parsed.id === use.id) {
            at = i;
            break;
          }
        } catch {
          // ignore
        }
      }
    }
    if (at === -1) {
      return null;
    }
    let start = at;
    let end = at;
    while (start > 0 && rows[start - 1].role === "assistant") {
      start -= 1;
    }
    while (end + 1 < rows.length && rows[end + 1].role === "assistant") {
      end += 1;
    }
    const turn = rows.slice(start, end + 1).filter((r) => r.kind !== "thinking");
    const others = new Set<string>();
    for (const r of turn) {
      if (r.kind === "tool_use") {
        try {
          const parsed = JSON.parse(r.content) as { id?: string };
          if (parsed.id && parsed.id !== use.id) {
            others.add(parsed.id);
          }
        } catch {
          // ignore
        }
      }
    }
    const results: ReturnType<Store["workingView"]> = [];
    for (const r of rows.slice(end + 1)) {
      if (r.kind !== "tool_result") {
        break;
      }
      try {
        const parsed = JSON.parse(r.content) as { tool_use_id?: string };
        if (parsed.tool_use_id && others.has(parsed.tool_use_id)) {
          results.push(r);
        }
      } catch {
        // ignore
      }
    }
    return [turn, results];
  }

  resolveMessages(
    src: string,
    items: readonly number[],
    exclude: ReadonlySet<number>,
  ): [number[], string[]] {
    const view = this.store.workingView(src);
    const byId = new Map(view.map((r) => [r.row_id, r]));
    const order = new Map(view.map((r, i) => [r.row_id, i]));
    const out: number[] = [];
    const problems: string[] = [];
    for (const x of items) {
      const r = byId.get(x);
      if (!r) {
        problems.push(
          `row ${formatRowId(x)} is not in your conversation; point only at messages you hold`,
        );
      } else if (exclude.has(x)) {
        continue;
      } else if (r.withdrawn) {
        problems.push(WITHDRAWN_SEED.replace("{row}", String(x)));
      } else if (r.kind !== "text") {
        problems.push(`row ${x} is a tool call or tool result, not a message`);
      } else if (r.harness) {
        problems.push(`row ${x} is a harness note, not a message`);
      } else {
        out.push(x);
      }
    }
    const unique = [...new Set(out)].sort((a, b) => (order.get(a) ?? 0) - (order.get(b) ?? 0));
    return [unique, problems];
  }

  messageIndex(src: string, exclude: ReadonlySet<number>): string {
    const rows = this.store
      .workingView(src)
      .filter((r) => isCandidate(r) && !exclude.has(r.row_id));
    const lines = ["Your messages (row id, role: start of the text):"];
    if (rows.length > INDEX_ROWS) {
      lines.push(`  (${rows.length - INDEX_ROWS} earlier messages not shown)`);
    }
    for (const r of rows.slice(-INDEX_ROWS)) {
      const snippet = r.content.replace(/\s+/g, " ").trim().slice(0, INDEX_CHARS);
      lines.push(`  ${r.row_id} ${r.role}: ${snippet}`);
    }
    return lines.join("\n");
  }

  taskOf(skills: readonly string[]): string {
    const stmt = this.store.db.prepare("SELECT description FROM skills WHERE name=?");
    const said = skills.map((name) => {
      const row = stmt.get(name) as { description: string } | undefined;
      return row ? `${name} (${row.description})` : name;
    });
    return `the part of the latest user request covered by: ${said.join("; ")}`;
  }

  async seedWithActor(
    src: string,
    skills: readonly string[],
    fallback: readonly number[],
    exclude: ReadonlySet<number>,
  ): Promise<[number[], Record<string, unknown>]> {
    const view = this.store.workingView(src);
    const cands: SeederCandidate[] = view
      .filter((r) => isCandidate(r) && !exclude.has(r.row_id))
      .map((r) => ({ row_id: r.row_id, role: r.role, text: r.content }));
    const users = cands.filter((c) => c.role === "user");
    const trigger = users.length > 0 ? users[users.length - 1].row_id : null;
    const trigText = users.length > 0 ? users[users.length - 1].text : "";
    const envThreshold = Number.parseFloat(process.env.GRAFT_SEED_THRESHOLD ?? "0.4");
    const threshold = Number.isFinite(envThreshold) ? envThreshold : 0.4;
    const task = this.taskOf(skills);
    const d: SeederResult =
      cands.length > 0 && this.seeder
        ? await this.seeder.score(task, cands, trigText)
        : { scores: {}, error: "no candidates" };

    const record: Record<string, unknown> = {
      seeder: this.seeder?.name ?? "custom",
      model: d.model ?? null,
      threshold,
      scores: Object.fromEntries(
        Object.entries(d.scores).map(([k, v]) => [k, Number(v.toFixed(4))]),
      ),
      latency: d.latency ?? 0,
      input_tokens: d.inputTokens ?? 0,
      requests: d.requests ?? 0,
      truncated: d.truncated ?? false,
      error: d.error ?? null,
      candidates: cands.map((c) => c.row_id),
      task,
    };

    let seed: number[];
    if (d.error) {
      seed = [...fallback];
      record.fallback = "messages";
    } else {
      const chosen = new Set<number>();
      for (const [k, p] of Object.entries(d.scores)) {
        if (p >= threshold) {
          chosen.add(Number(k));
        }
      }
      if (trigger !== null) {
        chosen.add(trigger);
      }
      const order = cands.map((c) => c.row_id);
      seed = order.filter((rid) => chosen.has(rid));
      if (seed.length > 0 && this.store.turn(seed[0])?.role !== "user") {
        const firstIdx = order.indexOf(seed[0]);
        const earlier = cands.slice(0, firstIdx).reverse();
        const lead = earlier.find((c) => c.role === "user")?.row_id ?? null;
        if (lead !== null) {
          seed.unshift(lead);
          record.added_lead_user_row = lead;
        }
      }
      record.fallback = null;
    }
    record.selected = seed;
    this.seederLog.push(record);
    return [seed, record];
  }

  drawNames(entries: readonly BranchEntry[]): string[] {
    const taken = new Set(this.store.names(this.sessionId));
    for (const e of entries) {
      if (e.name !== null) {
        taken.add(e.name);
      }
    }
    const out: string[] = [];
    for (const e of entries) {
      if (e.name !== null) {
        out.push(e.name);
        continue;
      }
      let picked: string | null = null;
      for (let i = 0; i < MAX_NAME_DRAWS; i++) {
        const candidate = this.names();
        if (typeof candidate !== "string" || !GRAFT_ID.test(candidate)) {
          throw new Error(NOT_A_DRAWN_ID.replace("{got}", echo(candidate)));
        }
        if (!taken.has(candidate)) {
          picked = candidate;
          break;
        }
      }
      if (picked === null) {
        throw new Error(NO_FREE_ID.replace("{draws}", String(MAX_NAME_DRAWS)));
      }
      taken.add(picked);
      out.push(picked);
    }
    return out;
  }

  async branchCall(
    src: string,
    use: ToolUseLike,
    store = false,
    cancels: Cancel | null = null,
  ): Promise<BranchResult> {
    const [children, focus, text] = await this.machines.ask<BranchResult>(
      src,
      "branch_request",
      (reply) => new Branch({ use, reply, store, cancels }),
    );
    if (text instanceof Unwritten && store) {
      this._storeResults(src, [{ use, content: text.toString(), isError: true }]);
    }
    return [children, focus, text];
  }

  async prepareBranch(
    src: string,
    branch: Branch,
    signal: AbortSignal,
  ): Promise<Prepared | string> {
    const txs: number[] = [];
    try {
      const prepared = await this._prepareBranch(src, branch.use, txs, signal);
      if (typeof prepared === "string") {
        getMetrics().forkCount.add(
          1,
          sanitizeAttributes({ "graft.outcome": "refused" }),
        );
        return prepared;
      }
      const [batch, pairs, names, wake, canFork] = prepared;
      return { pairs, data: batch, names, wake, canFork };
    } catch (err) {
      if (signal.aborted || err instanceof CancelledError) {
        this._rollBack(src, txs, { args: branch.use.input, error: "cancelled" });
        throw err;
      }
      const errText = described(err);
      this._rollBack(src, txs, { args: branch.use.input, error: errText });
      this.trace(`[${src}] branch refused: internal error: ${errText}`);
      return `${GRAFT_TOOL_FORK} refused; no branch was started: internal error (${errText}).\nCall ${GRAFT_TOOL_FORK} once more.`;
    }
  }

  rollBackBranch(src: string): void {
    this._rollBack(src, this.store.openTxs(src, "branch"), {
      error: "the turn ended while the call was prepared",
    });
    this.trace(`[${src}] branch not executed: the turn ended while it was prepared`);
  }

  private _rollBack(src: string, txs: number[], scratch: Record<string, unknown>): void {
    if (txs.length === 0) {
      txs.push(this.store.beginTx(src, "branch"));
    }
    for (const tx of txs) {
      if (this.store.txStatus(tx) === "open") {
        this.store.endTx(tx, "rolled_back", null, scratch);
      }
    }
  }

  refuseBranch(src: string, branch: Branch, why: string, error: unknown | null): string {
    const batch = branch.data as BranchBatch;
    const detail = error !== null ? `internal error (${described(error)})` : why;
    this._rollBack(src, batch.txs, { refused: detail });
    this.trace(`[${src}] branch refused: ${detail}`);
    getMetrics().forkCount.add(
      1,
      sanitizeAttributes({ "graft.outcome": "refused" }),
    );
    return `${GRAFT_TOOL_FORK} refused; no branch was started: ${detail}.\nCall ${GRAFT_TOOL_FORK} once more.`;
  }

  private _resolveBranchSkills(requested: readonly string[], focus: boolean): [string[], boolean] {
    const linked = [...requested];
    const seen = new Set(linked);
    if (this.alwaysGrantSearch && !seen.has("search") && this.store.skillNames().includes("search")) {
      linked.push("search");
      seen.add("search");
    }
    let canFork = false;
    while (true) {
      const caps = linked.filter((s) => !BUILTIN_SET.has(s) && s !== "search");
      const exclude = new Set([...seen, ...BUILTIN]);
      const rawChildren = this.store.childrenOf(caps, exclude);
      const children =
        this.catalogSkills !== null
          ? rawChildren.filter((c) => this.catalogSkills!.has(c))
          : rawChildren;
      if (children.length === 0) {
        break;
      }
      if (this.minBranchSkillsToFork !== null && children.length >= this.minBranchSkillsToFork) {
        canFork = true;
        break;
      }
      for (const c of children) {
        linked.push(c);
        seen.add(c);
      }
    }
    if (canFork) {
      linked.push("fork");
    }
    linked.push(focus ? "merge" : "detached");
    return [linked, canFork];
  }

  private async _prepareBranch(
    src: string,
    use: ToolUseLike,
    txs: number[],
    signal: AbortSignal,
  ): Promise<
    | string
    | [
        BranchBatch,
        Array<[string, boolean]>,
        Record<string, string>,
        Record<string, boolean>,
        Record<string, boolean>,
      ]
  > {
    const [entries, shape] = branchEntries(use.input);
    const ids = this.store.nextBranchIds(entries.length, this.sessionId);
    for (const c of ids) {
      txs.push(this.store.beginTx(src, "branch", c));
    }
    const pairs: Array<[string, boolean]> = ids.map((child, i) => [child, entries[i].focus]);
    const used = this.store.names(this.sessionId);
    const given = entries
      .filter((e) => e.name !== null && used.has(e.name))
      .map(
        (e) =>
          `${e.label}: id ${echo(e.name)} is already used in this conversation; ids are never reused`,
      );
    const turn = this.branchTurn(src, use);
    const [turnRows, otherResults] = turn ?? [[], []];
    const exclude = new Set(turnRows.map((r) => r.row_id));
    const resolved = entries.map((e) => this.resolveMessages(src, e.messages, exclude));
    let seeds: number[][] = resolved.map(([seed]) => seed);
    const pointed: string[][] = resolved.map(([, probs]) => probs);
    let decisions: Array<Record<string, unknown> | null> = entries.map(() => null);

    if (
      this.seeder !== null &&
      shape.length === 0 &&
      given.length === 0 &&
      !pointed.some((p) => p.length > 0)
    ) {
      if (signal.aborted) {
        throw new CancelledError("aborted during seeding");
      }
      const seeded = await Promise.all(
        entries.map((e, i) => this.seedWithActor(src, e.skills, seeds[i], exclude)),
      );
      seeds = seeded.map(([seed]) => seed);
      decisions = seeded.map(([, d]) => d);
    }

    const withdrawn = new Set(
      this.store
        .view(src)
        .filter((r) => Boolean(r.withdrawn))
        .map((r) => r.row_id),
    );
    const perEntry: string[][] = [];
    for (let i = 0; i < entries.length; i++) {
      const child = ids[i];
      const e = entries[i];
      const seed = seeds[i];
      const problems = pointed[i];
      const v: string[] = [
        ...problems,
        ...seed
          .filter((r) => withdrawn.has(r))
          .map((r) => WITHDRAWN_SEED.replace("{row}", String(r))),
        ...checkSkillLink(this.store, src, e.skills, {
          allowEmptySkills: this.allowEmptySkills,
          catalogSkills: this.catalogSkills,
        }),
      ];
      const rows: RenderableRow[] = [];
      for (const r of seed) {
        const t = this.store.turn(r);
        if (t) {
          rows.push(t);
        }
      }
      rows.push(...turnRows, ...otherResults);
      if (turn !== null) {
        rows.push(
          Host._virtual(
            child,
            "user",
            "tool_result",
            JSON.stringify({ tool_use_id: use.id, content: "", is_error: false }),
          ),
        );
      }
      if (rows.length > 0) {
        v.push(...validate(rows, child));
      } else {
        v.push("it would start from nothing: point it at the messages it needs");
      }
      perEntry.push(v);
    }

    const scratch: Array<Record<string, unknown>> = entries.map((e, i) => {
      const sc: Record<string, unknown> = {
        args: e.raw,
        name: e.name,
        seed: seeds[i],
        violations: perEntry[i],
        batch: ids,
        focus: e.focus,
      };
      if (decisions[i] !== null) {
        sc.seeder = decisions[i];
      }
      return sc;
    });

    const violations: string[] = [
      ...shape,
      ...given,
      ...entries.flatMap((e, i) => perEntry[i].map((x) => `${e.label}: ${x}`)),
    ];
    // Co-existing with a host (Pi), main forks one branch as `current`: `detached` is for two or
    // more branches at once. A detached branch's own children are detached by necessity.
    const coexist = this.baseTools.length > 0 || this.allowEmptySkills;
    if (coexist && this.store.timeline(src)?.source_id == null && entries.length === 1 && !entries[0].focus) {
      violations.push(LONE_DETACHED);
    }

    if (violations.length === 0 && this.beforeFork !== null) {
      const totalBranchesRow = this.store.db
        .prepare(
          "SELECT COUNT(*) AS n FROM timelines WHERE source_id IS NOT NULL AND session_id=?",
        )
        .get(this.sessionId) as { n: number };
      const liveBranches = Object.values(this.machines.timelines).reduce(
        (acc, m) => acc + Object.keys(m.grafts.live).length,
        0,
      );
      const ctx: ForkContext = {
        source: src,
        entries: [...entries],
        seeds: seeds.map((s) => [...s]),
        forksThisMessage: this._forksThisMessage(src),
        liveBranches,
        totalBranches: totalBranchesRow.n,
        store: this.store,
        metadata: this._activeMetadata(src),
      };
      const decision = await this.beforeFork(ctx);
      if (typeof decision === "string") {
        if (decision.trim()) {
          violations.push(decision.trim());
        }
      } else if (Array.isArray(decision)) {
        for (const item of decision) {
          const text = String(item).trim();
          if (text) {
            violations.push(text);
          }
        }
      }
    }

    if (violations.length > 0) {
      for (let i = 0; i < txs.length; i++) {
        this.store.endTx(txs[i], "rolled_back", null, {
          ...scratch[i],
          batch_violations: violations,
        });
      }
      if (txs.length === 0) {
        this.store.endTx(this.store.beginTx(src, "branch"), "rolled_back", null, {
          violations,
        });
      }
      this.trace(`[${src}] branch refused: ${violations.join("; ")}`);
      const hasPointed = pointed.some((p) => p.length > 0);
      const index = hasPointed ? `\n${this.messageIndex(src, exclude)}` : "";
      const shown =
        violations.length > MAX_PROBLEMS
          ? [
              ...violations.slice(0, MAX_PROBLEMS),
              `and ${violations.length - MAX_PROBLEMS} more`,
            ]
          : violations;
      return (
        `${GRAFT_TOOL_FORK} refused; no branch was started:\n- ` +
        shown.join("\n- ") +
        `\nFix the branches and call ${GRAFT_TOOL_FORK} once more.` +
        index
      );
    }

    const drawnNames = this.drawNames(entries);
    drawnNames.forEach((name, i) => {
      scratch[i].name = name;
    });
    const turnIds = [...turnRows, ...otherResults].map((r) => r.row_id);
    const parentName = this.store.nameOf(src);
    const resolvedSkills = entries.map((e) => this._resolveBranchSkills(e.skills, e.focus));
    const grafts: Graft[] = entries.map((e, i) => {
      const child = ids[i];
      const seed = seeds[i];
      const name = drawnNames[i];
      const [linked] = resolvedSkills[i];
      return {
        child,
        seed,
        skills: linked,
        focus: e.focus,
        name,
        turn: turn !== null ? turnIds : [],
        result:
          turn === null
            ? null
            : {
                tool_use_id: use.id,
                is_error: false,
                content: forkResult({
                  name,
                  focus: e.focus,
                  skills: linked.filter((s) => !BUILTIN_SET.has(s)),
                  reason: e.reason,
                  parentName,
                }),
              },
      };
    });

    const parts: string[] = [];
    const audits: Array<[number, string, Record<string, unknown>]> = [];
    for (let i = 0; i < grafts.length; i++) {
      const g = grafts[i];
      const mode = g.focus ? "FOCUS" : "BACKGROUND";
      audits.push([
        txs[i],
        `BRANCH ${g.child} NAME ${g.name} ${mode} SEED [${g.seed.join(",")}] TURN [${(g.turn ?? []).join(",")}] SKILLS [${g.skills.join(",")}]`,
        scratch[i],
      ]);
      parts.push(
        `${g.name} (${g.focus ? "current" : "detached, running"}; skills [${g.skills.join(", ")}])`,
      );
    }

    const batch: BranchBatch = {
      grafts,
      audits,
      text: `forked -> ${parts.join(", ")}`,
      txs: [...txs],
    };

    const nameMap: Record<string, string> = {};
    const wakeMap: Record<string, boolean> = {};
    const canForkMap: Record<string, boolean> = {};
    for (let i = 0; i < ids.length; i++) {
      nameMap[ids[i]] = drawnNames[i];
      wakeMap[ids[i]] = entries[i].wake;
      const steps = entries[i].steps;
      if (steps !== null) {
        this.stepLimits.set(ids[i], steps);
      } else {
        this.stepLimits.delete(ids[i]);
      }
      canForkMap[ids[i]] = resolvedSkills[i][1];
    }

    return [batch, pairs, nameMap, wakeMap, canForkMap];
  }
}
