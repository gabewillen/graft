/**
 * Shared data types, constants, host interfaces, and grouped sub-state for pi-graft's HSMs.
 *
 * Faithful TypeScript port of `graft/machine/types.py`.
 */

import type { Deferred } from "./plumbing.js";

export const CANCELLED = "cancelled"; // the join reason of a cancelled graft: set by the harness only
export const MAX_JOIN_ATTEMPTS = 3; // join commit retries at successive commit points before abandoning
export const MAX_STOP_ATTEMPTS = 3; // stops tried for one unwanted background graft before giving up
export const MAX_WRITE_ATTEMPTS = 3; // event-log write retries before waiting for the next session event
export const MAX_LOST = 64; // cap on kept scribe failures waiting for a consumer

export const HEAD = 0;
export const NONE_YET = 0;
export const STATE_HEAD = 2;

export const RETURNED = "message_returned";
export const MESSAGES = ["user_message", RETURNED] as const;
export const REQUESTS = ["turn_request", "drain_request", "join", "user_message", "driven_done"] as const;

export const CLOSED_TEXT = "the agent was closed before this request finished";
export const a2a_SUBMITTED = "TASK_STATE_SUBMITTED";
export const a2a_WORKING = "TASK_STATE_WORKING";
export const a2a_INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED";
export const a2a_COMPLETED = "TASK_STATE_COMPLETED";
export const a2a_FAILED = "TASK_STATE_FAILED";
export const a2a_CANCELED = "TASK_STATE_CANCELED";

export type TimelineRole = "original" | "focus" | "background";

export interface ToolUseLike {
  id: string;
  name?: string;
  input?: unknown;
  [key: string]: unknown;
}

export class TransitionRefused extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TransitionRefused";
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export class CancelledError extends Error {
  constructor(message = "cancelled") {
    super(message);
    this.name = "CancelledError";
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

/**
 * A branch call's refusal by a timeline that is not running (its audit and result row are the
 * caller's to write: no step of this machine wrote them).
 */
export class Unwritten {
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

  includes(search: string): boolean {
    return this.text.includes(search);
  }
}

/**
 * An activity raised a non-Error failure: wrapped as an Error so hsm dispatches `hsm/error`
 * and the state handles it.
 */
export class Aborted extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "Aborted";
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

/** A join event waiting on its source: who, why, and the user message it hands back. */
export interface QueuedJoin {
  readonly child: string;
  readonly reason: string;
  readonly trigger: number | null;
  readonly closing?: Record<string, [string, boolean]> | null;
  readonly repliedCleanly?: boolean; // focus graft ended via plain reply (no explicit merge(), not failed/withdrawn)
}

export function makeQueuedJoin(
  child: string,
  reason: string,
  trigger: number | null = null,
  closing: Record<string, [string, boolean]> | null = null,
  repliedCleanly = false,
): QueuedJoin {
  return { child, reason, trigger, closing, repliedCleanly };
}

/** How a run of the model loop goes. */
export interface Mode {
  readonly name: string;
  readonly answers: boolean;
  readonly user: boolean;
  readonly about: readonly string[];
}

export function makeMode(
  name: string,
  opts: { answers?: boolean; user?: boolean; about?: readonly string[] } = {},
): Mode {
  return {
    name,
    answers: opts.answers ?? false,
    user: opts.user ?? false,
    about: opts.about ? [...opts.about] : [],
  };
}

export const TURN: Mode = makeMode("turn", { user: true });

/** How a run of the model loop ended: replied, empty, join, or exhausted. */
export interface RunOutcome {
  readonly kind: string;
  readonly reason?: string | null;
}

export function makeRunOutcome(kind: string, reason: string | null = null): RunOutcome {
  return { kind, reason };
}

/** A branch call the harness has seeded and validated. */
export interface Prepared {
  readonly pairs: Array<[string, boolean]>;
  readonly data: unknown;
  readonly names?: Record<string, string> | null;
  readonly wake?: Record<string, boolean> | null;
  readonly canFork?: Record<string, boolean> | null;
}

/**
 * One user's message (a host's SendMessage): owned by the original's machine until answered
 * or withdrawn, and until its task is terminal (`call_done`).
 */
export class Request {
  readonly id: number;
  readonly text: string;
  readonly reply: Deferred<unknown>;
  row: number | null;
  task: string | null;
  metadata: Record<string, unknown>;

  constructor(opts: {
    id: number;
    text: string;
    reply: Deferred<unknown>;
    row?: number | null;
    task?: string | null;
    metadata?: Record<string, unknown>;
  }) {
    this.id = opts.id;
    this.text = opts.text;
    this.reply = opts.reply;
    this.row = opts.row ?? null;
    this.task = opts.task ?? null;
    this.metadata = opts.metadata ? { ...opts.metadata } : {};
  }
}

/** A graft of a committed branch call, to be made in `spawning`. */
export interface GraftPlan {
  readonly child: string;
  readonly focus: boolean;
  readonly waiters: Waiter[];
  readonly answering: Request | null;
  readonly madeFor: readonly Request[];
  readonly canFork: boolean;
}

/** A caller waiting for a timeline to come to rest. */
export class Waiter {
  reply: Deferred<unknown>;
  user: boolean;
  error: unknown | null;
  request: Request | null;

  constructor(opts: {
    reply: Deferred<unknown>;
    user: boolean;
    error?: unknown | null;
    request?: Request | null;
  }) {
    this.reply = opts.reply;
    this.user = opts.user;
    this.error = opts.error ?? null;
    this.request = opts.request ?? null;
  }
}

export type BranchResult = [string[] | null, string | null, string | Unwritten];

/** A branch call put to the original's machine as the model made it. */
export class Branch {
  use: ToolUseLike;
  reply: Deferred<BranchResult>;
  store: boolean;
  cancels: Cancel | null;
  pairs: Array<[string, boolean]>;
  data: unknown;
  names: Record<string, string>;
  wake: Record<string, boolean>;
  canFork: Record<string, boolean>;

  constructor(opts: {
    use: ToolUseLike;
    reply: Deferred<BranchResult>;
    store?: boolean;
    cancels?: Cancel | null;
    pairs?: Array<[string, boolean]>;
    data?: unknown;
    names?: Record<string, string>;
    wake?: Record<string, boolean>;
    canFork?: Record<string, boolean>;
  }) {
    this.use = opts.use;
    this.reply = opts.reply;
    this.store = opts.store ?? false;
    this.cancels = opts.cancels ?? null;
    this.pairs = opts.pairs ? [...opts.pairs] : [];
    this.data = opts.data ?? null;
    this.names = opts.names ? { ...opts.names } : {};
    this.wake = opts.wake ? { ...opts.wake } : {};
    this.canFork = opts.canFork ? { ...opts.canFork } : {};
  }
}

export class CancelCall {
  use: ToolUseLike;
  ids: string[];
  problems: string[];

  constructor(opts: { use: ToolUseLike; ids: string[]; problems?: string[] }) {
    this.use = opts.use;
    this.ids = [...opts.ids];
    this.problems = opts.problems ? [...opts.problems] : [];
  }
}

export type CancelResult = Array<[string, boolean]> | string;

export class Cancel {
  calls: CancelCall[];
  reply: Deferred<CancelResult>;

  constructor(opts: { calls: CancelCall[]; reply: Deferred<CancelResult> }) {
    this.calls = opts.calls;
    this.reply = opts.reply;
  }
}

/** A host tool call its run asks its machine to make (activity of `calling`). */
export class ToolCall {
  use: ToolUseLike;
  reply: Deferred<void>;
  interrupted: string;
  cancelled: string;
  failed: string;

  constructor(opts: {
    use: ToolUseLike;
    reply: Deferred<void>;
    interrupted: string;
    cancelled?: string;
    failed?: string;
  }) {
    this.use = opts.use;
    this.reply = opts.reply;
    this.interrupted = opts.interrupted;
    this.cancelled = opts.cancelled ?? "interrupted by the tool: it may have acted";
    this.failed = opts.failed ?? "failed after it was invoked: it may have acted";
  }
}

/** A host's message for the session (`submit`). */
export class Submission {
  task: string;
  followUp: boolean;
  message: Record<string, unknown>;
  request: Request;

  constructor(opts: {
    task: string;
    followUp: boolean;
    message: Record<string, unknown>;
    request: Request;
  }) {
    this.task = opts.task;
    this.followUp = opts.followUp;
    this.message = opts.message;
    this.request = opts.request;
  }
}

/** The session's record of an open task. */
export class TaskRecord {
  state: string;
  requests: Record<number, string>;
  failed: boolean;
  reply: Record<string, unknown> | null;

  constructor(opts: {
    state: string;
    requests: Record<number, string>;
    failed?: boolean;
    reply?: Record<string, unknown> | null;
  }) {
    this.state = opts.state;
    this.requests = { ...opts.requests };
    this.failed = opts.failed ?? false;
    this.reply = opts.reply ?? null;
  }
}

/** A timeline that holds the conversation came to rest. */
export interface Rested {
  readonly tl: string;
  readonly answered: ReadonlyArray<readonly [number, string | null]>;
  readonly owed: ReadonlySet<string> | null;
}

export interface RecoverArgs {
  tl: string;
  known: Record<string, [string, boolean]>;
  closeCalls: boolean;
  viewers: string[];
  rows: number[];
  cancels: Array<[CancelCall, Record<string, string>]>;
}

// ------------------------------------------------------------------ grouped Timeline sub-state

/** User requests, waiters, and withdrawal tracking for a timeline. */
export class RequestState {
  inbox: Request[] = [];
  request: Request | null = null;
  waiters: Waiter[];
  answering: Request | null;
  answered = false;
  withdrawn: Set<number>;
  returned: Request[] = [];
  wokenFor: Request[] = [];
  unmarked: number[] = [];

  constructor(opts: {
    waiters?: Waiter[];
    answering?: Request | null;
    withdrawn?: Iterable<number>;
  } = {}) {
    this.waiters = opts.waiters ? [...opts.waiters] : [];
    this.answering = opts.answering ?? null;
    this.withdrawn = new Set(opts.withdrawn ?? []);
  }
}

/** Child grafts owned by this timeline (original or depth-N parent). */
export class GraftState {
  live: Record<string, boolean> = {}; // child -> focus, until join applied
  made: Record<string, boolean> = {}; // every child ever made -> focus
  wake: Record<string, boolean> = {}; // child -> whether main wants to wake after clean reply
  requests: Record<string, readonly Request[]> = {}; // bg child -> owning requests
  focus: string | null = null;
  stoppedUnwanted: Set<string> = new Set();
  stopAttempts: Record<string, number> = {};
  stopsTold: Set<string> = new Set();
}

/** Join queue (source) and join lifecycle (graft). */
export class JoinState {
  queue: QueuedJoin[] = [];
  hold = false;
  attempts: Record<string, number> = {};
  news: Array<[string, string]> = [];
  needsWake = false; // source: whether any join in this drain requires waking main
  endsOnRequest = false;
  joinReason = "done"; // focus graft: decided on entry of handing_back
  repliedCleanly = false; // focus graft: ended via plain reply (no explicit merge())
  quietHandback = false; // focus graft: handing back quietly after a clean child reply with wake=false
  reason = ""; // background graft: join reason while recording
  closeFirst = false; // background graft: close open calls before recording join
  forced: Deferred<unknown> | null = null;
  watchers: Array<Deferred<unknown>> = [];
  unclosed: Record<string, [string, boolean]> | null = null;
}

/** In-flight step state: branch, cancel, host tool call, and deferred store close-out. */
export class StepState {
  branch: Branch | null = null;
  branchText = "";
  spawnPlan: GraftPlan[] = [];
  rejection = "";
  handing: Branch | null = null;
  spawnedIds: string[] = [];
  spawnError: unknown | null = null;
  cancel: Cancel | null = null;
  toCheck: string[] = [];
  pending: Set<string> = new Set();
  outcomes: Record<string, string> = {};
  claims: Record<string, number> = {};
  claimsNext: Array<[number, string]> = [];
  tool: ToolCall | null = null;
  unstored: Record<string, [string, boolean]> = {};
  unreported: Array<[string, string[], unknown, string | null]> = [];
  reported: unknown | null = null;
  closeOut: RecoverArgs[] = [];
}

// ------------------------------------------------------------------ Scribe action union

export type ScribeAction =
  | { method: "mirror"; tl: string; status: string }
  | {
      method: "report";
      kind: string;
      src: string | null;
      branches: string[];
      error: unknown;
      quiet: boolean;
      background: boolean;
      fails?: readonly string[];
    }
  | { method: "flush" }
  | { method: "trace"; text: string }
  | { method: "traceLine"; text: string }
  | { method: "graftFailed"; tl: string; error: unknown }
  | { method: "markWithdrawn"; timelines: string[]; rows: number[] }
  | { method: "closeToolUses"; tl: string; known: Record<string, [string, boolean]> };

export type ScribeNote = readonly [ScribeAction, unknown | null];

// ------------------------------------------------------------------ Host callback interfaces

export interface ScribeHost {
  mirror(tl: string, status: string): void;
  report(
    kind: string,
    src: string | null,
    branches: string[],
    error: unknown,
    quiet: boolean,
    background: boolean,
    fails?: readonly string[],
  ): [string | null, readonly string[]];
  flush(): void;
  trace(text: string): void;
  traceLine(text: string): void;
  graftFailed(tl: string, error: unknown): void;
  markWithdrawn(timelines: string[], rows: number[]): void;
  closeToolUses(tl: string, known: Record<string, [string, boolean]>): void;
}

export interface SessionHost {
  appendEvents(events: Array<[number, Record<string, unknown>]>): number;
  report(
    kind: string,
    src: string | null,
    branches: string[],
    error: unknown,
    quiet: boolean,
    background: boolean,
    fails?: readonly string[],
  ): [string | null, readonly string[]];
}

export interface TimelineHost {
  runBusy(
    tl: string,
    kind: TimelineRole,
    woken: Array<[string, string]> | null,
    tasks: readonly string[],
    signal: AbortSignal,
  ): Promise<RunOutcome>;
  runBackground(tl: string, signal: AbortSignal): Promise<RunOutcome>;
  mirror(tl: string, status: string): void;
  report(
    kind: string,
    src: string | null,
    branches: string[],
    error: unknown,
    quiet: boolean,
    background: boolean,
    fails?: readonly string[],
  ): [string | null, readonly string[]];
  graftFailed(tl: string, error: unknown): void;
  beginRequest(tl: string, text: string): number;
  markWithdrawn(timelines: string[], rows: number[]): void;
  prepareBranch(src: string, branch: Branch, signal: AbortSignal): Promise<Prepared | string>;
  rollBackBranch(src: string): void;
  commitBranch(src: string, branch: Branch): string;
  refuseBranch(src: string, branch: Branch, why: string, error: unknown | null): string;
  storeResult(tl: string, use: ToolUseLike, content: string, isError: boolean): void;
  callTool(tl: string, use: ToolUseLike, signal: AbortSignal): Promise<[string, boolean]>;
  closeToolUses(tl: string, known: Record<string, [string, boolean]>): void;
  recordJoin(child: string, reason: string): void;
  applyJoin(src: string, join: QueuedJoin, running: string[]): [boolean, boolean];
  cancelText(call: CancelCall, outcomes: Record<string, string>): [string, boolean];
  joinOf(tl: string, reason: string, focus?: boolean): QueuedJoin;
  abandonBranch(src: string, grafts: string[]): void;
  recover(
    tl: string,
    known: Record<string, [string, boolean]>,
    closeCalls: boolean,
    viewers: string[],
    rows: number[],
    cancels: Array<[CancelCall, Record<string, string>]>,
  ): void;
}

/** What the machines need from the harness: I/O only, always called from an activity. */
export interface Host extends ScribeHost, SessionHost, TimelineHost {}
