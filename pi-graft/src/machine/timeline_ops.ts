/**
 * Timeline instance, domain rules, guards, sync I/O helpers, and transition effects.
 *
 * Faithful TypeScript port of `graft/machine/timeline_ops.py` on `@stateforward/hsm.ts`.
 */

import * as hsm from "@stateforward/hsm.ts";
import {
  getMetrics,
  sanitizeAttributes,
  type JoinReason as TelemetryJoinReason,
  type TimelineKind as TelemetryTimelineKind,
} from "../telemetry.js";
import {
  Deferred,
  described,
  failDeferred,
  forward,
  resolveDeferred,
  sendNote,
  sendSelf,
  sendSession,
  type ActivityTracked,
  type HsmContext,
  type HsmEvent,
  type MachineAware,
  type MirroredTimeline,
} from "./plumbing.js";
import {
  CANCELLED,
  GraftState,
  HEAD,
  JoinState,
  MAX_JOIN_ATTEMPTS,
  MAX_STOP_ATTEMPTS,
  NONE_YET,
  RETURNED,
  Request,
  RequestState,
  StepState,
  TURN,
  TransitionRefused,
  Unwritten,
  Waiter,
  makeMode,
  makeQueuedJoin,
  type Branch,
  type Cancel,
  type GraftPlan,
  type Mode,
  type Prepared,
  type QueuedJoin,
  type RecoverArgs,
  type Rested,
  type RunOutcome,
  type TimelineHost,
  type TimelineRole,
  type ToolCall,
  type ToolUseLike,
} from "./types.js";

export interface TimelineMachines {
  host: TimelineHost;
  session: hsm.Instance | null;
  scribe: hsm.Instance | null;
  timelines: Record<string, Timeline>;
}

interface TrackedActivity {
  ctx: HsmContext;
  done: Promise<void>;
}

function toTelemetryTimelineKind(role: TimelineRole): TelemetryTimelineKind {
  if (role === "original") return "main";
  if (role === "focus") return "current";
  return "detached";
}

function toTelemetryJoinReason(reason: string): TelemetryJoinReason {
  if (
    reason === "done" ||
    reason === "out_of_scope" ||
    reason === "failed" ||
    reason === "cancelled"
  ) {
    return reason;
  }
  return "done";
}

/** State machine instance for the original timeline, a focus graft, or a background graft. */
export class Timeline
  extends hsm.Instance
  implements MachineAware, ActivityTracked, MirroredTimeline
{
  readonly machines: TimelineMachines;
  readonly host: TimelineHost;
  readonly timelineId: string;
  readonly sourceId: string | null;
  readonly kind: TimelineRole;
  readonly canFork: boolean;
  readonly held: boolean;
  mode: Mode = TURN;
  readonly madeFor: readonly Request[];
  closing = false;
  final = false;
  closed = false;
  ended = "";

  req: RequestState;
  grafts: GraftState;
  joins: JoinState;
  step: StepState;

  private readonly activeActivities: Set<TrackedActivity> = new Set();

  constructor(opts: {
    machines: TimelineMachines;
    timelineId: string;
    sourceId: string | null;
    kind: TimelineRole;
    held?: boolean;
    waiters?: Waiter[];
    answering?: Request | null;
    madeFor?: readonly Request[];
    withdrawn?: Iterable<number>;
    canFork?: boolean;
  }) {
    super();
    this.machines = opts.machines;
    this.host = opts.machines.host;
    this.timelineId = opts.timelineId;
    this.sourceId = opts.sourceId;
    this.kind = opts.kind;
    this.canFork = opts.canFork ?? false;
    this.held = opts.held ?? false;
    this.madeFor = opts.madeFor ? [...opts.madeFor] : [];

    this.req = new RequestState({
      waiters: opts.waiters,
      answering: opts.answering,
      withdrawn: opts.withdrawn,
    });
    this.grafts = new GraftState();
    this.joins = new JoinState();
    this.step = new StepState();
  }

  /** Track a cancellable async activity so exit-target `io()` states wait for abort cleanup. */
  trackActivity(ctx: HsmContext): () => void {
    const settled = new Deferred<void>();
    const entry: TrackedActivity = { ctx, done: settled.promise };
    this.activeActivities.add(entry);
    return () => {
      this.activeActivities.delete(entry);
      settled.resolve(undefined);
    };
  }

  awaitCancelledActivities(): Promise<void> | null {
    const pending: Promise<void>[] = [];
    for (const entry of this.activeActivities) {
      if (entry.ctx.done) {
        pending.push(entry.done);
      }
    }
    if (pending.length === 0) {
      return null;
    }
    return Promise.all(pending).then(() => undefined);
  }
}

// ------------------------------------------------------------------ domain rules & helpers

function isBackgroundReport(inst: Timeline, branches: string[]): boolean {
  return branches.every(
    (c) =>
      inst.grafts.made[c] === false ||
      (c === inst.timelineId && inst.kind === "background"),
  );
}

function report(
  inst: Timeline,
  kind: string,
  branches: string[],
  error: unknown,
  quiet = false,
  src: string | null = null,
  fails: readonly string[] = [],
): void {
  sendNote(inst, {
    method: "report",
    kind,
    src: src ?? inst.timelineId,
    branches,
    error,
    quiet,
    background: isBackgroundReport(inst, branches),
    fails,
  });
}

export function branchRefusal(inst: Timeline, grafts: Array<[string, boolean]>): string | null {
  if (grafts.length === 0) {
    return "a fork call needs at least one branch";
  }
  const focus = grafts.filter(([, f]) => f).map(([g]) => g);
  if (focus.length > 1) {
    return `at most one branch may carry the conversation, got [${focus.join(", ")}]`;
  }
  if (inst.kind === "background" && focus.length > 0) {
    return "a detached branch can only fork detached branches";
  }
  return null;
}

export function declineWhy(inst: Timeline, _branch?: Branch | null): string | null {
  if (inst.closing) {
    return "the harness is closing; answer the user instead";
  }
  if (runWithdrawn(inst)) {
    return "the user's call this turn answers was withdrawn";
  }
  if (!inst.canFork) {
    return "you fork only from main (or a branch with child skills)";
  }
  return null;
}

export function branchWhy(inst: Timeline, branch: Branch): string | null {
  if (branch.pairs.some(([g]) => g in inst.grafts.made)) {
    const names = branch.pairs.map(([g]) => branch.names[g] ?? g);
    return `branch ids must be new: [${names.join(", ")}]`;
  }
  const rule = branchRefusal(inst, branch.pairs);
  if (rule !== null) {
    return `forking is not possible now: ${rule}`;
  }
  return null;
}

export function mayCancel(inst: Timeline, child: string): boolean {
  return (
    inst.canFork &&
    inst.grafts.live[child] === false &&
    inst.joins.queue.every((q) => q.child !== child)
  );
}

export function cancelRefusal(inst: Timeline, child: string): string {
  if (!inst.canFork) {
    return "you stop branches only from main; a branch never stops another branch";
  }
  if (child === inst.timelineId) {
    return inst.sourceId === null
      ? "main cannot be stopped"
      : "this branch cannot stop itself";
  }
  if (!(child in inst.grafts.made)) {
    return "no such branch";
  }
  if (inst.grafts.made[child]) {
    return "it was forked as the current branch; only a detached branch can be stopped";
  }
  return "it has already finished or was already stopped; nothing to stop";
}

function isLive(inst: Timeline, request: Request): boolean {
  return !inst.req.withdrawn.has(request.id) && !request.reply.done;
}

function isWithdrawn(inst: Timeline, request: Request): boolean {
  return inst.req.withdrawn.has(request.id) || request.reply.cancelled;
}

function runWithdrawn(inst: Timeline, withdrawing: number | null = null): boolean {
  const request = inst.req.answering;
  if (request !== null) {
    return request.id === withdrawing || !isLive(inst, request);
  }
  const woken = inst.req.wokenFor;
  return woken.length > 0 && woken.every((r) => r.id === withdrawing || isWithdrawn(inst, r));
}

function heldRequests(inst: Timeline): Request[] {
  const held: Request[] = [...inst.req.inbox];
  for (const w of inst.req.waiters) {
    if (w.request !== null) {
      held.push(w.request);
    }
  }
  if (inst.req.answering !== null) {
    held.push(inst.req.answering);
  }
  if (inst.req.request !== null) {
    held.push(inst.req.request);
  }
  return held;
}

function answeredRequests(inst: Timeline): Request[] {
  const answered: Request[] = [];
  const all = [
    ...inst.req.returned,
    ...Object.values(inst.grafts.requests).flat(),
    ...inst.req.wokenFor,
  ];
  for (const r of all) {
    if (!answered.includes(r)) {
      answered.push(r);
    }
  }
  return answered;
}

function prune(inst: Timeline): void {
  const knownIds = new Set<number>([...heldRequests(inst), ...answeredRequests(inst)].map((r) => r.id));
  for (const id of [...inst.req.withdrawn]) {
    if (!knownIds.has(id)) {
      inst.req.withdrawn.delete(id);
    }
  }
  const live = new Set(Object.keys(inst.grafts.live));
  for (const g of [...inst.grafts.stoppedUnwanted]) {
    if (!live.has(g)) {
      inst.grafts.stoppedUnwanted.delete(g);
    }
  }
  const nextAttempts: Record<string, number> = {};
  for (const [g, n] of Object.entries(inst.grafts.stopAttempts)) {
    if (live.has(g)) {
      nextAttempts[g] = n;
    }
  }
  inst.grafts.stopAttempts = nextAttempts;
  for (const g of [...inst.grafts.stopsTold]) {
    if (!live.has(g)) {
      inst.grafts.stopsTold.delete(g);
    }
  }
}

function isUnwanted(inst: Timeline, child: string): boolean {
  const reqs = inst.grafts.requests[child] ?? [];
  return reqs.some((r) => isWithdrawn(inst, r));
}

function owners(inst: Timeline): readonly Request[] {
  const runsFor: Request[] = [];
  const sources = [
    ...(inst.req.answering !== null ? [inst.req.answering] : []),
    ...inst.req.wokenFor,
    ...inst.madeFor,
  ];
  for (const r of sources) {
    if (!runsFor.includes(r)) {
      runsFor.push(r);
    }
  }
  const live = runsFor.filter((r) => !isWithdrawn(inst, r));
  return live.length > 0 ? live : runsFor;
}

export function tasksOf(requests: Iterable<Request>): readonly string[] {
  const out: string[] = [];
  for (const r of requests) {
    if (r.task !== null && !out.includes(r.task)) {
      out.push(r.task);
    }
  }
  return out;
}

function owedTasks(inst: Timeline): ReadonlySet<string> | null {
  if (inst.kind !== "original") {
    return null;
  }
  const out = new Set<string>();
  for (const rs of Object.values(inst.grafts.requests)) {
    for (const t of tasksOf(rs)) {
      out.add(t);
    }
  }
  return out;
}

function madeForWithdrawn(inst: Timeline): boolean {
  return inst.madeFor.some((r) => isWithdrawn(inst, r));
}

function stillRunning(inst: Timeline): string[] {
  const queued = new Set(inst.joins.queue.map((q) => q.child));
  return Object.entries(inst.grafts.live)
    .filter(([g, focus]) => !focus && !queued.has(g))
    .map(([g]) => g);
}

export function viewers(inst: Timeline): string[] {
  const out: string[] = [inst.timelineId];
  let cur: Timeline | undefined = inst;
  while (cur && cur.kind === "focus" && cur.sourceId !== null) {
    out.push(cur.sourceId);
    cur = inst.machines.timelines[cur.sourceId];
  }
  return out;
}

function withdrawnRows(inst: Timeline): number[] {
  const request = inst.req.answering;
  const withdrawn = request !== null && isWithdrawn(inst, request);
  return withdrawn && request.row !== null ? [request.row] : [];
}

function answersRequests(inst: Timeline): boolean {
  return inst.mode.user || inst.mode.answers;
}

function handedBack(inst: Timeline): boolean {
  return inst.joins.news.some(([c, r]) => r !== "done" && Boolean(inst.grafts.made[c]));
}

function marksAfter(inst: Timeline): boolean {
  return handedBack(inst) && withdrawnRows(inst).length > 0;
}

function inboxLive(inst: Timeline): boolean {
  return inst.req.inbox.some((r) => isLive(inst, r));
}

function lateRequests(inst: Timeline, rid: number): Request[] {
  const held = new Set(heldRequests(inst).map((r) => r.id));
  return answeredRequests(inst).filter(
    (r) => r.id === rid && !held.has(rid) && !inst.req.withdrawn.has(rid) && !r.reply.cancelled,
  );
}

function focusWithdrawn(inst: Timeline): boolean {
  if (inst.kind !== "focus" || inst.closing || inst.final) {
    return false;
  }
  const answering = inst.req.answering !== null && isWithdrawn(inst, inst.req.answering);
  return answering || inst.req.returned.some((r) => isWithdrawn(inst, r));
}

function unstopped(inst: Timeline): string[] {
  return stillRunning(inst).filter(
    (g) => isUnwanted(inst, g) && !inst.grafts.stoppedUnwanted.has(g),
  );
}

function stopTarget(inst: Timeline): string | null {
  return (
    unstopped(inst).find((g) => (inst.grafts.stopAttempts[g] ?? 0) < MAX_STOP_ATTEMPTS) ?? null
  );
}

function addReturned(inst: Timeline, requests: Array<Request | null | undefined>): void {
  for (const r of requests) {
    if (
      r instanceof Request &&
      r.reply.done &&
      !r.reply.cancelled &&
      !inst.req.returned.includes(r)
    ) {
      inst.req.returned.push(r);
    }
  }
}

// ------------------------------------------------------------------ deferred store close-out

export function markPending(inst: Timeline): void {
  if (inst.req.unmarked.length > 0) {
    inst.host.markWithdrawn(viewers(inst), [...inst.req.unmarked]);
  }
}

export function closeOut(inst: Timeline): void {
  for (const args of inst.step.closeOut) {
    inst.host.recover(
      args.tl,
      args.known,
      args.closeCalls,
      args.viewers,
      args.rows,
      args.cancels,
    );
  }
}

function closeOutOf(inst: Timeline): RecoverArgs {
  return {
    tl: inst.timelineId,
    known: { ...inst.step.unstored },
    closeCalls: inst.mode.name !== "external",
    viewers: viewers(inst),
    rows: [...inst.req.unmarked],
    cancels: [],
  };
}

export function closedOut(inst: Timeline): void {
  inst.step.closeOut = [];
}

// ------------------------------------------------------------------ guards

export function hasQueue(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.joins.queue.length > 0;
}

export function isExternal(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): boolean {
  const [mode] = event.data as [Mode, Deferred<unknown>];
  return mode.name === "external";
}

export function endsRun(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.req.answering !== null && runWithdrawn(inst, event.data as number);
}

export function endsWake(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return (
    inst.req.answering === null &&
    withdrawsLate(ctx, inst, event) &&
    runWithdrawn(inst, event.data as number)
  );
}

export function withdrawsLate(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return lateRequests(inst, event.data as number).length > 0;
}

export function withdrawsLateOnly(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return withdrawsLate(ctx, inst, event) && !endsWake(ctx, inst, event);
}

export function withdrawsOwnFocus(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.kind === "focus" && !(inst.closing || inst.final) && withdrawsLate(ctx, inst, event);
}

export function withdrawsLateAtRest(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return withdrawsLate(ctx, inst, event) && !withdrawsOwnFocus(ctx, inst, event);
}

export function withdrawsWaiting(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.req.inbox.some((r) => r.id === (event.data as number));
}

export function arrivesWithdrawn(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return !isLive(inst, event.data as Request);
}

export function arrivesBehindJoins(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return isLive(inst, event.data as Request) && inst.joins.queue.length > 0;
}

export function requestLive(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.req.request !== null && isLive(inst, inst.req.request);
}

export function nothingToMark(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return !(answersRequests(inst) && withdrawnRows(inst).length > 0);
}

export function focusCancelled(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return focusWithdrawn(inst);
}

export function withdrawnAfter(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return !inst.final && marksAfter(inst);
}

export function handedLive(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const [inbox, withdrawn] = event.data as [Request[], Set<number>];
  return inbox.some((r) => !withdrawn.has(r.id) && isLive(inst, r));
}

export function handedWithdrawsRun(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const [, withdrawn] = event.data as [Request[], Set<number>];
  const request = inst.req.answering;
  return request !== null && (withdrawn.has(request.id) || !isLive(inst, request));
}

export function handedLiveWithQueue(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.joins.queue.length > 0 && handedLive(ctx, inst, event);
}

export function handedLiveToAnswer(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.joins.queue.length === 0 && handedLive(ctx, inst, event);
}

export function startsBusy(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.kind === "focus" && !inst.held && !runWithdrawn(inst);
}

export function startsWithdrawn(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.kind === "focus" && !inst.held && runWithdrawn(inst);
}

export function isHeld(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.held;
}

export function madeForLive(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return !madeForWithdrawn(inst);
}

export function startsRunning(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return !inst.held && !madeForWithdrawn(inst);
}

export function ownGraft(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const join = event.data as QueuedJoin;
  return join.child in inst.grafts.live && !inst.step.pending.has(join.child);
}

export function isFocus(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.kind === "focus";
}

export function carriesCancels(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): boolean {
  const branch = event.data as Branch;
  return branch.cancels !== null;
}

export function mayTry(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return declineWhy(inst) === null;
}

export function rejectedInPreparation(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): boolean {
  return typeof event.data === "string";
}

export function graphAllows(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return (
    typeof event.data !== "string" &&
    inst.step.branch !== null &&
    branchWhy(inst, inst.step.branch) === null
  );
}

export function runGoesOn(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return !runWithdrawn(inst);
}

export function cancelsOnly(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.step.branch === null && !runWithdrawn(inst);
}

export function branchWaits(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.step.branch !== null && !runWithdrawn(inst) && inst.step.reported === null;
}

export function branchDropped(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.step.branch !== null && !runWithdrawn(inst) && inst.step.reported !== null;
}

export function handsOver(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.grafts.focus !== null;
}

export function rowLost(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return (
    inst.grafts.focus === null &&
    inst.step.branch !== null &&
    inst.step.branch.use.id in inst.step.unstored
  );
}

export function hasJoined(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.ended === "joined";
}

export function joinsBack(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.kind === "focus";
}

export function runJoined(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): boolean {
  return (event.data as RunOutcome).kind === "join";
}

export function runReplied(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): boolean {
  return (event.data as RunOutcome).kind === "replied";
}

export function headCancellable(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return (
    inst.step.toCheck.length > 0 &&
    !(inst.step.toCheck[0] in inst.step.claims) &&
    mayCancel(inst, inst.step.toCheck[0])
  );
}

export function headRefused(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.step.toCheck.length > 0 && !headCancellable(ctx, inst, event);
}

export function checkedWithPending(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.step.toCheck.length === 0 && inst.step.pending.size > 0;
}

export function lastPending(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const join = event.data as QueuedJoin;
  return inst.step.pending.size === 1 && inst.step.pending.has(join.child);
}

export function otherPending(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const join = event.data as QueuedJoin;
  return inst.step.pending.has(join.child) && inst.step.pending.size > 1;
}

export function oneOfPending(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const join = event.data as QueuedJoin;
  return inst.step.pending.has(join.child);
}

export function rowsWritten(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): boolean {
  const [, failures] = event.data as [Array<[string, boolean]>, unknown[]];
  return failures.length === 0;
}

export function errorToUser(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return (
    inst.kind !== "focus" &&
    inst.mode.user &&
    inst.req.waiters.some((w) => w.error === null)
  );
}

export function errorAlreadyShown(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return (
    inst.kind !== "focus" &&
    inst.step.reported === event.data &&
    !errorToUser(ctx, inst, event)
  );
}

export function drainsNow(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.joins.queue.length > 0 && !inst.joins.hold;
}

export function closesNow(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inst.final && !drainsNow(ctx, inst, event) && stillRunning(inst).length === 0;
}

export function closesClean(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return closesNow(ctx, inst, event) && inst.step.closeOut.length === 0;
}

export function closesOutFirst(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return closesNow(ctx, inst, event) && inst.step.closeOut.length > 0;
}

export function answersInbox(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return inboxLive(inst) && !inst.final && !drainsNow(ctx, inst, event);
}

export function appliesNext(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.joins.queue.length > 0 && !inst.joins.hold;
}

export function retryLeft(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  const child = inst.joins.queue[0].child;
  return (inst.joins.attempts[child] ?? NONE_YET) + 1 < MAX_JOIN_ATTEMPTS;
}

export function isFinal(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.final && stillRunning(inst).length === 0;
}

export function finalClean(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return isFinal(ctx, inst, event) && inst.step.closeOut.length === 0;
}

export function finalOutFirst(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return isFinal(ctx, inst, event) && inst.step.closeOut.length > 0;
}

export function closesOutAtRest(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.joins.queue.length === 0 && inst.step.closeOut.length > 0;
}

export function finalWaits(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.final && stillRunning(inst).length > 0;
}

function afterOpen(inst: Timeline): boolean {
  return !inst.final && !marksAfter(inst);
}

export function inboxAfter(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return afterOpen(inst) && inboxLive(inst);
}

export function quietAfter(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return (
    afterOpen(inst) &&
    !inboxLive(inst) &&
    !inst.joins.endsOnRequest &&
    (inst.joins.news.length === 0 || !inst.joins.needsWake || inst.closing || runWithdrawn(inst))
  );
}

export function answersHandback(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return (
    afterOpen(inst) &&
    !inboxLive(inst) &&
    inst.joins.news.length > 0 &&
    !inst.closing &&
    !runWithdrawn(inst) &&
    inst.joins.endsOnRequest
  );
}

export function isDriven(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.mode.name === "external";
}

export function stopsDue(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return stopTarget(inst) !== null;
}

export function graftWanted(_ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const [child] = event.data as [string, Deferred<boolean>];
  return !isUnwanted(inst, child);
}

export function hasUnreported(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.step.unreported.length > 0;
}

// ------------------------------------------------------------------ sync I/O helpers (for io())

export function closingOutIo(inst: Timeline, _event: HsmEvent): void {
  closeOut(inst);
}

export function writeRequestIo(inst: Timeline, _event: HsmEvent): number {
  closeOut(inst);
  return inst.host.beginRequest(inst.timelineId, inst.req.request!.text);
}

export function markRowsIo(inst: Timeline, _event: HsmEvent): void {
  closeOut(inst);
  inst.host.markWithdrawn(viewers(inst), [...inst.req.unmarked]);
}

export function unprepareIo(inst: Timeline, _event: HsmEvent): void {
  inst.host.rollBackBranch(inst.timelineId);
}

export function commitIo(inst: Timeline, _event: HsmEvent): string {
  return inst.host.commitBranch(inst.timelineId, inst.step.branch!);
}

export function branchRowIo(inst: Timeline, _event: HsmEvent): void {
  const branch = inst.step.branch!;
  if (branch.store) {
    inst.host.storeResult(inst.timelineId, branch.use, inst.step.branchText, false);
  }
}

export function refuseIo(inst: Timeline, event: HsmEvent): string {
  const branch = inst.step.branch!;
  const error = event.data instanceof Error ? event.data : null;
  const why = error === null ? branchWhy(inst, branch) : null;
  const text = inst.host.refuseBranch(inst.timelineId, branch, why || "internal error", error);
  if (branch.store) {
    inst.host.storeResult(inst.timelineId, branch.use, text, true);
  }
  return text;
}

export function rejectIo(inst: Timeline, _event: HsmEvent): string {
  const branch = inst.step.branch!;
  if (branch.store) {
    inst.host.storeResult(inst.timelineId, branch.use, inst.step.rejection, true);
  }
  return inst.step.rejection;
}

export function joinBackIo(inst: Timeline, _event: HsmEvent): QueuedJoin {
  return inst.host.joinOf(inst.timelineId, inst.joins.joinReason, true);
}

export type CancelRowFailure = [string, string, boolean, string[], unknown];

export function cancelRowsIo(
  inst: Timeline,
  _event: HsmEvent,
): [Array<[string, boolean]>, CancelRowFailure[]] {
  const results: Array<[string, boolean]> = [];
  const failures: CancelRowFailure[] = [];
  const again = "it has already finished or was already stopped; nothing to stop";
  const cancel = inst.step.cancel!;
  for (let index = 0; index < cancel.calls.length; index++) {
    const call = cancel.calls[index];
    const outcomes: Record<string, string> = {};
    for (const c of call.ids) {
      outcomes[c] = inst.step.claims[c] === index ? inst.step.outcomes[c] : again;
    }
    const [content, isError] = inst.host.cancelText(call, outcomes);
    try {
      inst.host.storeResult(inst.timelineId, call.use, content, isError);
    } catch (e) {
      const stopped = call.ids.filter((c) => outcomes[c] === CANCELLED);
      failures.push([call.use.id, content, isError, stopped, e]);
    }
    results.push([content, isError]);
  }
  return [results, failures];
}

export function closeCallsIo(inst: Timeline, _event: HsmEvent): void {
  inst.host.closeToolUses(inst.timelineId, { ...inst.step.unstored });
}

export function focusFailureIo(inst: Timeline, event: HsmEvent): QueuedJoin {
  inst.host.closeToolUses(inst.timelineId, { ...inst.step.unstored });
  inst.host.graftFailed(inst.timelineId, event.data);
  return inst.host.joinOf(inst.timelineId, "failed");
}

export function applyIo(inst: Timeline, _event: HsmEvent): [boolean, boolean] {
  closeOut(inst);
  markPending(inst);
  return inst.host.applyJoin(inst.timelineId, inst.joins.queue[0], stillRunning(inst));
}

export function recordIo(inst: Timeline, _event: HsmEvent): [unknown[], boolean] {
  const errors: unknown[] = [];
  let closed = true;
  if (inst.joins.closeFirst) {
    try {
      inst.host.closeToolUses(inst.timelineId, { ...inst.step.unstored });
    } catch (e) {
      errors.push(e);
      closed = false;
    }
  }
  try {
    inst.host.recordJoin(inst.timelineId, inst.joins.reason);
  } catch (e) {
    errors.push(e);
  }
  return [errors, closed];
}

// ------------------------------------------------------------------ effects: user requests & lifecycle

function answerDead(requests: Request[]): void {
  for (const r of requests) {
    resolveDeferred(r.reply, "ended");
  }
}

function dropDead(inst: Timeline): void {
  const dead = inst.req.inbox.filter((r) => !isLive(inst, r));
  if (dead.length > 0) {
    inst.req.inbox = inst.req.inbox.filter((r) => !dead.includes(r));
    answerDead(dead);
  }
}

export function takeMessage(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.req.request = event.data as Request;
}

export function dropMessage(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  answerDead([event.data as Request]);
}

export function takeInbox(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  dropDead(inst);
  inst.req.request = inst.req.inbox.splice(HEAD, 1)[0] ?? null;
}

export function requestWritten(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  closedOut(inst);
  const request = inst.req.request!;
  inst.req.request = null;
  request.row = event.data as number;
  inst.req.answering = request;
  inst.req.answered = false;
  inst.mode = TURN;
  inst.req.waiters.push(new Waiter({ reply: request.reply, user: true, request }));
  sendSession(inst, "answering", [inst.timelineId, request.task]);
}

export function requestDropped(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  closedOut(inst);
  const request = inst.req.request!;
  inst.req.request = null;
  inst.req.unmarked.push(event.data as number);
  prune(inst);
  answerDead([request]);
}

export function requestFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const request = inst.req.request!;
  inst.req.request = null;
  inst.req.waiters.push(
    new Waiter({ reply: request.reply, user: true, error: event.data, request }),
  );
}

export function stashMessage(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.req.inbox.push(event.data as Request);
}

export function noteWithdrawn(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const rid = event.data as number;
  if (heldRequests(inst).some((r) => r.id === rid)) {
    inst.req.withdrawn.add(rid);
  }
  dropDead(inst);
  prune(inst);
}

export function noteLateWithdrawal(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [request] = lateRequests(inst, event.data as number);
  if (!request) {
    return;
  }
  inst.req.withdrawn.add(request.id);
  sendNote(
    inst,
    {
      method: "markWithdrawn",
      timelines: viewers(inst),
      rows: request.row !== null ? [request.row] : [],
    },
    request.reply.error,
  );
}

export function tickStop(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  sendSelf(inst, "stop_tick");
}

export function stopOne(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const child = stopTarget(inst);
  if (child === null) {
    return;
  }
  inst.grafts.stopAttempts[child] = (inst.grafts.stopAttempts[child] ?? 0) + 1;
  inst.grafts.stoppedUnwanted.add(child);
  forward(inst.machines.timelines[child], "cancel");
}

export function tellGivenUp(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const given = unstopped(inst).filter(
    (g) =>
      !inst.grafts.stopsTold.has(g) &&
      (inst.grafts.stopAttempts[g] ?? 0) >= MAX_STOP_ATTEMPTS,
  );
  if (given.length > 0) {
    for (const g of given) {
      inst.grafts.stopsTold.add(g);
    }
    report(
      inst,
      "task",
      given,
      new Error(
        `${given.join(", ")} could not be stopped after ${MAX_STOP_ATTEMPTS} attempts; ` +
          `${given.length === 1 ? "it stops" : "they stop"} at its next step`,
      ),
    );
  }
}

export function callFinished(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const rid = event.data as number;
  inst.req.returned = inst.req.returned.filter((r) => r.id !== rid);
  prune(inst);
}

export function callFinishedAndForward(ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  callFinished(ctx, inst, event);
  if (inst.grafts.focus) {
    forward(inst.machines.timelines[inst.grafts.focus], "call_done", event.data);
  }
}

export function letGraftGo(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  const [, reply] = event.data as [string, Deferred<boolean>];
  resolveDeferred(reply, true);
}

export function stopGraft(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [child] = event.data as [string, Deferred<boolean>];
  forward(inst.machines.timelines[child], "cancel");
}

export function askSource(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (inst.sourceId) {
    forward(inst.machines.timelines[inst.sourceId], "graft_step", [inst.timelineId, event.data]);
  }
}

export function withdrawAndForward(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const rid = event.data as number;
  if (heldRequests(inst).some((r) => r.id === rid)) {
    inst.req.withdrawn.add(rid);
  }
  if (inst.grafts.focus) {
    forward(inst.machines.timelines[inst.grafts.focus], "withdraw", rid);
  }
}

export function takeHanded(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [inbox, withdrawn] = event.data as [Request[], Set<number>];
  inst.req.inbox = [...inbox, ...inst.req.inbox];
  for (const id of withdrawn) {
    inst.req.withdrawn.add(id);
  }
  prune(inst);
}

export function takeHandedAndBegin(ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  takeHanded(ctx, inst, event);
  dropDead(inst);
  inst.req.request = inst.req.inbox.splice(HEAD, 1)[0] ?? null;
}

export function beginRun(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [mode, reply] = event.data as [Mode, Deferred<unknown>];
  inst.mode = mode;
  inst.req.answering = null;
  inst.req.waiters.push(new Waiter({ reply, user: false }));
}

export function beginDriven(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [mode, reply] = event.data as [Mode, Deferred<string>];
  inst.mode = mode;
  inst.req.answering = null;
  resolveDeferred(reply, "started");
}

export function addRunWaiter(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.req.waiters.push(new Waiter({ reply: event.data as Deferred<unknown>, user: false }));
}

export function answerEnded(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  resolveDeferred(event.data as Deferred<string>, "ended");
}

export function answerHandedOff(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  resolveDeferred(event.data as Deferred<string>, "handed_off");
}

export function answerJoined(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  resolveDeferred(event.data as Deferred<string>, "joined");
}

export function answerTrue(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  resolveDeferred(event.data as Deferred<boolean>, true);
}

export function ignore(_ctx: HsmContext, _inst: Timeline, _event: HsmEvent): void {
  // no-op
}

export function refuseBranchCall(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branch = event.data as Branch;
  const why = new Unwritten(
    `fork refused; no branch was started: ${inst.timelineId} is not running a turn that may fork`,
  );
  getMetrics().forkCount.add(
    1,
    sanitizeAttributes({
      "graft.timeline_kind": toTelemetryTimelineKind(inst.kind),
      "graft.outcome": "refused",
    }),
  );
  resolveDeferred(branch.reply, [null, null, why]);
  if (branch.cancels !== null) {
    resolveDeferred(branch.cancels.reply, "the fork call they came with was not run");
  }
}

export function refuseCancelCall(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const cancel = event.data as Cancel;
  const why = !inst.canFork
    ? "you stop branches only from main; a branch never stops another branch"
    : "you can stop branches only during your own turn, while you hold the conversation";
  getMetrics().toolCalls.add(
    1,
    sanitizeAttributes({
      "graft.tool_kind": "stop",
      "graft.timeline_kind": toTelemetryTimelineKind(inst.kind),
      "graft.outcome": "refused",
    }),
  );
  resolveDeferred(cancel.reply, why);
}

// ------------------------------------------------------------------ effects: end of run & tool calls

export function endRun(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  closedOut(inst);
  inst.step.reported = null;
  inst.req.unmarked = [];
  inst.req.answered = inst.req.answered || answersRequests(inst);
}

export function errorForUser(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const candidates = inst.req.waiters.filter((w) => w.error === null);
  if (candidates.length > 0) {
    candidates[candidates.length - 1].error = event.data;
  }
  inst.step.reported = null;
}

export function endDriven(_ctx: HsmContext, _inst: Timeline, event: HsmEvent): void {
  resolveDeferred(event.data as Deferred<string>, "ended");
}

export function unprepareFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.closeOut = [...inst.step.closeOut, closeOutOf(inst)];
  report(inst, "task", [], event.data);
}

export function errorShown(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.step.reported = null;
}

export function errorReported(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "wake", [...inst.mode.about], event.data);
  inst.step.reported = null;
}

export function setClosing(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.closing = true;
}

export function setFinal(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.closing = true;
  inst.final = true;
}

export function runFailedAfterItEnded(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "task", [], event.data);
}

export function rowsMarked(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.req.unmarked = [];
  closedOut(inst);
}

export function toMark(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  for (const r of withdrawnRows(inst)) {
    if (!inst.req.unmarked.includes(r)) {
      inst.req.unmarked.push(r);
    }
  }
}

export function markFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "task", [], event.data);
}

export function callsClosed(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.step.unstored = {};
}

export function takeTool(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.tool = event.data as ToolCall;
}

export function toolResultKept(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.unstored[inst.step.tool!.use.id] = event.data as [string, boolean];
}

function traceTool(inst: Timeline, call: ToolCall, content: string): void {
  let serializedInput = "";
  try {
    serializedInput = JSON.stringify(call.use.input ?? {}).slice(0, 120);
  } catch {
    serializedInput = "{}";
  }
  sendNote(inst, {
    method: "traceLine",
    text: `[${inst.timelineId}] tool ${call.use.name ?? ""}(${serializedInput}) -> ${content.slice(0, 80)}`,
  });
}

export function toolRowWritten(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const call = inst.step.tool!;
  inst.step.tool = null;
  const entry = inst.step.unstored[call.use.id];
  delete inst.step.unstored[call.use.id];
  const content = entry ? entry[0] : "";
  traceTool(inst, call, content);
  resolveDeferred(call.reply, undefined);
}

export function toolRowFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const call = inst.step.tool!;
  inst.step.tool = null;
  const entry = inst.step.unstored[call.use.id];
  const content = entry ? entry[0] : "";
  traceTool(inst, call, content);
  failDeferred(call.reply, event.data);
}

export function toolRowFailedLate(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "task", [inst.timelineId], event.data, false, inst.sourceId);
}

export function toolRaised(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.step.unstored[inst.step.tool!.use.id] = [inst.step.tool!.failed, true];
}

export function keepUnstored(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [use, content, isError] = event.data as [ToolUseLike, string, boolean];
  inst.step.unstored[use.id] = [content, isError];
}

export function callsNotClosed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.closeOut = [...inst.step.closeOut, closeOutOf(inst)];
  report(inst, "task", [], event.data);
}

export function closeOutWritten(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  closedOut(inst);
}

export function closeOutFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "task", [], event.data);
}

function answerAll(inst: Timeline): void {
  for (const w of inst.req.waiters) {
    if (w.error !== null) {
      failDeferred(w.reply, w.error);
    } else {
      resolveDeferred(w.reply, "ended");
    }
  }
  for (const r of inst.req.inbox) {
    failDeferred(r.reply, new TransitionRefused("the harness was closed"));
  }
  inst.req.waiters = [];
  inst.req.inbox = [];
  inst.req.answering = null;
  prune(inst);
}

export function comeToRest(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const waiters = [...inst.req.waiters];
  for (const w of waiters) {
    if (w.error !== null) {
      failDeferred(w.reply, w.error);
    } else {
      resolveDeferred(w.reply, "ended");
    }
  }
  addReturned(
    inst,
    waiters
      .filter((w) => w.request !== null && !isWithdrawn(inst, w.request))
      .map((w) => w.request),
  );
  inst.req.waiters = [];
  dropDead(inst);
  inst.req.answering = null;
  inst.req.wokenFor = [];
  prune(inst);
  const answered = waiters
    .filter((w) => w.request !== null)
    .map(
      (w) =>
        [w.request!.id, w.error === null ? null : described(w.error)] as readonly [
          number,
          string | null,
        ],
    );
  const rested: Rested = {
    tl: inst.timelineId,
    answered,
    owed: owedTasks(inst),
  };
  sendSession(inst, "rested", rested);
}

export function closeRoot(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.closed = true;
  answerAll(inst);
  sendSession(inst, "root_closed", inst.timelineId);
}

export function closeAndRelease(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  if (inst.grafts.focus) {
    forward(inst.machines.timelines[inst.grafts.focus], "shutdown");
  }
}

export function forwardToFocus(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (inst.grafts.focus) {
    forward(inst.machines.timelines[inst.grafts.focus], event.name, event.data);
  }
}

export function forwardToSource(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (inst.sourceId) {
    forward(inst.machines.timelines[inst.sourceId], event.name, event.data);
  }
}

export function returnToSource(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (inst.sourceId) {
    forward(inst.machines.timelines[inst.sourceId], RETURNED, event.data);
  }
}

// ------------------------------------------------------------------ effects: branch

export function takeBranch(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branch = event.data as Branch;
  inst.step.branch = branch;
  inst.step.cancel = branch.cancels;
}

export function decline(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.step.rejection = `fork not executed: ${declineWhy(inst)}`;
}

export function takePrepared(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (typeof event.data === "string") {
    inst.step.rejection = event.data;
  } else {
    const prep = event.data as Prepared;
    const branch = inst.step.branch!;
    branch.pairs = [...prep.pairs];
    branch.data = prep.data;
    branch.names = prep.names ? { ...prep.names } : {};
    branch.wake = prep.wake ? { ...prep.wake } : {};
    branch.canFork = prep.canFork ? { ...prep.canFork } : {};
  }
}

export function preparationCrashed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.rejection = `fork refused; no branch was started: internal error (${described(event.data)})`;
}

export function branchRefusedWritten(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branch = inst.step.branch!;
  inst.step.branch = null;
  getMetrics().forkCount.add(
    1,
    sanitizeAttributes({
      "graft.timeline_kind": toTelemetryTimelineKind(inst.kind),
      "graft.outcome": "refused",
    }),
  );
  resolveDeferred(branch.reply, [null, null, event.data as string]);
}

export function branchRefusalNotWritten(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branch = inst.step.branch!;
  inst.step.branch = null;
  const text = `fork refused; no branch was started (${described(event.data)})`;
  if (branch.store) {
    inst.step.unstored[branch.use.id] = [text, true];
  }
  inst.step.closeOut = [...inst.step.closeOut, closeOutOf(inst)];
  inst.step.reported = event.data;
  report(inst, "task", [], event.data);
  failDeferred(branch.reply, event.data);
}

export function committed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branch = inst.step.branch!;
  inst.step.branchText = event.data as string;
  if (branch.store) {
    inst.step.unstored[branch.use.id] = [inst.step.branchText, false];
  }
  const users = inst.req.waiters.filter((w) => w.user);
  inst.step.spawnPlan = branch.pairs.map(
    ([child, focus]): GraftPlan => ({
      child,
      focus,
      waiters: focus ? users : [],
      answering: focus ? inst.req.answering : null,
      madeFor: focus ? [] : owners(inst),
      canFork: branch.canFork[child] ?? false,
    }),
  );
}

export function spawned(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branch = event.data as Branch;
  const currentOwners = owners(inst);
  const metrics = getMetrics();
  for (const [child, focus] of branch.pairs) {
    inst.grafts.live[child] = focus;
    inst.grafts.made[child] = focus;
    inst.grafts.wake[child] = focus ? (branch.wake[child] ?? true) : true;
    if (!focus && currentOwners.length > 0) {
      inst.grafts.requests[child] = currentOwners;
    }
    metrics.forkCount.add(
      1,
      sanitizeAttributes({
        "graft.timeline_kind": focus ? "current" : "detached",
        "graft.outcome": "ok",
      }),
    );
  }
  const focusPair = branch.pairs.find(([, f]) => f);
  inst.grafts.focus = focusPair ? focusPair[0] : null;
  inst.step.spawnPlan = [];
  const background = branch.pairs.filter(([, f]) => !f).map(([g]) => g);
  const bgTasks: Record<string, readonly string[]> = {};
  for (const g of background) {
    bgTasks[g] = tasksOf(inst.grafts.requests[g] ?? []);
  }
  sendSession(inst, "grafts_made", [background, inst.mode.name === "external", bgTasks]);
}

export function spawnFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [spawnedIds, spawnError] = event.data as [string[], unknown];
  inst.step.spawnedIds = spawnedIds;
  inst.step.spawnError = spawnError;
  inst.step.spawnPlan = [];
  if (inst.step.branch) {
    delete inst.step.unstored[inst.step.branch.use.id];
  }
}

export function unspawnFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const branches = inst.step.branch ? inst.step.branch.pairs.map(([g]) => g) : [];
  report(inst, "task", branches, event.data);
}

export function undone(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const branches = inst.step.branch ? inst.step.branch.pairs.map(([g]) => g) : [];
  getMetrics().forkCount.add(
    1,
    sanitizeAttributes({
      "graft.timeline_kind": toTelemetryTimelineKind(inst.kind),
      "graft.outcome": "error",
    }),
  );
  sendSession(inst, "grafts_undone", branches);
}

export function rowRecorded(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  if (inst.step.branch) {
    delete inst.step.unstored[inst.step.branch.use.id];
  }
}

export function rowNotWritten(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (inst.step.branch) {
    inst.step.unstored[inst.step.branch.use.id] = [inst.step.branchText, false];
  }
  inst.step.reported = event.data;
  report(inst, "task", [], event.data);
}

export function branchRowLost(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const branch = inst.step.branch!;
  inst.step.branch = null;
  failDeferred(branch.reply, inst.step.reported);
}

export function takeHandOver(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.step.handing = inst.step.branch;
  inst.step.branch = null;
}

export function dropBranch(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const branch = inst.step.branch!;
  inst.step.branch = null;
  resolveDeferred(branch.reply, [
    null,
    null,
    "fork not executed: the stop calls beside it could not be recorded",
  ]);
}

export function answerPending(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const branch = inst.step.branch;
  inst.step.branch = null;
  const tool = inst.step.tool;
  inst.step.tool = null;
  if (tool !== null) {
    tool.reply.cancel();
  }
  const cancel = inst.step.cancel;
  inst.step.cancel = null;
  if (branch !== null) {
    resolveDeferred(branch.reply, [
      null,
      null,
      "fork not executed: the turn ended before it ran",
    ]);
    if (branch.cancels !== null && branch.cancels !== cancel) {
      resolveDeferred(branch.cancels.reply, "the turn ended before the stop ran");
    }
  }
  if (cancel !== null) {
    resolveDeferred(cancel.reply, "the turn ended before the stop ran");
  }
}

export function passInbox(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  if (inst.grafts.focus) {
    forward(inst.machines.timelines[inst.grafts.focus], "inbox_handed", [
      [...inst.req.inbox],
      new Set(inst.req.withdrawn),
    ]);
  }
  inst.req.inbox = [];
}

export function handOver(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const branch = inst.step.handing;
  inst.step.handing = null;
  for (const w of inst.req.waiters) {
    if (!w.user) {
      resolveDeferred(w.reply, "handed_off");
    }
  }
  inst.req.waiters = [];
  inst.req.answering = null;
  prune(inst);
  if (branch !== null) {
    resolveDeferred(branch.reply, [
      branch.pairs.map(([g]) => g),
      inst.grafts.focus,
      inst.step.branchText,
    ]);
  }
}

export function branchDone(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const branch = inst.step.branch!;
  inst.step.branch = null;
  resolveDeferred(branch.reply, [branch.pairs.map(([g]) => g), null, inst.step.branchText]);
}

// ------------------------------------------------------------------ effects: cancel

export function takeCancel(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.cancel = event.data as Cancel;
  inst.step.branch = null;
}

export function startChecking(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  sendSelf(inst, "check");
}

export function checksFrom(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const cancel = inst.step.cancel!;
  inst.step.pending = new Set();
  inst.step.outcomes = {};
  inst.step.claims = {};
  inst.step.toCheck = [];
  inst.step.claimsNext = [];
  for (let i = 0; i < cancel.calls.length; i++) {
    for (const c of cancel.calls[i].ids) {
      inst.step.toCheck.push(c);
      inst.step.claimsNext.push([i, c]);
    }
  }
}

export function cancelHead(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const child = inst.step.toCheck.splice(HEAD, 1)[0];
  const [index] = inst.step.claimsNext.splice(HEAD, 1)[0];
  inst.step.claims[child] = index;
  delete inst.grafts.live[child];
  inst.step.pending.add(child);
  getMetrics().toolCalls.add(
    1,
    sanitizeAttributes({
      "graft.tool_kind": "stop",
      "graft.timeline_kind": "detached",
      "graft.outcome": "cancelled",
    }),
  );
  forward(inst.machines.timelines[child], "cancel");
}

export function refuseHead(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const child = inst.step.toCheck.splice(HEAD, 1)[0];
  const [index] = inst.step.claimsNext.splice(HEAD, 1)[0];
  if (!(child in inst.step.outcomes)) {
    inst.step.outcomes[child] = cancelRefusal(inst, child);
  }
  if (!(child in inst.step.claims)) {
    inst.step.claims[child] = index;
  }
  getMetrics().toolCalls.add(
    1,
    sanitizeAttributes({
      "graft.tool_kind": "stop",
      "graft.timeline_kind": toTelemetryTimelineKind(inst.kind),
      "graft.outcome": "refused",
    }),
  );
}

export function cancelLanded(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const join = event.data as QueuedJoin;
  inst.joins.queue.push(join);
  inst.step.pending.delete(join.child);
  inst.step.outcomes[join.child] = join.reason;
  sendSession(inst, "graft_received", join.child);
}

export function cancelsWritten(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const cancel = inst.step.cancel!;
  inst.step.cancel = null;
  inst.step.outcomes = {};
  inst.step.claims = {};
  const [results] = event.data as [Array<[string, boolean]>, CancelRowFailure[]];
  resolveDeferred(cancel.reply, results);
}

export function takeRowFailures(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [, failures] = event.data as [Array<[string, boolean]>, CancelRowFailure[]];
  for (const [useId, content, isError] of failures) {
    inst.step.unstored[useId] = [content, isError];
  }
  inst.step.unreported = failures.map(([, , , stopped, error]) => [
    "cancel_result",
    stopped,
    error,
    null,
  ]);
  inst.step.reported = failures[0][4];
}

export function cancelRowsFailed(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const cancel = inst.step.cancel!;
  inst.step.cancel = null;
  inst.step.outcomes = {};
  inst.step.claims = {};
  failDeferred(cancel.reply, inst.step.reported);
}

export function cancelRowsCrashed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const cancel = inst.step.cancel!;
  inst.step.cancel = null;
  report(inst, "machine", [], event.data);
  inst.step.reported = event.data;
  failDeferred(cancel.reply, event.data);
}

// ------------------------------------------------------------------ effects: joins

export function enqueue(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const join = event.data as QueuedJoin;
  inst.joins.queue.push(join);
  sendSession(inst, "graft_received", join.child);
}

export function focusBack(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [join, waiters, inbox, answering, withdrawn, unmarked, returned] = event.data as [
    QueuedJoin,
    Waiter[],
    Request[],
    Request | null,
    Set<number>,
    number[],
    Request[],
  ];
  inst.grafts.focus = null;
  inst.joins.queue.push(join);
  inst.req.waiters.push(...waiters);
  inst.req.inbox = [...inbox, ...inst.req.inbox];
  inst.req.answering = answering;
  inst.req.answered = join.reason === "done";
  for (const id of withdrawn) {
    inst.req.withdrawn.add(id);
  }
  for (const r of unmarked) {
    if (!inst.req.unmarked.includes(r)) {
      inst.req.unmarked.push(r);
    }
  }
  for (const r of returned) {
    if (!inst.req.returned.includes(r)) {
      inst.req.returned.push(r);
    }
  }
}

export function startJoining(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.joins.hold = false;
  inst.joins.news = [];
  inst.joins.needsWake = false;
  inst.joins.endsOnRequest = false;
  inst.req.wokenFor = [];
}

export function applied(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [committedOk, ends] = event.data as [boolean, boolean];
  closedOut(inst);
  const join = inst.joins.queue.splice(HEAD, 1)[0];
  const wasFocus = Boolean(inst.grafts.made[join.child]);
  delete inst.grafts.live[join.child];
  const wantsWake = join.child in inst.grafts.wake ? inst.grafts.wake[join.child] : true;
  delete inst.grafts.wake[join.child];
  const madeFor = inst.grafts.requests[join.child] ?? [];
  delete inst.grafts.requests[join.child];
  const hasNews = !madeFor.some((r) => isWithdrawn(inst, r));
  if (hasNews) {
    inst.joins.news.push([join.child, join.reason]);
    if (wantsWake || !join.repliedCleanly || Object.keys(inst.grafts.live).length > 0) {
      inst.joins.needsWake = true;
    }
    for (const r of madeFor) {
      if (!inst.req.wokenFor.includes(r)) {
        inst.req.wokenFor.push(r);
      }
    }
  }
  inst.joins.endsOnRequest = ends;
  getMetrics().joinCount.add(
    1,
    sanitizeAttributes({
      "graft.timeline_kind": wasFocus ? "current" : "detached",
      "graft.join_reason": toTelemetryJoinReason(join.reason),
      "graft.outcome": committedOk ? "ok" : "error",
    }),
  );
  forward(
    inst.machines.timelines[join.child],
    committedOk ? "join_commit" : "join_rollback",
  );
}

export function applyFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const child = inst.joins.queue[0].child;
  const attempts = (inst.joins.attempts[child] ?? NONE_YET) + 1;
  inst.joins.attempts[child] = attempts;
  inst.joins.hold = true;
  report(
    inst,
    "commit",
    inst.joins.queue.map((j) => j.child),
    event.data,
    attempts > 1,
  );
}

export function lastCommitFailed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "commit", [inst.joins.queue[0].child], event.data, true);
}

export function reportAbandoned(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const child = inst.joins.queue[0].child;
  report(
    inst,
    "abandon",
    [child],
    event.data,
    false,
    null,
    tasksOf(inst.grafts.requests[child] ?? []),
  );
}

export function abandonHead(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const join = inst.joins.queue.splice(HEAD, 1)[0];
  const wasFocus = Boolean(inst.grafts.made[join.child]);
  delete inst.grafts.live[join.child];
  delete inst.grafts.wake[join.child];
  delete inst.grafts.requests[join.child];
  getMetrics().joinCount.add(
    1,
    sanitizeAttributes({
      "graft.timeline_kind": wasFocus ? "current" : "detached",
      "graft.join_reason": toTelemetryJoinReason(join.reason),
      "graft.outcome": "error",
    }),
  );
  forward(inst.machines.timelines[join.child], "join_abandon");
}

export function answerHandback(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.mode = makeMode("turn", {
    user: true,
    about: inst.joins.news.map(([c]) => c),
  });
}

export function wakeRun(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.mode = makeMode("wake", {
    answers: handedBack(inst),
    about: inst.joins.news.map(([c]) => c),
  });
}

// ------------------------------------------------------------------ effects: focus & background join

function isRunOutcome(value: unknown): value is RunOutcome {
  return (
    value !== null &&
    typeof value === "object" &&
    "kind" in value &&
    typeof (value as RunOutcome).kind === "string"
  );
}

function isQueuedJoin(value: unknown): value is QueuedJoin {
  return (
    value !== null &&
    typeof value === "object" &&
    "child" in value &&
    "reason" in value &&
    "trigger" in value
  );
}

export function decideJoinReason(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  if (inst.joins.quietHandback) {
    inst.joins.quietHandback = false;
    return;
  }
  const outcome = isRunOutcome(event.data) ? event.data : null;
  const reason =
    outcome !== null &&
    (outcome.kind === "join" || outcome.kind === "replied" || outcome.kind === "empty")
      ? "done"
      : "failed";
  inst.joins.joinReason = focusWithdrawn(inst) ? CANCELLED : reason;
  inst.joins.repliedCleanly =
    !focusWithdrawn(inst) && outcome !== null && outcome.kind === "replied";
}

function handBack(inst: Timeline, event: HsmEvent | null): void {
  const data = event ? event.data : null;
  let join: QueuedJoin | null = null;
  let also: Waiter[] = [];
  if (isQueuedJoin(data)) {
    join = data;
  } else if (Array.isArray(data) && data.length > 0 && isQueuedJoin(data[HEAD])) {
    const [j, reply] = data as [QueuedJoin, Deferred<unknown> | null];
    join = j;
    if (reply !== null && reply !== undefined) {
      also = [new Waiter({ reply, user: false })];
    }
  }
  join = join ?? makeQueuedJoin(inst.timelineId, "failed", null);
  if (inst.joins.unclosed !== null) {
    join = { ...join, closing: inst.joins.unclosed };
  }
  if (inst.joins.repliedCleanly && join.reason === "done" && join.trigger === null) {
    join = { ...join, repliedCleanly: true };
  }
  inst.joins.repliedCleanly = false;
  const users = [...inst.req.waiters.filter((w) => w.user), ...also];
  const others = inst.req.waiters.filter((w) => !w.user);
  const payload = [
    join,
    users,
    [...inst.req.inbox],
    inst.req.answering,
    new Set(inst.req.withdrawn),
    [...inst.req.unmarked],
    [...inst.req.returned],
  ];
  inst.req.waiters = [];
  inst.req.inbox = [];
  inst.req.answering = null;
  for (const w of others) {
    resolveDeferred(w.reply, "joined");
  }
  if (inst.sourceId) {
    forward(inst.machines.timelines[inst.sourceId], "focus_joined", payload);
  }
}

export function handBackJoin(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  handBack(inst, event);
}

export function focusFailureNotRecorded(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "task", [inst.timelineId], event.data, false, inst.sourceId);
  inst.joins.unclosed = { ...inst.step.unstored };
}

export function endedAs(
  reason: string,
  closeFirst: boolean,
): (ctx: HsmContext, inst: Timeline, event: HsmEvent) => void {
  return function setEnded(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
    inst.joins.reason = reason;
    inst.joins.closeFirst = closeFirst;
  };
}

export function endedByJoin(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const outcome = event.data as RunOutcome;
  inst.joins.reason = outcome.reason ?? "done";
  inst.joins.closeFirst = false;
}

export function forced(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [join, reply] = event.data as [QueuedJoin, Deferred<unknown> | null];
  inst.joins.forced = reply;
  inst.joins.reason = join.reason;
  inst.joins.closeFirst = true;
}

export function runRaised(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.joins.reason = "failed";
  inst.joins.closeFirst = true;
  sendNote(inst, { method: "graftFailed", tl: inst.timelineId, error: event.data });
}

export function bgRunFailedLate(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  report(inst, "task", [inst.timelineId], event.data, false, inst.sourceId);
}

function makeUnreported(
  inst: Timeline,
  errors: unknown[],
): Array<[string, string[], unknown, string | null]> {
  const kind = inst.joins.reason === CANCELLED ? "cancel" : "task";
  return errors.map((e) => [kind, [inst.timelineId], e, inst.sourceId]);
}

export function recorded(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  const [errors, closed] = event.data as [unknown[], boolean];
  inst.step.unreported.push(...makeUnreported(inst, errors));
  if (!closed) {
    inst.joins.unclosed = { ...inst.step.unstored };
  }
}

export function recordCrashed(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.step.unreported.push(...makeUnreported(inst, [event.data]));
  if (inst.joins.closeFirst) {
    inst.joins.unclosed = { ...inst.step.unstored };
  }
}

export function joinRaised(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  for (const w of inst.joins.watchers) {
    resolveDeferred(w, true);
  }
  resolveDeferred(inst.joins.forced, true);
  inst.joins.watchers = [];
  const closing =
    inst.joins.unclosed !== null
      ? inst.joins.unclosed
      : inst.joins.closeFirst
        ? { ...inst.step.unstored }
        : null;
  if (inst.sourceId) {
    forward(
      inst.machines.timelines[inst.sourceId],
      "graft_queued",
      makeQueuedJoin(inst.timelineId, inst.joins.reason, null, closing),
    );
  }
}

export function closeAbandoned(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  if (inst.joins.unclosed !== null) {
    sendNote(inst, {
      method: "closeToolUses",
      tl: inst.timelineId,
      known: { ...inst.joins.unclosed },
    });
  }
}

export function reportNext(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  sendSelf(inst, "report_next");
}

export function reportOne(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  const [kind, branches, error, src] = inst.step.unreported.splice(HEAD, 1)[0];
  report(inst, kind, branches, error, false, src);
}

export function addWatcher(_ctx: HsmContext, inst: Timeline, event: HsmEvent): void {
  inst.joins.watchers.push(event.data as Deferred<unknown>);
}

// ------------------------------------------------------------------ depth-N child orchestration

export function canForkGuard(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.canFork;
}

export function hasRunningChildren(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return stillRunning(inst).length > 0;
}

export function noRunningChildren(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return stillRunning(inst).length === 0;
}

export function hasQueuedOnly(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return stillRunning(inst).length === 0 && inst.joins.queue.length > 0;
}

export function allChildrenQueued(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  const running = stillRunning(inst);
  const join = event.data as QueuedJoin;
  return ownGraft(ctx, inst, event) && running.length === 1 && running[0] === join.child;
}

export function focusRunsChildren(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.kind === "focus" && stillRunning(inst).length > 0;
}

export function focusDrainsChildren(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return inst.kind === "focus" && stillRunning(inst).length === 0 && inst.joins.queue.length > 0;
}

export function focusWaitsAfter(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): boolean {
  return (
    inst.kind === "focus" &&
    !inst.final &&
    stillRunning(inst).length > 0 &&
    !focusWithdrawn(inst)
  );
}

export function focusQuietHandback(ctx: HsmContext, inst: Timeline, event: HsmEvent): boolean {
  return (
    inst.kind === "focus" &&
    quietAfter(ctx, inst, event) &&
    stillRunning(inst).length === 0
  );
}

export function focusCancelledWithChildren(
  _ctx: HsmContext,
  inst: Timeline,
  _event: HsmEvent,
): boolean {
  return focusWithdrawn(inst) && stillRunning(inst).length > 0;
}

export function setQuietHandback(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.joins.joinReason = "done";
  inst.joins.repliedCleanly = inst.joins.news.length > 0 && !inst.joins.needsWake;
  inst.joins.quietHandback = true;
}

export function setClosingAndForward(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  inst.closing = true;
  if (inst.grafts.focus) {
    forward(inst.machines.timelines[inst.grafts.focus], "closing");
  }
}

export function stopLiveChildren(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  for (const c of stillRunning(inst)) {
    forward(inst.machines.timelines[c], "cancel");
  }
  sendSelf(inst, "check");
}

export function abandonQueuedChildren(_ctx: HsmContext, inst: Timeline, _event: HsmEvent): void {
  while (inst.joins.queue.length > 0) {
    const join = inst.joins.queue.splice(HEAD, 1)[0];
    delete inst.grafts.live[join.child];
    delete inst.grafts.wake[join.child];
    delete inst.grafts.requests[join.child];
    forward(inst.machines.timelines[join.child], "join_abandon");
  }
}
