/**
 * The session machine: owns host A2A tasks, the event log, and coordinated shutdown.
 *
 * Faithful TypeScript port of `graft/machine/session.py` on `@stateforward/hsm.ts`.
 */

import * as hsm from "@stateforward/hsm.ts";
import {
  ErrorEvent,
  activity,
  choice,
  classifyFailure,
  defer,
  defineModel,
  effect,
  entry,
  failDeferred,
  forward,
  guard,
  hsmRuntime,
  initial,
  io,
  makeEvent,
  on,
  refuseRequest,
  replyOf,
  resolveDeferred,
  sendSelf,
  state,
  target,
  transition,
  type Deferred,
  type HsmContext,
  type HsmEvent,
  type HsmPart,
  type MachineAware,
} from "./plumbing.js";
import {
  CLOSED_TEXT,
  HEAD,
  MAX_LOST,
  MAX_WRITE_ATTEMPTS,
  NONE_YET,
  REQUESTS,
  TaskRecord,
  a2a_CANCELED,
  a2a_COMPLETED,
  a2a_FAILED,
  a2a_INPUT_REQUIRED,
  a2a_SUBMITTED,
  a2a_WORKING,
  type Request,
  type Rested,
  type ScribeNote,
  type SessionHost,
  type Submission,
} from "./types.js";

export interface SessionMachines {
  host: SessionHost;
  session: Session | null;
  scribe: hsm.Instance | null;
  timelines: Record<string, hsm.Instance>;
}

type OutboxItem = [string, string, unknown];

export class Session extends hsm.Instance implements MachineAware {
  readonly machines: SessionMachines;
  root: string | null = null;
  readonly contextId: string;
  tasks: Record<string, TaskRecord> = {};
  ended: Record<string, string> = {};
  answeredEnded: Set<number> = new Set();
  reqTask: Record<number, string> = {};
  graftTasks: Record<string, readonly string[]> = {};
  grafts: Set<string> = new Set();
  held: Set<string> = new Set();
  pending: Array<[number, Record<string, unknown>]> = [];
  nextSeq: number;
  written: number;
  outbox: OutboxItem[] = [];
  afterWrite: Array<[number, OutboxItem]> = [];
  waits: Array<[number, Deferred<[number, boolean]>]> = [];
  rootTold = false;
  rootClosed = false;
  scribeFlushed = false;
  closers: Array<Deferred<void>> = [];
  lost: unknown[] = [];
  blocked = false;
  attempts: number = NONE_YET;
  writeError: unknown | null = null;
  stopErrors: unknown[] = [];

  constructor(machines: SessionMachines, contextId: string, position: number) {
    super();
    this.machines = machines;
    this.contextId = contextId;
    this.nextSeq = position + 1;
    this.written = position;
  }

  // ---- event log helpers

  message(seq: number, task: string | null, text: string, error = false): Record<string, unknown> {
    const m: Record<string, unknown> = {
      messageId: `${this.contextId}-m${seq}`,
      contextId: this.contextId,
      role: "ROLE_AGENT",
      parts: [{ text }],
    };
    if (task !== null) {
      m.taskId = task;
    }
    if (error) {
      m.metadata = { graft: { error: true } };
    }
    return m;
  }

  statusEvent(
    task: string,
    taskState: string,
    message: Record<string, unknown> | null,
  ): Record<string, unknown> {
    const status: Record<string, unknown> =
      message !== null ? { state: taskState, message } : { state: taskState };
    return {
      statusUpdate: {
        taskId: task,
        contextId: this.contextId,
        status,
      },
    };
  }

  emit(event: Record<string, unknown>): number {
    const seq = this.nextSeq;
    this.nextSeq += 1;
    this.pending.push([seq, event]);
    return seq;
  }

  emitStatus(
    task: string,
    taskState: string,
    message: Record<string, unknown> | null = null,
  ): number {
    const rec = this.tasks[task];
    rec.state = taskState;
    return this.emit(this.statusEvent(task, taskState, message));
  }

  say(task: string | null, text: string, error = false): void {
    if (task === null) {
      this.emit({ message: this.message(this.nextSeq, null, text, error) });
      return;
    }
    const rec = this.tasks[task];
    const msg = this.message(this.nextSeq, task, text, error);
    this.emitStatus(task, error ? rec.state : a2a_WORKING, msg);
    rec.reply = msg;
  }

  working(task: string | null): void {
    const rec = task !== null ? this.tasks[task] : undefined;
    if (rec && rec.state !== a2a_WORKING) {
      this.emitStatus(task!, a2a_WORKING);
    }
  }

  tell(line: string): void {
    const openTasks = Object.keys(this.tasks).sort();
    if (openTasks.length === 0) {
      this.say(null, line, true);
    }
    for (const task of openTasks) {
      this.say(task, line, true);
    }
  }

  end(task: string, taskState: string, reason: string | null = null): void {
    const rec = this.tasks[task];
    delete this.tasks[task];
    const msg =
      reason === null ? rec.reply : this.message(this.nextSeq, task, reason, true);
    const seq = this.emit(this.statusEvent(task, taskState, msg));
    this.ended[task] = taskState;
    const reqEntries = Object.entries(rec.requests)
      .map(([k, v]) => [Number(k), v] as [number, string])
      .sort((a, b) => a[0] - b[0]);
    for (const [rid, where] of reqEntries) {
      if (where === "answered") {
        this.answeredEnded.add(rid);
      }
      if (where !== "queued" && this.root !== null) {
        this.afterWrite.push([seq, [this.root, "call_done", rid]]);
      }
    }
    this.afterWrite = this.afterWrite.filter(([, item]) => {
      if (item[1] === "user_message") {
        const req = item[2] as Request;
        return !(req.id in rec.requests);
      }
      return true;
    });
  }

  answer(rid: number, error: string | null): void {
    const task = this.reqTask[rid];
    const rec = task !== undefined ? this.tasks[task] : undefined;
    if (!rec) {
      if (error !== null && !this.answeredEnded.has(rid)) {
        this.tell(`(harness error: ${error})`);
      }
      return;
    }
    if (rec.requests[rid] === "answered") {
      return;
    }
    rec.requests[rid] = "answered";
    if (error !== null) {
      rec.failed = true;
      this.say(task, `(harness error: ${error})`, true);
    }
  }

  decide(owed: ReadonlySet<string>): void {
    for (const task of Object.keys(this.tasks).sort()) {
      const rec = this.tasks[task];
      const allAnswered = Object.values(rec.requests).every((w) => w === "answered");
      if (!allAnswered) {
        continue;
      }
      if (owed.has(task)) {
        if (rec.state !== a2a_INPUT_REQUIRED) {
          this.emitStatus(task, a2a_INPUT_REQUIRED, rec.reply);
        }
      } else {
        this.end(task, rec.failed ? a2a_FAILED : a2a_COMPLETED);
      }
    }
  }

  tasksOf(requests: Iterable<number>): string[] {
    const out = new Set<string>();
    for (const r of requests) {
      const task = this.reqTask[r];
      if (task !== undefined && task in this.tasks) {
        out.add(task);
      }
    }
    return [...out].sort();
  }
}

type SessionEffectFn = (ctx: HsmContext, inst: Session, event: HsmEvent) => void;
type SessionGuardFn = (ctx: HsmContext, inst: Session, event: HsmEvent) => boolean;

function onEvent(fn: (inst: Session, event: HsmEvent) => void): SessionEffectFn {
  return function sessionEffect(_ctx: HsmContext, inst: Session, event: HsmEvent): void {
    inst.blocked = false;
    inst.waits = inst.waits.filter(([, r]) => !r.done);
    fn(inst, event);
  };
}

// ------------------------------------------------------------------ handlers

function submitNew(inst: Session, event: HsmEvent): void {
  const [sub, reply] = event.data as [Submission, Deferred<string>];
  inst.tasks[sub.task] = new TaskRecord({
    state: a2a_SUBMITTED,
    requests: { [sub.request.id]: "queued" },
  });
  const seq = inst.emit({
    task: {
      id: sub.task,
      contextId: inst.contextId,
      status: { state: a2a_SUBMITTED },
      history: [sub.message],
    },
  });
  inst.reqTask[sub.request.id] = sub.task;
  if (inst.root !== null) {
    inst.afterWrite.push([seq, [inst.root, "user_message", sub.request]]);
  }
  resolveDeferred(reply, "accepted");
}

function submitFollowUp(inst: Session, event: HsmEvent): void {
  const [sub, reply] = event.data as [Submission, Deferred<string>];
  const rec = inst.tasks[sub.task];
  rec.requests[sub.request.id] = "queued";
  rec.reply = null;
  const nextState = rec.state === a2a_INPUT_REQUIRED ? a2a_SUBMITTED : rec.state;
  const seq = inst.emitStatus(sub.task, nextState, sub.message);
  inst.reqTask[sub.request.id] = sub.task;
  if (inst.root !== null) {
    inst.afterWrite.push([seq, [inst.root, "user_message", sub.request]]);
  }
  resolveDeferred(reply, "accepted");
}

function refuse(answer: string): SessionEffectFn {
  return onEvent((_inst, event) => {
    const [, reply] = event.data as [unknown, Deferred<string>];
    resolveDeferred(reply, answer);
  });
}

function cancelTask(inst: Session, event: HsmEvent): void {
  const [task, reply] = event.data as [string, Deferred<string>];
  const rec = inst.tasks[task];
  const reqEntries = Object.entries(rec.requests)
    .map(([k, v]) => [Number(k), v] as [number, string])
    .sort((a, b) => a[0] - b[0]);
  for (const [rid, where] of reqEntries) {
    if (where !== "queued" && inst.root !== null) {
      inst.outbox.push([inst.root, "withdraw", rid]);
    }
  }
  rec.reply = null;
  inst.end(task, a2a_CANCELED);
  resolveDeferred(reply, "accepted");
}

function answerWait(inst: Session, event: HsmEvent): void {
  const [, reply] = event.data as [number, Deferred<[number, boolean]>];
  resolveDeferred(reply, [inst.written, false]);
}

function failWait(inst: Session, event: HsmEvent): void {
  const [, reply] = event.data as [number, Deferred<[number, boolean]>];
  const error = inst.lost.splice(HEAD, 1)[0];
  failDeferred(reply, error);
}

function keepWait(inst: Session, event: HsmEvent): void {
  inst.waits.push(event.data as [number, Deferred<[number, boolean]>]);
}

function said(inst: Session, event: HsmEvent): void {
  const [text, tasks] = event.data as [string, readonly string[]];
  if (tasks.length === 0) {
    inst.say(null, text);
  }
  const uniqueTasks = [...new Set(tasks)].sort();
  for (const task of uniqueTasks) {
    if (task in inst.tasks) {
      inst.say(task, text);
    }
  }
}

function answering(inst: Session, event: HsmEvent): void {
  const [, task] = event.data as [string, string | null];
  inst.working(task);
}

function graftsMade(inst: Session, event: HsmEvent): void {
  const [grafts, held, tasks] = event.data as [string[], boolean, Record<string, readonly string[]>];
  const targetSet = held ? inst.held : inst.grafts;
  for (const g of grafts) {
    targetSet.add(g);
  }
  for (const [g, t] of Object.entries(tasks)) {
    inst.graftTasks[g] = [...t];
  }
}

function graftsMadeClosing(inst: Session, event: HsmEvent): void {
  const [grafts, _held, tasks] = event.data as [string[], boolean, Record<string, readonly string[]>];
  for (const g of grafts) {
    inst.grafts.add(g);
  }
  for (const g of inst.held) {
    inst.grafts.add(g);
  }
  inst.held.clear();
  for (const [g, t] of Object.entries(tasks)) {
    inst.graftTasks[g] = [...t];
  }
  for (const g of [...new Set(grafts)].sort()) {
    inst.outbox.push([g, "shutdown", undefined]);
  }
}

function graftReceived(inst: Session, event: HsmEvent): void {
  const child = event.data as string;
  inst.grafts.delete(child);
  inst.held.delete(child);
  const tasks = inst.graftTasks[child] ?? [];
  delete inst.graftTasks[child];
  for (const task of tasks) {
    inst.working(task);
  }
}

function graftsUndone(inst: Session, event: HsmEvent): void {
  for (const g of event.data as string[]) {
    inst.grafts.delete(g);
    inst.held.delete(g);
    delete inst.graftTasks[g];
  }
}

function restedRoot(inst: Session, event: HsmEvent): void {
  const rested = event.data as Rested;
  for (const [rid, error] of rested.answered) {
    inst.answer(rid, error);
  }
  if (rested.owed !== null) {
    inst.decide(rested.owed);
  }
}

function restedFocus(inst: Session, event: HsmEvent): void {
  const rested = event.data as Rested;
  for (const [rid, error] of rested.answered) {
    inst.answer(rid, error);
  }
  for (const task of inst.tasksOf(rested.answered.map(([rid]) => rid))) {
    const rec = inst.tasks[task];
    if (rec && rec.state !== a2a_INPUT_REQUIRED) {
      inst.emitStatus(task, a2a_INPUT_REQUIRED, rec.reply);
    }
  }
}

function reportEv(inst: Session, event: HsmEvent): void {
  const [line, fails] = event.data as [string, readonly string[]];
  for (const task of fails) {
    if (task in inst.tasks) {
      inst.tasks[task].failed = true;
    }
  }
  inst.tell(line);
}

function failureEv(inst: Session, event: HsmEvent): void {
  const incoming = event.data as unknown[];
  const errors = incoming.filter((e) => inst.lost.every((k) => e !== k));
  const waiting = inst.waits.filter(([, r]) => !r.done).map(([, r]) => r);
  if (waiting.length > 0 && errors.length > 0) {
    const err = errors.splice(HEAD, 1)[0];
    inst.waits = [];
    for (const r of waiting) {
      failDeferred(r, err);
    }
  }
  const space = Math.max(0, MAX_LOST - inst.lost.length);
  if (space > 0) {
    inst.lost.push(...errors.slice(0, space));
  }
}

function beginClosing(inst: Session, event: HsmEvent): void {
  if (event.data !== undefined && event.data !== null) {
    inst.closers.push(event.data as Deferred<void>);
  }
  inst.afterWrite = inst.afterWrite.filter(([, item]) => item[1] !== "user_message");
  inst.outbox = inst.outbox.filter((item) => item[1] !== "user_message");
  if (inst.root !== null) {
    inst.outbox.push([inst.root, "closing", undefined]);
  }
  for (const g of inst.held) {
    inst.grafts.add(g);
  }
  inst.held.clear();
  for (const g of [...inst.grafts].sort()) {
    inst.outbox.push([g, "shutdown", undefined]);
  }
}

function stashCloser(inst: Session, event: HsmEvent): void {
  if (event.data !== undefined && event.data !== null) {
    inst.closers.push(event.data as Deferred<void>);
  }
}

function rootClosed(inst: Session, _event: HsmEvent): void {
  inst.rootClosed = true;
  const flushNote: ScribeNote = [{ method: "flush" }, null];
  inst.outbox.push(["scribe", "note", flushNote]);
  for (const task of Object.keys(inst.tasks).sort()) {
    inst.end(task, a2a_FAILED, CLOSED_TEXT);
  }
}

function tellRoot(_ctx: HsmContext, inst: Session, _event: HsmEvent): void {
  inst.rootTold = true;
  if (inst.root !== null) {
    inst.outbox.push([inst.root, "shutdown", undefined]);
  }
}

function scribeFlushed(inst: Session, _event: HsmEvent): void {
  inst.scribeFlushed = true;
}

function ignore(_ctx: HsmContext, _inst: Session, _event: HsmEvent): void {
  // no-op
}

// ------------------------------------------------------------------ guards

function submitsNew(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [sub] = event.data as [Submission, Deferred<string>];
  return !sub.followUp && !(sub.task in inst.tasks) && !(sub.task in inst.ended);
}

function submitsFollowUp(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [sub] = event.data as [Submission, Deferred<string>];
  return sub.followUp && sub.task in inst.tasks;
}

function submitsToEnded(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [sub] = event.data as [Submission, Deferred<string>];
  return sub.task in inst.ended || (!sub.followUp && sub.task in inst.tasks);
}

function cancelsOpen(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [task] = event.data as [string, Deferred<string>];
  return task in inst.tasks;
}

function cancelsEnded(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [task] = event.data as [string, Deferred<string>];
  return task in inst.ended;
}

function logPast(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [cursor] = event.data as [number, Deferred<[number, boolean]>];
  return inst.written > cursor;
}

function lostKept(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const [cursor] = event.data as [number, Deferred<[number, boolean]>];
  return inst.written <= cursor && inst.lost.length > 0;
}

function restedRootGuard(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  const rested = event.data as Rested;
  return rested.owed !== null && rested.tl === inst.root;
}

function restedFocusGuard(_ctx: HsmContext, _inst: Session, event: HsmEvent): boolean {
  const rested = event.data as Rested;
  return rested.owed === null;
}

function rootClosesGuard(_ctx: HsmContext, inst: Session, event: HsmEvent): boolean {
  return event.data === inst.root && !inst.rootClosed;
}

function hasOutbox(_ctx: HsmContext, inst: Session, _event: HsmEvent): boolean {
  return inst.outbox.length > 0;
}

function writesDue(_ctx: HsmContext, inst: Session, _event: HsmEvent): boolean {
  return inst.outbox.length === 0 && inst.pending.length > 0 && !inst.blocked;
}

function rootDue(_ctx: HsmContext, inst: Session, _event: HsmEvent): boolean {
  return (
    inst.outbox.length === 0 &&
    !(inst.pending.length > 0 && !inst.blocked) &&
    inst.grafts.size === 0 &&
    !inst.rootTold
  );
}

function stopsNow(_ctx: HsmContext, inst: Session, _event: HsmEvent): boolean {
  return (
    inst.rootClosed &&
    inst.scribeFlushed &&
    inst.outbox.length === 0 &&
    (inst.pending.length === 0 || inst.blocked) &&
    inst.rootTold
  );
}

// ------------------------------------------------------------------ flush / write / close activities

function sendHead(_ctx: HsmContext, inst: Session, _event: HsmEvent): void {
  const [dest, name, data] = inst.outbox.splice(HEAD, 1)[0];
  const machine = dest === "scribe" ? inst.machines.scribe : inst.machines.timelines[dest];
  if (name === "user_message") {
    const req = data as Request;
    const task = inst.reqTask[req.id];
    const rec = task !== undefined ? inst.tasks[task] : undefined;
    if (rec && rec.requests[req.id] === "queued") {
      rec.requests[req.id] = "delivered";
    }
  }
  forward(machine, name, data);
}

function tick(_ctx: HsmContext, inst: Session, _event: HsmEvent): void {
  sendSelf(inst, "sent");
}

function writeEvents(inst: Session, _event: HsmEvent): number {
  return inst.machines.host.appendEvents([...inst.pending]);
}

function written(_ctx: HsmContext, inst: Session, event: HsmEvent): void {
  const pos = Math.max(inst.written, event.data as number);
  inst.written = pos;
  inst.pending = inst.pending.filter(([s]) => s > pos);
  const due = inst.afterWrite.filter(([s]) => s <= pos).map(([, item]) => item);
  inst.afterWrite = inst.afterWrite.filter(([s]) => s > pos);
  inst.outbox.push(...due);
  const passed = inst.waits.filter(([c]) => c < pos).map(([, r]) => r);
  inst.waits = inst.waits.filter(([c, r]) => c >= pos && !r.done);
  inst.attempts = NONE_YET;
  for (const reply of passed) {
    resolveDeferred(reply, [pos, false]);
  }
}

function writeFailed(_ctx: HsmContext, inst: Session, event: HsmEvent): void {
  const error = event.data;
  const waiting = inst.waits.map(([, r]) => r);
  const attempts = inst.attempts + 1;
  inst.waits = [];
  inst.attempts = attempts < MAX_WRITE_ATTEMPTS ? attempts : NONE_YET;
  inst.blocked = attempts >= MAX_WRITE_ATTEMPTS;
  inst.writeError = error;
  for (const reply of waiting) {
    failDeferred(reply, error);
  }
}

function closed(_ctx: HsmContext, inst: Session, _event: HsmEvent): void {
  const errors: unknown[] = [
    ...inst.stopErrors,
    ...(inst.blocked && inst.writeError ? [inst.writeError] : []),
  ];
  const closers = [...inst.closers];
  const waits = inst.waits.map(([, r]) => r);
  inst.closers = [];
  inst.waits = [];
  inst.stopErrors = [];
  if (closers.length > 0 && errors.length > 0) {
    const [first, ...rest] = closers;
    const err = errors.length === 1 ? errors[0] : new AggregateError(errors, "closing failed");
    failDeferred(first, err);
    for (const reply of rest) {
      resolveDeferred(reply, undefined);
    }
  } else {
    for (const reply of closers) {
      resolveDeferred(reply, undefined);
    }
  }
  for (const reply of waits) {
    resolveDeferred(reply, [inst.written, true]);
  }
}

function answerClosed(_ctx: HsmContext, inst: Session, event: HsmEvent): void {
  const data = event.data;
  if (event.name === "events_wait") {
    const [, reply] = data as [number, Deferred<[number, boolean]>];
    resolveDeferred(reply, [inst.written, true]);
  } else if (event.name === "submit" || event.name === "cancel_task") {
    const [, reply] = data as [unknown, Deferred<string>];
    resolveDeferred(reply, "closing");
  } else {
    resolveDeferred(replyOf(data), undefined);
  }
}

async function stopMachines(ctx: HsmContext, inst: Session, _event: HsmEvent): Promise<void> {
  const machines = [...Object.values(inst.machines.timelines), inst.machines.scribe];
  const errors: unknown[] = [];
  for (const sm of machines) {
    if (sm && sm.state()) {
      try {
        await hsmRuntime.stop(sm);
      } catch (e) {
        const failure = classifyFailure(ctx, e);
        if (failure !== null) {
          errors.push(failure);
        }
      }
    }
  }
  if (!ctx.done) {
    void inst.dispatch(inst.context(), makeEvent("stopped", errors));
  }
}

function takeStopErrors(_ctx: HsmContext, inst: Session, event: HsmEvent): void {
  inst.stopErrors = [...(event.data as unknown[])];
}

function stopCrashed(_ctx: HsmContext, inst: Session, event: HsmEvent): void {
  inst.stopErrors = [event.data];
}

function stopsClean(_ctx: HsmContext, _inst: Session, event: HsmEvent): boolean {
  const errors = event.data as unknown[];
  return errors.length === 0;
}

function tellStopErrors(inst: Session, _event: HsmEvent): [number, unknown[]] {
  const failed: unknown[] = [];
  let position = inst.written;
  for (const error of [...inst.stopErrors]) {
    try {
      const [line] = inst.machines.host.report("machine", null, [], error, false, false, []);
      if (line !== null) {
        const seq = Math.max(inst.nextSeq, position + 1);
        position = inst.machines.host.appendEvents([
          [seq, { message: inst.message(seq, null, line, true) }],
        ]);
      }
    } catch (e) {
      failed.push(e);
    }
  }
  return [position, failed];
}

function told(ctx: HsmContext, inst: Session, event: HsmEvent): void {
  const [position, failed] = event.data as [number, unknown[]];
  inst.written = Math.max(inst.written, position);
  inst.nextSeq = Math.max(inst.nextSeq, position + 1);
  inst.stopErrors.push(...failed);
  closed(ctx, inst, event);
}

function tellCrashed(ctx: HsmContext, inst: Session, event: HsmEvent): void {
  inst.stopErrors.push(event.data);
  closed(ctx, inst, event);
}

// ------------------------------------------------------------------ graph

type TakeBranch = readonly [SessionGuardFn | null, SessionEffectFn];
type TakeSpec = readonly [string, readonly TakeBranch[]];

function writer(flush: HsmPart[], takes: readonly TakeSpec[]): HsmPart[] {
  const atReady: HsmPart[] = [];
  const onComposite: HsmPart[] = [];
  for (const [name, branches] of takes) {
    for (const [g, eff] of branches) {
      const extra = g !== null ? [guard<Session>(g)] : [];
      atReady.push(transition(...on(name), target("../flush"), ...extra, effect<Session>(eff)));
      onComposite.push(transition(...on(name), ...extra, effect<Session>(eff)));
    }
  }
  return [
    ...onComposite,
    transition(...on("sent", "written", "write_failed"), effect<Session>(ignore)),
    initial(target("ready")),
    state("ready", ...atReady),
    choice("flush", ...flush),
    state("sending", entry<Session>(tick), transition(...on("sent"), target("../flush"))),
    state(
      "writing",
      io<Session>("written", writeEvents),
      defer("shutdown"),
      transition(...on("written"), target("../flush"), effect<Session>(written)),
      transition(...on(ErrorEvent), target("../flush"), effect<Session>(writeFailed)),
    ),
  ];
}

const COMMON_TAKES: readonly TakeSpec[] = [
  [
    "events_wait",
    [
      [logPast, onEvent(answerWait)],
      [lostKept, onEvent(failWait)],
      [null, onEvent(keepWait)],
    ],
  ],
  ["said", [[null, onEvent(said)]]],
  ["answering", [[null, onEvent(answering)]]],
  ["graft_received", [[null, onEvent(graftReceived)]]],
  ["grafts_undone", [[null, onEvent(graftsUndone)]]],
  [
    "rested",
    [
      [restedRootGuard, onEvent(restedRoot)],
      [restedFocusGuard, onEvent(restedFocus)],
      [null, ignore],
    ],
  ],
  ["report", [[null, onEvent(reportEv)]]],
  ["failure", [[null, onEvent(failureEv)]]],
  ["scribe_flushed", [[null, onEvent(scribeFlushed)]]],
];

const OPEN_TAKES: readonly TakeSpec[] = [
  ...COMMON_TAKES,
  [
    "submit",
    [
      [submitsNew, onEvent(submitNew)],
      [submitsFollowUp, onEvent(submitFollowUp)],
      [submitsToEnded, refuse("terminal")],
      [null, refuse("not_found")],
    ],
  ],
  [
    "cancel_task",
    [
      [cancelsOpen, onEvent(cancelTask)],
      [cancelsEnded, refuse("terminal")],
      [null, refuse("not_found")],
    ],
  ],
  ["grafts_made", [[null, onEvent(graftsMade)]]],
];

const CLOSING_TAKES: readonly TakeSpec[] = [
  ...COMMON_TAKES,
  ["submit", [[null, refuse("closing")]]],
  ["cancel_task", [[null, refuse("closing")]]],
  ["grafts_made", [[null, onEvent(graftsMadeClosing)]]],
  ["shutdown", [[null, onEvent(stashCloser)]]],
  [
    "root_closed",
    [
      [rootClosesGuard, onEvent(rootClosed)],
      [null, ignore],
    ],
  ],
];

const TAKEN: string[] = [...new Set([...OPEN_TAKES, ...CLOSING_TAKES].map(([name]) => name))].sort();

export const SESSION = defineModel(
  "Session",
  initial(target("open")),
  transition(...on(...REQUESTS, "when_queued", "rest_request"), effect(refuseRequest)),
  state(
    "open",
    transition(...on("shutdown"), target("../closing/flush"), effect<Session>(onEvent(beginClosing))),
    ...writer(
      [
        transition(target("sending"), guard<Session>(hasOutbox), effect<Session>(sendHead)),
        transition(target("writing"), guard<Session>(writesDue)),
        transition(target("ready")),
      ],
      OPEN_TAKES,
    ),
  ),
  state(
    "closing",
    ...writer(
      [
        transition(target("sending"), guard<Session>(hasOutbox), effect<Session>(sendHead)),
        transition(target("writing"), guard<Session>(writesDue)),
        transition(target("sending"), guard<Session>(rootDue), effect<Session>(tellRoot, sendHead)),
        transition(target("../ending"), guard<Session>(stopsNow)),
        transition(target("ready")),
      ],
      CLOSING_TAKES,
    ),
  ),
  state(
    "ending",
    transition(...on(...TAKEN), effect<Session>(answerClosed)),
    initial(target("stopping")),
    state(
      "stopping",
      activity<Session>(stopMachines),
      transition(...on("stopped"), target("../closed"), guard<Session>(stopsClean), effect<Session>(closed)),
      transition(...on("stopped"), target("../telling"), effect<Session>(takeStopErrors)),
      transition(...on(ErrorEvent), target("../telling"), effect<Session>(stopCrashed)),
    ),
    state(
      "telling",
      io<Session>("told", tellStopErrors),
      transition(...on("told"), target("../closed"), effect<Session>(told)),
      transition(...on(ErrorEvent), target("../closed"), effect<Session>(tellCrashed)),
    ),
    state("closed"),
  ),
);
