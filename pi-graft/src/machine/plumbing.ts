/**
 * Lightweight HSM plumbing: Deferred<T>, AbortSignal bridge, event dispatch, and I/O activity wrappers.
 *
 * Faithful TypeScript port of `graft/machine/plumbing.py` on `@stateforward/hsm.ts`.
 *
 * Only activities perform I/O and can fail (handled via `hsm/error` or typed outcome events).
 * Pure guards, effects, entries, and exits run synchronously (as required by `@stateforward/hsm.ts`).
 */

import * as hsm from "@stateforward/hsm.ts";
import {
  Aborted,
  CancelledError,
  STATE_HEAD,
  TransitionRefused,
  type ScribeAction,
  type ScribeNote,
} from "./types.js";

// ------------------------------------------------------------------ HSM builder aliases
// Using untyped builder wrappers prevents TypeScript's deep recursive tuple validation from
// blowing the instantiation stack on large UML models while executing 100% genuine
// `@stateforward/hsm.ts` runtime models and `DefaultModelValidator` topology validation.

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type HsmPart = any;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type HsmEvent = { name: string; data?: any; kind?: number };
export type HsmContext = hsm.Context;
export type HsmInstance = hsm.Instance;

export const ErrorEvent = hsm.ErrorEvent;
export const EventKind = hsm.EventKind;

export function makeEvent(name: string, data?: unknown): hsm.Event {
  return {
    kind: hsm.EventKind,
    name,
    data,
  } as hsm.Event;
}

export function defineModel(name: string, ...parts: HsmPart[]): hsm.Model {
  return (hsm.Define as (...args: HsmPart[]) => hsm.Model)(name, ...parts);
}

export function state(name: string, ...parts: HsmPart[]): HsmPart {
  return (hsm.State as (...args: HsmPart[]) => HsmPart)(name, ...parts);
}

export function initial(...parts: HsmPart[]): HsmPart {
  return (hsm.Initial as (...args: HsmPart[]) => HsmPart)(...parts);
}

export function finalState(name: string): HsmPart {
  return hsm.Final(name);
}

export function choice(name: string, ...parts: HsmPart[]): HsmPart {
  return (hsm.Choice as (...args: HsmPart[]) => HsmPart)(name, ...parts);
}

export function transition(...parts: HsmPart[]): HsmPart {
  return (hsm.Transition as (...args: HsmPart[]) => HsmPart)(...parts);
}

export function target(name: string): HsmPart {
  return hsm.Target(name);
}

/**
 * `@stateforward/hsm.ts` `On()` accepts one event at a time; this spreads multiple events cleanly
 * into a `transition(...)` call (matching Python's variadic `hsm.On(*events)`).
 */
export function on(...events: Array<string | typeof hsm.ErrorEvent>): HsmPart[] {
  return events.map((ev) => (hsm.On as (e: unknown) => HsmPart)(ev));
}

export function defer(...eventNames: string[]): HsmPart {
  return (hsm.Defer as (...names: string[]) => HsmPart)(...eventNames);
}

export function guard<TInst extends hsm.Instance = hsm.Instance>(
  fn: (ctx: hsm.Context, inst: TInst, event: HsmEvent) => boolean,
): HsmPart {
  return (hsm.Guard as (f: unknown) => HsmPart)(fn);
}

export function effect<TInst extends hsm.Instance = hsm.Instance>(
  ...fns: Array<(ctx: hsm.Context, inst: TInst, event: HsmEvent) => void>
): HsmPart {
  return (hsm.Effect as (...f: unknown[]) => HsmPart)(...fns);
}

export function entry<TInst extends hsm.Instance = hsm.Instance>(
  ...fns: Array<(ctx: hsm.Context, inst: TInst, event: HsmEvent) => void>
): HsmPart {
  return (hsm.Entry as (...f: unknown[]) => HsmPart)(...fns);
}

export function exit<TInst extends hsm.Instance = hsm.Instance>(
  ...fns: Array<(ctx: hsm.Context, inst: TInst, event: HsmEvent) => void>
): HsmPart {
  return (hsm.Exit as (...f: unknown[]) => HsmPart)(...fns);
}

export function rawActivity<TInst extends hsm.Instance = hsm.Instance>(
  fn: (ctx: hsm.Context, inst: TInst, event: HsmEvent) => Promise<void> | void,
): HsmPart {
  return (hsm.Activity as (f: unknown) => HsmPart)(fn);
}

/**
 * Runtime indirection for `hsm.Started` and `hsm.Stop`, defaulting directly to `@stateforward/hsm.ts`.
 * Allows unit tests to inject startup/shutdown delays or failures in ESM modules.
 */
export const hsmRuntime: {
  started: (
    ctx: hsm.Context | null | undefined,
    instance: hsm.Instance,
    model: hsm.Model,
    config?: hsm.Config,
  ) => Promise<hsm.Instance>;
  stop: (instance: hsm.Instance) => Promise<void>;
} = {
  started: (ctx, instance, model, config) =>
    (hsm.Started as unknown as (
      c: hsm.Context | null | undefined,
      i: hsm.Instance,
      m: hsm.Model,
      cfg?: hsm.Config,
    ) => Promise<hsm.Instance>)(ctx, instance, model, config),
  stop: (instance) => hsm.Stop(instance),
};

// ------------------------------------------------------------------ Deferred<T>

const DEFERRED_BRAND = Symbol("pi-graft.Deferred");

/**
 * Future-like deferred promise with synchronous `.done`, `.cancelled`, `.error`, and `.cancel()`.
 * Mirrors Python `asyncio.Future` semantics required by the state machines.
 */
export class Deferred<T = unknown> {
  readonly [DEFERRED_BRAND] = true;
  readonly promise: Promise<T>;
  private _done = false;
  private _cancelled = false;
  private _error: unknown | null = null;
  private _resolve!: (value: T) => void;
  private _reject!: (reason: unknown) => void;

  constructor() {
    this.promise = new Promise<T>((resolve, reject) => {
      this._resolve = resolve;
      this._reject = reject;
    });
    // Prevent Node from crashing with UnhandledPromiseRejection when a request's deferred
    // is rejected or cancelled before a caller attaches `.catch()` / `await`.
    this.promise.catch(() => {});
  }

  get done(): boolean {
    return this._done;
  }

  get cancelled(): boolean {
    return this._cancelled;
  }

  get error(): unknown | null {
    return this._cancelled ? null : this._error;
  }

  resolve(value: T): void {
    if (this._done) {
      return;
    }
    this._done = true;
    this._resolve(value);
  }

  reject(error: unknown): void {
    if (this._done) {
      return;
    }
    this._done = true;
    this._error = error;
    this._reject(error);
  }

  cancel(reason = "cancelled"): boolean {
    if (this._done) {
      return false;
    }
    this._done = true;
    this._cancelled = true;
    this._reject(new CancelledError(reason));
    return true;
  }
}

export function isDeferred(value: unknown): value is Deferred<unknown> {
  return value !== null && typeof value === "object" && DEFERRED_BRAND in value;
}

export function resolveDeferred<T>(
  reply: Deferred<T> | null | undefined,
  value?: NoInfer<T>,
): void {
  if (reply && !reply.done) {
    reply.resolve(value as T);
  }
}

export function failDeferred<T>(reply: Deferred<T> | null | undefined, error: unknown): void {
  if (reply && !reply.done) {
    reply.reject(error instanceof Error ? error : new Error(described(error)));
  }
}

// ------------------------------------------------------------------ error formatting & cancellation

/** Format an error as '<type>: <message>', guarding against broken toString/name. */
export function described(error: unknown): string {
  if (error instanceof Error) {
    let name = "Error";
    try {
      if (typeof error.name === "string" && error.name.length > 0) {
        name = error.name;
      }
    } catch {
      name = "Error";
    }
    try {
      const msg = String(error.message ?? "");
      return msg ? `${name}: ${msg}` : name;
    } catch {
      return name;
    }
  }
  try {
    const text = String(error);
    return text || "error";
  } catch {
    return "error";
  }
}

export function isAbortLikeError(error: unknown): boolean {
  if (error instanceof CancelledError) {
    return true;
  }
  if (error instanceof Error && (error.name === "AbortError" || error.name === "CancelledError")) {
    return true;
  }
  return false;
}

/**
 * Bridge `@stateforward/hsm.ts` `Context` cancellation (`ctx.done` / `ctx.addEventListener("done")`)
 * to a standard Web `AbortSignal` for async host I/O.
 */
export function contextToAbortSignal(ctx: hsm.Context): {
  signal: AbortSignal;
  dispose: () => void;
} {
  const controller = new AbortController();
  if (ctx.done) {
    controller.abort(new CancelledError("state exited"));
    return { signal: controller.signal, dispose: () => {} };
  }
  const onDone = (): void => {
    controller.abort(new CancelledError("state exited"));
  };
  ctx.addEventListener("done", onDone);
  return {
    signal: controller.signal,
    dispose: () => {
      ctx.removeEventListener("done", onDone);
    },
  };
}

/**
 * Classify an error caught inside an async activity.
 *
 * Returns `null` if the error is a normal cancellation caused by leaving the state (`ctx.done === true`).
 * Returns a `Error` for any real failure (including external aborts while still in the state).
 */
export function classifyFailure(ctx: hsm.Context, error: unknown): Error | null {
  if (isAbortLikeError(error)) {
    if (ctx.done) {
      return null;
    }
    return new Error(`cancelled from outside: ${described(error)}`, { cause: error });
  }
  if (error instanceof Error) {
    return error;
  }
  return new Aborted(described(error), { cause: error });
}

// ------------------------------------------------------------------ dispatch helpers

export interface MachineAware extends hsm.Instance {
  machines: {
    session: hsm.Instance | null;
    scribe: hsm.Instance | null;
    timelines: Record<string, hsm.Instance>;
  };
}

export function send(targetInst: hsm.Instance, event: hsm.Event): Promise<void> {
  return hsm.Dispatch(null, targetInst, event);
}

export function forward(targetInst: hsm.Instance | null | undefined, name: string, data?: unknown): void {
  if (targetInst) {
    void hsm.Dispatch(null, targetInst, makeEvent(name, data));
  }
}

export function sendSelf(inst: hsm.Instance, name: string, data?: unknown): void {
  void hsm.Dispatch(null, inst, makeEvent(name, data));
}

export function sendSession(inst: MachineAware, name: string, data?: unknown): void {
  forward(inst.machines.session, name, data);
}

/** Fire-and-forget write routed through the scribe machine. */
export function sendNote(inst: MachineAware, action: ScribeAction, keep: unknown | null = null): void {
  const payload: ScribeNote = [action, keep];
  forward(inst.machines.scribe, "note", payload);
}

export async function ask<T>(
  targetInst: hsm.Instance,
  name: string,
  build: (reply: Deferred<T>) => unknown,
): Promise<T> {
  const reply = new Deferred<T>();
  void hsm.Dispatch(null, targetInst, makeEvent(name, build(reply)));
  return await reply.promise;
}

// ------------------------------------------------------------------ activity wrappers

export interface ActivityTracked extends hsm.Instance {
  awaitCancelledActivities?: () => Promise<void> | null;
}

/**
 * Wrap an async activity so non-Error failures become `Aborted` (dispatched as `hsm/error`)
 * and state-exit cancellations exit quietly without raising `hsm/error`.
 */
export function activity<TInst extends hsm.Instance>(
  work: (ctx: hsm.Context, inst: TInst, event: HsmEvent) => Promise<void>,
): HsmPart {
  async function wrapped(ctx: hsm.Context, inst: TInst, event: HsmEvent): Promise<void> {
    try {
      await work(ctx, inst, event);
    } catch (error) {
      const failure = classifyFailure(ctx, error);
      if (failure === null) {
        return;
      }
      throw failure;
    }
  }
  return rawActivity(wrapped);
}

/**
 * Wrap a synchronous I/O function as a state activity dispatching `done` with its return value.
 *
 * If the instance has any cancelled concurrent activity still unwinding its abort cleanup
 * (e.g. a cancelled `runBusy`/`runBackground`/`prepareBranch`), waits for it first so exit-target
 * writes (`closeToolUses`, `recordJoin`, `rollBackBranch`) never race with run teardown.
 * Otherwise executes synchronously with zero extra microtask overhead.
 */
export function io<TInst extends ActivityTracked, TResult = unknown>(
  done: string,
  work: (inst: TInst, event: HsmEvent) => TResult,
): HsmPart {
  async function wrapped(ctx: hsm.Context, inst: TInst, event: HsmEvent): Promise<void> {
    const pendingCleanup = inst.awaitCancelledActivities?.() ?? null;
    if (pendingCleanup !== null) {
      await pendingCleanup;
      if (ctx.done) {
        return;
      }
    }
    let result: TResult;
    try {
      result = work(inst, event);
    } catch (error) {
      const failure = classifyFailure(ctx, error);
      if (failure === null) {
        return;
      }
      throw failure;
    }
    if (!ctx.done) {
      void inst.dispatch(inst.context(), makeEvent(done, result));
    }
  }
  return rawActivity(wrapped);
}

// ------------------------------------------------------------------ status mirror helpers

export interface MirroredTimeline extends MachineAware {
  timelineId: string;
  ended: string;
}

export function mirrored(status: string): HsmPart {
  function mirror(_ctx: hsm.Context, inst: MirroredTimeline, _event: HsmEvent): void {
    sendNote(inst, { method: "mirror", tl: inst.timelineId, status });
  }
  return entry(mirror);
}

export function into(status: string): HsmPart {
  function mirror(_ctx: hsm.Context, inst: MirroredTimeline, _event: HsmEvent): void {
    inst.ended = status;
    sendNote(inst, { method: "mirror", tl: inst.timelineId, status });
  }
  return effect(mirror);
}

// ------------------------------------------------------------------ refusal helpers

export function replyOf(data: unknown): Deferred<unknown> | null {
  if (isDeferred(data)) {
    return data;
  }
  if (Array.isArray(data)) {
    for (let i = data.length - 1; i >= 0; i--) {
      if (isDeferred(data[i])) {
        return data[i] as Deferred<unknown>;
      }
    }
    return null;
  }
  if (data !== null && typeof data === "object" && "reply" in data) {
    const candidate = (data as { reply?: unknown }).reply;
    return isDeferred(candidate) ? candidate : null;
  }
  return null;
}

export function refuseRequest(_ctx: hsm.Context, inst: hsm.Instance, event: HsmEvent): void {
  const parts = inst.state().split("/");
  const where = parts.length > STATE_HEAD ? parts.slice(STATE_HEAD).join("/") : "stopped";
  const label = "timelineId" in inst ? String((inst as { timelineId: string }).timelineId) : "session";
  failDeferred(
    replyOf(event.data),
    new TransitionRefused(`${label}: '${event.name}' refused in state ${where}`),
  );
}
