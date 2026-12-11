import { afterEach, describe, expect, it } from "vitest";
import { metrics } from "@opentelemetry/api";
import {
  Branch,
  CANCELLED,
  Cancel,
  CancelCall,
  CancelledError,
  Deferred,
  MAX_JOIN_ATTEMPTS,
  Machines,
  Request,
  Submission,
  ToolCall,
  TransitionRefused,
  Unwritten,
  a2a_CANCELED,
  a2a_COMPLETED,
  a2a_INPUT_REQUIRED,
  a2a_SUBMITTED,
  a2a_WORKING,
  described,
  hsmRuntime,
  makeMode,
  makeQueuedJoin,
  makeRunOutcome,
  type BranchResult,
  type CancelResult,
  type Host,
  type Prepared,
  type QueuedJoin,
  type RunOutcome,
  type TimelineRole,
  type ToolUseLike,
} from "../src/machine/index.js";
import { resetMetricsCache } from "../src/telemetry.js";

const GUARD_MS = 3000;

function withTimeout<T>(promise: Promise<T>, ms = GUARD_MS): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`Timed out after ${ms}ms`));
    }, ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      },
    );
  });
}

type LogEntry = unknown[];

/**
 * Scripted host mirroring `tests/test_machine.py`'s `Host`.
 * Records every call the machines make; runs wait until ended/failed/aborted by the test.
 */
class FakeHost implements Host {
  log: LogEntry[] = [];
  status: Record<string, string> = {};
  runs: Record<string, Deferred<RunOutcome>> = {};
  reports: Array<[string, string[], string]> = [];
  failingJoins: Set<string> = new Set();
  joinReasons: Record<string, string> = {};
  failCommit = false;
  hold: Deferred<void> | null = null;
  holdTl: string | null = null;
  toolGate: Deferred<void> | null = null;
  watches: Array<[unknown[], Deferred<LogEntry>]> = [];
  events: Array<[number, Record<string, unknown>]> = [];
  wakeMap: Record<string, boolean> = {};
  canForkMap: Record<string, boolean> = {};

  // Optional fault-injection hooks
  onBeginRequest?: (tl: string, text: string) => number;
  onMarkWithdrawn?: (timelines: string[], rows: number[]) => void;
  onPrepareBranch?: (src: string, branch: Branch, signal: AbortSignal) => Promise<Prepared | string>;
  onRollBackBranch?: (src: string) => void;
  onCommitBranch?: (src: string, branch: Branch) => string;
  onStoreResult?: (tl: string, use: ToolUseLike, content: string, isError: boolean) => void;
  onCloseToolUses?: (tl: string, known: Record<string, [string, boolean]>) => void;
  onApplyJoin?: (src: string, join: QueuedJoin, running: string[]) => [boolean, boolean];
  onCancelText?: (call: CancelCall, outcomes: Record<string, string>) => [string, boolean];
  onJoinOf?: (tl: string, reason: string, focus?: boolean) => QueuedJoin;
  onReport?: (
    kind: string,
    src: string | null,
    branches: string[],
    error: unknown,
    quiet: boolean,
    background: boolean,
    fails?: readonly string[],
  ) => [string | null, readonly string[]];

  record(...entry: unknown[]): void {
    this.log.push(entry);
    for (const watch of [...this.watches]) {
      const [prefix, seen] = watch;
      const matches = prefix.every((val, i) => entry[i] === val);
      if (matches) {
        const idx = this.watches.indexOf(watch);
        if (idx !== -1) {
          this.watches.splice(idx, 1);
        }
        seen.resolve(entry);
      }
    }
  }

  next(...prefix: unknown[]): Promise<LogEntry> {
    const seen = new Deferred<LogEntry>();
    this.watches.push([prefix, seen]);
    return seen.promise;
  }

  logged(...prefix: unknown[]): LogEntry[] {
    return this.log.filter((e) => prefix.every((val, i) => e[i] === val));
  }

  private async runWait(tl: string, signal: AbortSignal): Promise<RunOutcome> {
    const deferred = new Deferred<RunOutcome>();
    this.runs[tl] = deferred;

    const onAbort = (): void => {
      deferred.cancel("aborted");
    };
    if (signal.aborted) {
      deferred.cancel("aborted");
    } else {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    try {
      return await deferred.promise;
    } catch (err) {
      if (err instanceof CancelledError || signal.aborted) {
        this.record("run_cancelled", tl);
        if (this.hold !== null && (this.holdTl === null || this.holdTl === tl)) {
          await this.hold.promise;
        }
      }
      throw err;
    } finally {
      signal.removeEventListener("abort", onAbort);
      if (this.runs[tl] === deferred) {
        delete this.runs[tl];
      }
    }
  }

  async runBusy(
    tl: string,
    _kind: TimelineRole,
    woken: Array<[string, string]> | null,
    _tasks: readonly string[],
    signal: AbortSignal,
  ): Promise<RunOutcome> {
    if (woken !== null) {
      this.record("wake", woken.map(([c]) => c), false);
    }
    this.record("run", tl, woken !== null ? "wake" : "turn");
    return await this.runWait(tl, signal);
  }

  async runBackground(tl: string, signal: AbortSignal): Promise<RunOutcome> {
    this.record("run", tl, "background");
    return await this.runWait(tl, signal);
  }

  end(tl: string, result: RunOutcome = makeRunOutcome("replied")): void {
    const d = this.runs[tl];
    delete this.runs[tl];
    d.resolve(result);
  }

  fail(tl: string, error: Error): void {
    const d = this.runs[tl];
    delete this.runs[tl];
    d.reject(error);
  }

  mirror(tl: string, status: string): void {
    this.status[tl] = status;
    this.record("status", tl, status);
  }

  beginRequest(tl: string, text: string): number {
    if (this.onBeginRequest) {
      return this.onBeginRequest(tl, text);
    }
    this.record("request", tl, text);
    return this.log.length;
  }

  markWithdrawn(timelines: string[], rows: number[]): void {
    if (this.onMarkWithdrawn) {
      this.onMarkWithdrawn(timelines, rows);
      return;
    }
    this.record("withdrawn", [...timelines], [...rows]);
  }

  async prepareBranch(src: string, branch: Branch, signal: AbortSignal): Promise<Prepared | string> {
    if (this.onPrepareBranch) {
      return await this.onPrepareBranch(src, branch, signal);
    }
    this.record("prepare", src);
    return {
      pairs: branch.pairs,
      data: null,
      wake: Object.keys(this.wakeMap).length > 0 ? { ...this.wakeMap } : branch.wake,
      canFork: Object.keys(this.canForkMap).length > 0 ? { ...this.canForkMap } : branch.canFork,
    };
  }

  commitBranch(src: string, branch: Branch): string {
    if (this.onCommitBranch) {
      return this.onCommitBranch(src, branch);
    }
    if (this.failCommit) {
      throw new Error("disk full");
    }
    this.record("commit", src, branch.pairs.map(([g]) => g));
    return "branched";
  }

  rollBackBranch(src: string): void {
    if (this.onRollBackBranch) {
      this.onRollBackBranch(src);
      return;
    }
    this.record("roll_back", src);
  }

  refuseBranch(_src: string, _branch: Branch, why: string, _error: unknown | null): string {
    return `refused: ${why}`;
  }

  storeResult(tl: string, use: ToolUseLike, content: string, isError: boolean): void {
    if (this.onStoreResult) {
      this.onStoreResult(tl, use, content, isError);
      return;
    }
    this.record("result", tl, use.id, content, isError);
  }

  async callTool(tl: string, use: ToolUseLike, signal: AbortSignal): Promise<[string, boolean]> {
    this.record("tool", tl, use.id);
    if (this.toolGate !== null) {
      await new Promise<void>((resolve, reject) => {
        const onAbort = () => reject(new CancelledError("tool aborted"));
        if (signal.aborted) {
          reject(new CancelledError("tool aborted"));
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
        this.toolGate!.promise.then(
          () => {
            signal.removeEventListener("abort", onAbort);
            resolve();
          },
          (err) => {
            signal.removeEventListener("abort", onAbort);
            reject(err);
          },
        );
      });
    }
    return ["ran", false];
  }

  closeToolUses(tl: string, known: Record<string, [string, boolean]>): void {
    if (this.onCloseToolUses) {
      this.onCloseToolUses(tl, known);
      return;
    }
    this.record("close", tl, { ...known });
  }

  recordJoin(child: string, reason: string): void {
    this.record("reason", child, reason);
  }

  applyJoin(src: string, join: QueuedJoin, running: string[]): [boolean, boolean] {
    if (this.onApplyJoin) {
      return this.onApplyJoin(src, join, running);
    }
    if (this.failingJoins.has(join.child)) {
      throw new Error(`cannot apply ${join.child}`);
    }
    this.record("apply", join.child, join.reason);
    return [true, false];
  }

  cancelText(call: CancelCall, outcomes: Record<string, string>): [string, boolean] {
    if (this.onCancelText) {
      return this.onCancelText(call, outcomes);
    }
    const sorted = Object.entries(outcomes).sort(([a], [b]) => a.localeCompare(b));
    const isErr = !Object.values(outcomes).some((v) => v === CANCELLED);
    return [JSON.stringify(sorted), isErr];
  }

  report(
    kind: string,
    src: string | null,
    branches: string[],
    error: unknown,
    quiet: boolean,
    background: boolean,
    fails: readonly string[] = [],
  ): [string | null, readonly string[]] {
    if (this.onReport) {
      return this.onReport(kind, src, branches, error, quiet, background, fails);
    }
    const msg = error instanceof Error ? error.message : String(error);
    this.reports.push([kind, [...branches], msg]);
    this.record("report", kind, [...branches], msg);
    return [`(harness error: ${described(error)})`, [...fails]];
  }

  appendEvents(events: Array<[number, Record<string, unknown>]>): number {
    this.events.push(...events);
    return events.length > 0 ? events[events.length - 1][0] : 0;
  }

  flush(): void {
    // no-op
  }

  graftFailed(tl: string, error: unknown): void {
    this.record("graft_failed", tl, error instanceof Error ? error.message : String(error));
  }

  abandonBranch(_src: string, grafts: string[]): void {
    this.record("abandoned", [...grafts]);
  }

  joinOf(tl: string, reason: string, focus = false): QueuedJoin {
    if (this.onJoinOf) {
      return this.onJoinOf(tl, reason, focus);
    }
    return makeQueuedJoin(tl, this.joinReasons[tl] ?? reason, null);
  }

  recover(
    tl: string,
    known: Record<string, [string, boolean]>,
    closeCalls: boolean,
    _viewers: string[],
    rows: number[],
    _cancels: Array<[CancelCall, Record<string, string>]>,
  ): void {
    this.record("recover", tl, { ...known }, closeCalls, [...rows]);
  }

  trace(_text: string): void {}
  traceLine(_text: string): void {}
}

function holders(host: FakeHost): string[] {
  return Object.entries(host.status)
    .filter(([, s]) => s === "active" || s === "joining")
    .map(([t]) => t)
    .sort();
}

const requestIds = new WeakMap<Deferred<unknown>, number>();

async function started(): Promise<{ host: FakeHost; m: Machines }> {
  const host = new FakeHost();
  const m = new Machines(host);
  await m.startRoot("o");
  return { host, m };
}

async function say(m: Machines, text: string): Promise<Deferred<unknown>> {
  const req = m.request(text);
  requestIds.set(req.reply, req.id);
  await m.send("o", "user_message", req);
  return req.reply;
}

async function withdraw(m: Machines, reply: Deferred<unknown>): Promise<void> {
  const id = requestIds.get(reply);
  if (id === undefined) {
    throw new Error("unknown reply deferred");
  }
  await m.send("o", "withdraw", id);
}

async function branch(
  m: Machines,
  pairs: Array<[string, boolean]>,
  opts: { tl?: string; wake?: Record<string, boolean>; canFork?: Record<string, boolean> } = {},
): Promise<BranchResult> {
  return await m.ask<BranchResult>(
    opts.tl ?? "o",
    "branch_request",
    (reply) =>
      new Branch({
        use: { id: "k" },
        reply,
        store: true,
        pairs,
        wake: opts.wake,
        canFork: opts.canFork,
      }),
  );
}

async function cancel(m: Machines, tl: string, ids: string[]): Promise<CancelResult> {
  const call = new CancelCall({ use: { id: "x" }, ids, problems: [] });
  return await m.ask<CancelResult>(
    tl,
    "cancel_request",
    (reply) => new Cancel({ calls: [call], reply }),
  );
}

async function atRest(m: Machines, tl = "o"): Promise<string> {
  return await withTimeout(m.ask<string>(tl, "rest_request", (r) => r));
}

async function drivenTurn(m: Machines): Promise<string> {
  return await m.ask<string>("o", "turn_request", (r) => [makeMode("external"), r]);
}

async function endDrivenTurn(m: Machines): Promise<string> {
  return await m.ask<string>("o", "driven_done", (r) => r);
}

async function told(m: Machines, host: FakeHost, count = 1): Promise<string[]> {
  for (let i = 0; i < 50; i++) {
    const lines: string[] = [];
    for (const [, ev] of host.events) {
      const msg =
        (ev.message as Record<string, unknown> | undefined) ??
        ((ev.statusUpdate as Record<string, unknown> | undefined)?.status as
          | Record<string, unknown>
          | undefined)?.message as Record<string, unknown> | undefined;
      const meta = (msg?.metadata as Record<string, unknown> | undefined)?.graft as
        | Record<string, unknown>
        | undefined;
      if (meta?.error) {
        const parts = msg?.parts as Array<{ text?: string }> | undefined;
        if (parts?.[0]?.text) {
          lines.push(parts[0].text);
        }
      }
    }
    if (lines.length >= count) {
      return lines;
    }
    const cursor = host.events.length > 0 ? host.events[host.events.length - 1][0] : 0;
    await withTimeout(m.ask<[number, boolean]>("session", "events_wait", (r) => [cursor, r]));
  }
  throw new Error(`fewer than ${count} error lines told`);
}

const origStarted = hsmRuntime.started;
const origStop = hsmRuntime.stop;

afterEach(() => {
  hsmRuntime.started = origStarted;
  hsmRuntime.stop = origStop;
  resetMetricsCache();
});

// ------------------------------------------------------------------ 1. Startup, idle/resting, user messages

describe("Timeline turns and user messages", () => {
  it("a user message starts a turn and answers its caller at rest", async () => {
    const { host, m } = await started();
    expect(holders(host)).toEqual(["o"]);
    const reply = await say(m, "hi");
    expect("o" in host.runs).toBe(true);
    expect(host.logged("request", "o", "hi")).toHaveLength(1);
    expect(reply.done).toBe(false);
    host.end("o");
    expect(await reply.promise).toBe("ended");
    expect("o" in host.runs).toBe(false);
    expect(await atRest(m)).toBe("ended");
    expect(holders(host)).toEqual(["o"]);
    await m.stop();
  });

  it("a message arriving mid-run waits on the machine and runs after the first turn", async () => {
    const { host, m } = await started();
    const first = await say(m, "one");
    const second = await say(m, "two");
    expect(host.logged("request")).toEqual([["request", "o", "one"]]);
    const ran = host.next("run", "o");
    host.end("o");
    await withTimeout(ran);
    expect(host.logged("request")).toEqual([
      ["request", "o", "one"],
      ["request", "o", "two"],
    ]);
    expect(first.done).toBe(false);
    host.end("o");
    expect(await first.promise).toBe("ended");
    expect(await second.promise).toBe("ended");
    await m.stop();
  });

  it("a run that raises gives the waiting caller its error and closes its calls", async () => {
    const { host, m } = await started();
    const reply = await say(m, "hi");
    host.fail("o", new Error("model down"));
    await expect(reply.promise).rejects.toThrow("model down");
    expect(host.logged("close", "o").length).toBeGreaterThan(0);
    expect(await atRest(m)).toBe("ended");
    await m.stop();
  });

  it("an interrupt ends the run, closes open calls, and marks withdrawn rows", async () => {
    const { host, m } = await started();
    const reply = await say(m, "hi");
    await withdraw(m, reply);
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect(host.logged("run_cancelled", "o")).toHaveLength(1);
    expect(host.logged("close", "o").length).toBeGreaterThan(0);
    expect(host.logged("withdrawn").length).toBeGreaterThan(0);
    expect(await atRest(m)).toBe("ended");
    await m.stop();
  });

  it("a withdrawn waiting message is answered immediately without ending the active run", async () => {
    const { host, m } = await started();
    const first = await say(m, "A");
    const second = await say(m, "B");
    await withdraw(m, second);
    expect(await withTimeout(second.promise)).toBe("ended");
    expect("o" in host.runs).toBe(true);
    host.end("o");
    expect(await first.promise).toBe("ended");
    expect(host.logged("request")).toEqual([["request", "o", "A"]]);
    await m.stop();
  });

  it("a request whose row write fails fails the caller and runs nothing", async () => {
    const { host, m } = await started();
    host.onBeginRequest = () => {
      throw new Error("disk full");
    };
    const reply = await say(m, "hi");
    await expect(reply.promise).rejects.toThrow("disk full");
    expect(host.reports).toEqual([]);
    expect(await atRest(m)).toBe("ended");
    expect(host.logged("run")).toEqual([]);
    await m.stop();
  });

  it("requests to a non-existent machine or duplicate startRoot are refused", async () => {
    const { m } = await started();
    await expect(m.send("c9", "join")).rejects.toBeInstanceOf(TransitionRefused);
    await expect(m.startRoot("o2")).rejects.toBeInstanceOf(TransitionRefused);
    await m.stop();
  });
});

// ------------------------------------------------------------------ 2. Focus (current) branch handoff, suspension, wake

describe("Focus (current) branch handoff and merge", () => {
  it("hands the conversation over, suspends original, applies background then focus join, and wakes once", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    const [children, focus] = await branch(m, [
      ["c1", false],
      ["c2", true],
    ]);
    expect(children).toEqual(["c1", "c2"]);
    expect(focus).toBe("c2");
    expect(host.status.o).toBe("branched");
    expect(holders(host)).toEqual(["c2"]);
    expect("c2" in host.runs).toBe(true);
    // Leaving the turn cancelled the original's run
    expect(host.logged("run_cancelled", "o")).toHaveLength(1);

    const queued = host.next("status", "c1", "queued");
    host.end("c1");
    await withTimeout(queued);
    expect(host.logged("apply")).toEqual([]);

    const waking = host.next("run", "o", "wake");
    host.end("c2");
    await withTimeout(waking);
    expect(host.logged("apply").map((e) => e[1])).toEqual(["c1", "c2"]);
    expect(host.logged("wake")).toEqual([["wake", ["c1", "c2"], false]]);

    host.end("o");
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect([host.status.o, host.status.c1, host.status.c2]).toEqual([
      "active",
      "joined",
      "joined",
    ]);
    expect(holders(host)).toEqual(["o"]);
    await m.stop();
  });

  it("wake: false skips waking main when focus branch ends via clean reply", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    const [, focus] = await branch(m, [["c1", true]], { wake: { c1: false } });
    expect(focus).toBe("c1");
    const applied = host.next("apply", "c1");
    host.end("c1", makeRunOutcome("replied"));
    await withTimeout(applied);
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect(await atRest(m)).toBe("ended");
    expect(host.logged("run", "o", "wake")).toEqual([]);
    expect(host.status.c1).toBe("joined");
    await m.stop();
  });

  it("wake: false still wakes main when focus branch ends via explicit merge (join outcome)", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    await branch(m, [["c1", true]], { wake: { c1: false } });
    const waking = host.next("run", "o", "wake");
    host.end("c1", makeRunOutcome("join", "done"));
    await withTimeout(waking);
    host.end("o");
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect(host.logged("run", "o", "wake")).toHaveLength(1);
    await m.stop();
  });

  it("interrupt of the user's call reaches the focus graft and returns conversation to main", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    const [, focus] = await branch(m, [["c1", true]]);
    expect(focus).toBe("c1");
    const closed = host.next("close", "c1");
    await withdraw(m, reply);
    await withTimeout(closed);
    expect(host.logged("run_cancelled", "c1")).toHaveLength(1);
    expect(await atRest(m, "c1")).toBe("joined");
    expect(await atRest(m)).toBe("ended");
    expect(host.logged("apply", "c1", CANCELLED)).toHaveLength(1);
    expect(holders(host)).toEqual(["o"]);
    expect(host.logged("run", "o", "wake")).toEqual([]);
    await m.stop();
  });

  it("a focus graft whose run raises records graft_failed and joins failed", async () => {
    const { host, m } = await started();
    await say(m, "go");
    await branch(m, [["c1", true]]);
    const joined = host.next("status", "c1", "joined");
    host.fail("c1", new Error("boom"));
    await withTimeout(joined);
    expect(host.logged("graft_failed", "c1", "boom")).toHaveLength(1);
    expect(host.logged("apply", "c1", "failed")).toHaveLength(1);
    expect(holders(host)).toEqual(["o"]);
    await m.stop();
  });

  it("messages waiting on the original flow through focus handback in order", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    const second = await say(m, "B");
    await branch(m, [["c1", true]]);
    const third = await say(m, "C");
    expect(host.logged("request", "c1")).toEqual([]);

    const ranB = host.next("request", "o", "B");
    host.end("c1");
    await withTimeout(ranB);
    expect(host.logged("request", "c1")).toEqual([]);

    const ranC = host.next("request", "o", "C");
    host.end("o");
    await withTimeout(ranC);
    host.end("o");

    expect(await withTimeout(first.promise)).toBe("ended");
    expect(await withTimeout(second.promise)).toBe("ended");
    expect(await withTimeout(third.promise)).toBe("ended");
    expect(host.logged("request", "o").map((e) => e[2])).toEqual(["go", "B", "C"]);
    await m.stop();
  });
});

// ------------------------------------------------------------------ 3. Detached branches & join queue

describe("Detached branches and join queue", () => {
  it("joins wait while original runs and are applied in finish order at rest with a single wake", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [
      ["c1", false],
      ["c2", false],
    ]);
    for (const child of ["c2", "c1"]) {
      const queued = host.next("status", child, "queued");
      host.end(child);
      await withTimeout(queued);
    }
    expect("o" in host.runs).toBe(true);
    expect(host.logged("apply")).toEqual([]);

    const waking = host.next("run", "o", "wake");
    host.end("o");
    await withTimeout(waking);
    expect(host.logged("apply").map((e) => e[1])).toEqual(["c2", "c1"]);
    expect(host.logged("wake")).toEqual([["wake", ["c2", "c1"], false]]);

    host.end("o");
    expect(await withTimeout(first.promise)).toBe("ended");
    expect(await atRest(m)).toBe("ended");
    expect(host.status.c1).toBe("joined");
    expect(host.status.c2).toBe("joined");
    await m.stop();
  });

  it("a detached graft finishing while main is idle is applied immediately and wakes main; failed wake is logged", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [["c1", false]]);
    host.end("o");
    expect(await first.promise).toBe("ended");

    const waking = host.next("run", "o", "wake");
    host.end("c1");
    await withTimeout(waking);
    expect(host.logged("apply", "c1", "done")).toHaveLength(1);

    const reported = host.next("report", "wake");
    host.fail("o", new Error("wake exploded"));
    const reportEntry = await withTimeout(reported);
    expect(reportEntry).toEqual(["report", "wake", ["c1"], "wake exploded"]);
    expect(await atRest(m)).toBe("ended");
    const lines = await told(m, host, 1);
    expect(lines[0]).toContain("wake exploded");
    await m.stop();
  });

  it("a join that fails to apply is retried up to MAX_JOIN_ATTEMPTS and then abandoned", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [
      ["c1", false],
      ["c2", false],
    ]);
    for (const child of ["c1", "c2"]) {
      const queued = host.next("status", child, "queued");
      host.end(child);
      await withTimeout(queued);
    }
    host.failingJoins.add("c1");
    host.end("o");
    expect(await withTimeout(first.promise)).toBe("ended");
    expect(host.logged("apply")).toEqual([]);
    expect(host.status.c1).toBe("queued");
    expect(host.status.c2).toBe("queued");
    expect(host.reports).toEqual([["commit", ["c1", "c2"], "cannot apply c1"]]);

    for (let i = 0; i < MAX_JOIN_ATTEMPTS - 2; i++) {
      expect(await m.ask<string>("o", "drain_request", (r) => r)).toBe("ended");
    }

    const waking = host.next("run", "o", "wake");
    const draining = m.ask<string>("o", "drain_request", (r) => r);
    await withTimeout(waking);
    host.end("o");
    expect(await withTimeout(draining)).toBe("ended");
    expect(host.status.c1).toBe("abandoned");
    expect(host.status.c2).toBe("joined");
    expect(host.reports.filter(([k]) => k === "abandon")).toHaveLength(1);
    await m.stop();
  });

  it("supports depth-N child orchestration when canFork is enabled on a focus graft", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    const [, focus] = await branch(m, [["c1", true]], { canFork: { c1: true } });
    expect(focus).toBe("c1");

    const [subChildren, subFocus] = await branch(m, [["g1", false]], { tl: "c1" });
    expect(subChildren).toEqual(["g1"]);
    expect(subFocus).toBeNull();
    expect(host.status.g1).toBe("background");

    // c1 finishes while g1 is still running -> c1 waits in waiting_children, then drains g1, then wakes c1
    host.end("c1", makeRunOutcome("replied"));
    expect(host.status.c1).toBe("active");

    const c1Wake = host.next("run", "c1", "wake");
    host.end("g1", makeRunOutcome("replied"));
    await withTimeout(c1Wake);
    expect(host.logged("apply", "g1", "done")).toHaveLength(1);

    const oWake = host.next("run", "o", "wake");
    host.end("c1", makeRunOutcome("replied"));
    await withTimeout(oWake);
    host.end("o");
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect([host.status.g1, host.status.c1, host.status.o]).toEqual([
      "joined",
      "joined",
      "active",
    ]);
    await m.stop();
  });
});

// ------------------------------------------------------------------ 4. Branch validation, rollback & failure

describe("Branch validation, rollback, and spawn recovery", () => {
  it("enforces graph rules on branch calls and allows retries after commit failure", async () => {
    const { host, m } = await started();
    // At rest: refused with Unwritten
    const [cAtRest, , textAtRest] = await branch(m, [["c1", false]]);
    expect(cAtRest).toBeNull();
    expect(textAtRest).toBeInstanceOf(Unwritten);
    expect(String(textAtRest)).toContain("refused");
    expect(host.logged("commit")).toEqual([]);

    // Two focus branches refused
    await drivenTurn(m);
    const [, , twoFocus] = await branch(m, [
      ["c1", true],
      ["c2", true],
    ]);
    expect(String(twoFocus)).toContain("at most one branch may carry the conversation");
    expect(host.logged("commit")).toEqual([]);
    await endDrivenTurn(m);

    // Commit failure refuses cleanly, retry succeeds
    await drivenTurn(m);
    host.failCommit = true;
    const [, , failedText] = await branch(m, [["c1", false]]);
    expect(String(failedText)).toContain("internal error");
    expect("c1" in host.status).toBe(false);

    host.failCommit = false;
    const [children, focus] = await branch(m, [["c1", false]]);
    expect(children).toEqual(["c1"]);
    expect(focus).toBeNull();
    expect(host.status.c1).toBe("background");
    expect(host.logged("result", "o", "k", "branched", false)).toHaveLength(1);
    await endDrivenTurn(m);
    await m.close();
  });

  it("refuses a graft without canFork from forking before preparation", async () => {
    const { host, m } = await started();
    await say(m, "go");
    const [, focus] = await branch(m, [["c1", true]]);
    expect(focus).toBe("c1");
    const [children, , text] = await branch(m, [["c9", false]], { tl: "c1" });
    expect(children).toBeNull();
    expect(String(text)).toContain("you fork only from main");
    expect(host.logged("prepare", "c1")).toEqual([]);
    expect("c9" in host.status).toBe(false);
    await m.stop();
  });

  it("rolls back a branch call cut short in preparation on withdrawal or driven_done", async () => {
    for (const how of ["driven", "withdraw"] as const) {
      const { host, m } = await started();
      host.onPrepareBranch = (src, _b, signal) =>
        new Promise((_resolve, reject) => {
          host.record("prepare", src);
          signal.addEventListener("abort", () => reject(new CancelledError("aborted")), {
            once: true,
          });
        });

      let reply: Deferred<unknown> | null = null;
      if (how === "driven") {
        await drivenTurn(m);
      } else {
        reply = await say(m, "go");
      }

      const prepared = host.next("prepare", "o");
      const asking = branch(m, [["c1", false]]);
      await withTimeout(prepared);

      if (how === "driven") {
        await endDrivenTurn(m);
      } else {
        await withdraw(m, reply!);
      }

      const [children] = await withTimeout(asking);
      expect(children).toBeNull();
      expect(await atRest(m)).toBe("ended");
      expect(host.logged("roll_back", "o")).toHaveLength(1);
      expect(host.logged("close", "o").length > 0).toBe(how === "withdraw");
      await m.stop();
    }
  });

  it("undoes the entire branch call if starting one child machine fails during spawning", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    hsmRuntime.started = async (ctx, sm, model, cfg) => {
      if ("timelineId" in sm && (sm as { timelineId: string }).timelineId === "c1") {
        throw new Error("cannot start");
      }
      return await origStarted(ctx, sm, model, cfg);
    };

    const [children, , text] = await branch(m, [
      ["c0", true],
      ["c1", false],
    ]);
    hsmRuntime.started = origStarted;

    expect(children).toBeNull();
    expect(String(text)).toContain("refused");
    expect(host.logged("abandoned")).toEqual([["abandoned", ["c0", "c1"]]]);
    // Focus graft is started last, so c0 never ran
    expect(host.logged("run", "c0")).toEqual([]);
    expect("c0" in m.timelines).toBe(false);
    expect("c1" in m.timelines).toBe(false);

    const cancelAns = await cancel(m, "o", ["c1"]);
    expect(Array.isArray(cancelAns)).toBe(true);
    expect((cancelAns as Array<[string, boolean]>)[0][0]).toContain("no such branch");

    host.end("o");
    expect(await first.promise).toBe("ended");
    expect(await atRest(m)).toBe("ended");
    await m.close();
  });

  it("a background run failing while a host tool waits closes the tool call as interrupted", async () => {
    const { host, m } = await started();
    await say(m, "go");
    await branch(m, [["g0", false]]);
    if (!("g0" in host.runs)) {
      await withTimeout(host.next("run", "g0"));
    }
    host.toolGate = new Deferred<void>();
    const calling = host.next("tool", "g0");
    m.post(
      "g0",
      "tool_request",
      new ToolCall({
        use: { id: "t1", name: "x", input: {} },
        reply: m.future<void>(),
        interrupted: "cut short",
      }),
    );
    await withTimeout(calling);

    const recorded = host.next("reason", "g0");
    host.fail("g0", new Error("run down"));
    expect(await withTimeout(recorded)).toEqual(["reason", "g0", "failed"]);
    expect(host.logged("close", "g0")).toEqual([
      ["close", "g0", { t1: ["cut short", true] }],
    ]);
    await m.stop();
  });
});

// ------------------------------------------------------------------ 5. Cancellation (stop)

describe("Cancellation (stop) of detached branches", () => {
  it("cancels a running detached branch, waits for its join, and applies it at rest", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [
      ["c1", false],
      ["c2", true],
    ]);
    const waking = host.next("run", "o", "wake");
    host.end("c2");
    await withTimeout(waking);
    host.end("o");
    expect(await first.promise).toBe("ended");
    expect(await atRest(m)).toBe("ended");

    const reply = await say(m, "stop it");
    const results = await cancel(m, "o", ["c1"]);
    const cancelIdx = host.log.findIndex((e) => e[0] === "run_cancelled" && e[1] === "c1");
    const reasonIdx = host.log.findIndex(
      (e) => e[0] === "reason" && e[1] === "c1" && e[2] === CANCELLED,
    );
    expect(cancelIdx).toBeGreaterThanOrEqual(0);
    expect(cancelIdx).toBeLessThan(reasonIdx);
    expect(results).toEqual([[JSON.stringify([["c1", CANCELLED]]), false]]);
    expect(host.status.c1).toBe("queued");
    expect("o" in host.runs).toBe(true);
    expect(host.logged("apply", "c1")).toEqual([]);

    const waking2 = host.next("run", "o", "wake");
    host.end("o");
    await withTimeout(waking2);
    expect(host.logged("apply", "c1", CANCELLED)).toHaveLength(1);
    host.end("o");
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect(host.status.c1).toBe("joined");
    await m.stop();
  });

  it("refuses cancel on main, unknown, finished, focus, non-main, and at rest", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [
      ["c1", false],
      ["c2", false],
    ]);
    const queued = host.next("status", "c2", "queued");
    host.end("c2");
    await withTimeout(queued);

    const results = (await cancel(m, "o", ["o", "c9", "c2"])) as Array<[string, boolean]>;
    const outcomes = Object.fromEntries(JSON.parse(results[0][0]) as Array<[string, string]>);
    expect(outcomes).toEqual({
      o: "main cannot be stopped",
      c9: "no such branch",
      c2: "it has already finished or was already stopped; nothing to stop",
    });
    expect(results[0][1]).toBe(true);
    expect(host.status.c1).toBe("background");

    const fromChild = await cancel(m, "c1", ["c2"]);
    expect(String(fromChild)).toContain("you stop branches only from main");

    const waking = host.next("run", "o", "wake");
    host.end("o");
    await withTimeout(waking);
    host.end("o");
    expect(await first.promise).toBe("ended");

    const atRestAns = await cancel(m, "o", ["c1"]);
    expect(String(atRestAns)).toContain("only during your own turn");
    expect(host.status.c1).toBe("background");
    await m.stop();
  });

  it("an interrupt waits while the original waits for a cancelled detached graft", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    await branch(m, [["c1", false]]);
    host.hold = new Deferred<void>();

    const stopping = host.next("run_cancelled", "c1");
    const asking = cancel(m, "o", ["c1"]);
    await withTimeout(stopping);
    expect(host.status.c1).toBe("background");

    await withdraw(m, reply);
    expect(host.logged("close", "o")).toEqual([]);

    const closed = host.next("close", "o");
    host.hold.resolve(undefined);
    expect(await withTimeout(asking)).toEqual([[JSON.stringify([["c1", CANCELLED]]), false]]);
    await withTimeout(closed);

    const resultIdx = host.log.findIndex(
      (e) => e[0] === "result" && e[1] === "o" && e[2] === "x",
    );
    const closeIdx = host.log.findIndex((e) => e[0] === "close" && e[1] === "o");
    expect(resultIdx).toBeGreaterThanOrEqual(0);
    expect(resultIdx).toBeLessThan(closeIdx);
    expect(await withTimeout(reply.promise)).toBe("ended");
    expect(host.status.c1).toBe("joined");
    expect(host.logged("run", "o", "wake")).toEqual([]);
    await m.stop();
  });

  it("cancel accepted while graft is already leaving for a forced done join keeps done reason", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [["c1", false]]);
    host.end("o");
    expect(await first.promise).toBe("ended");

    host.hold = new Deferred<void>();
    const stopping = host.next("run_cancelled", "c1");
    const forcing = m.ask("c1", "join", (r) => [makeQueuedJoin("c1", "done", null), r]);
    await withTimeout(stopping);

    await drivenTurn(m);
    const asking = cancel(m, "o", ["c1"]);
    const reached = host.next("reason", "c1");
    host.hold.resolve(undefined);
    await withTimeout(reached);
    const answer = await withTimeout(asking);
    await withTimeout(forcing);
    expect(answer).toEqual([[JSON.stringify([["c1", "done"]]), true]]);
    await endDrivenTurn(m);
    await m.close();
  });
});

// ------------------------------------------------------------------ 6. Session A2A lifecycle, events_wait, close

describe("Session A2A tasks, events_wait, and coordinated shutdown", () => {
  it("handles submit, follow-up, INPUT_REQUIRED while detached work runs, and COMPLETED at rest", async () => {
    const { host, m } = await started();
    const req1 = m.request("hello", "t1");
    const sub1 = new Submission({
      task: "t1",
      followUp: false,
      message: { role: "ROLE_USER", parts: [{ text: "hello" }] },
      request: req1,
    });
    expect(await m.ask<string>("session", "submit", (r) => [sub1, r])).toBe("accepted");
    expect("o" in host.runs).toBe(true);

    // Spawn a detached branch so t1 stays INPUT_REQUIRED after o rests
    await branch(m, [["c1", false]]);
    host.end("o");
    expect(await withTimeout(req1.reply.promise)).toBe("ended");

    const statesAfterRest = host.events
      .map(([, e]) => {
        const task = e.task as { status?: { state?: string } } | undefined;
        const upd = e.statusUpdate as { status?: { state?: string } } | undefined;
        return task?.status?.state ?? upd?.status?.state;
      })
      .filter(Boolean);
    expect(statesAfterRest).toContain(a2a_SUBMITTED);
    expect(statesAfterRest).toContain(a2a_WORKING);
    expect(statesAfterRest).toContain(a2a_INPUT_REQUIRED);

    // Submit follow-up on t1 while open
    const req2 = m.request("more", "t1");
    const sub2 = new Submission({
      task: "t1",
      followUp: true,
      message: { role: "ROLE_USER", parts: [{ text: "more" }] },
      request: req2,
    });
    expect(await m.ask<string>("session", "submit", (r) => [sub2, r])).toBe("accepted");

    const waking = host.next("run", "o", "wake");
    host.end("c1");
    host.end("o");
    await withTimeout(waking);
    host.end("o");
    expect(await withTimeout(req2.reply.promise)).toBe("ended");

    const finalStates = host.events
      .map(([, e]) => (e.statusUpdate as { status?: { state?: string } } | undefined)?.status?.state)
      .filter(Boolean);
    expect(finalStates[finalStates.length - 1]).toBe(a2a_COMPLETED);

    // Follow-up to ended task is refused as "terminal"
    const req3 = m.request("late", "t1");
    const sub3 = new Submission({
      task: "t1",
      followUp: true,
      message: { role: "ROLE_USER", parts: [{ text: "late" }] },
      request: req3,
    });
    expect(await m.ask<string>("session", "submit", (r) => [sub3, r])).toBe("terminal");

    // Follow-up to nonexistent task is refused as "not_found"
    const req4 = m.request("ghost", "t99");
    const sub4 = new Submission({
      task: "t99",
      followUp: true,
      message: { role: "ROLE_USER", parts: [{ text: "ghost" }] },
      request: req4,
    });
    expect(await m.ask<string>("session", "submit", (r) => [sub4, r])).toBe("not_found");

    await m.close();
  });

  it("cancel_task stops active run and detached branches cleanly and emits TASK_STATE_CANCELED", async () => {
    const { host, m } = await started();
    const req = m.request("work", "t1");
    const sub = new Submission({
      task: "t1",
      followUp: false,
      message: { role: "ROLE_USER", parts: [{ text: "work" }] },
      request: req,
    });
    expect(await m.ask<string>("session", "submit", (r) => [sub, r])).toBe("accepted");
    await branch(m, [["c1", false]]);

    const c1Cancelled = host.next("run_cancelled", "c1");
    expect(await m.ask<string>("session", "cancel_task", (r) => ["t1", r])).toBe("accepted");
    expect(await withTimeout(req.reply.promise)).toBe("ended");
    await withTimeout(c1Cancelled);
    expect(await atRest(m)).toBe("ended");
    expect(host.logged("run_cancelled", "o")).toHaveLength(1);

    const states = host.events
      .map(([, e]) => (e.statusUpdate as { status?: { state?: string } } | undefined)?.status?.state)
      .filter(Boolean);
    expect(states).toContain(a2a_CANCELED);

    expect(await m.ask<string>("session", "cancel_task", (r) => ["t1", r])).toBe("terminal");
    expect(await m.ask<string>("session", "cancel_task", (r) => ["t99", r])).toBe("not_found");

    await m.close();
  });

  it("events_wait wakes on new events and resolves with closed=true on shutdown", async () => {
    const { host, m } = await started();
    const wait1 = m.ask<[number, boolean]>("session", "events_wait", (r) => [0, r]);
    const req = m.request("ping", "t1");
    const sub = new Submission({
      task: "t1",
      followUp: false,
      message: { role: "ROLE_USER", parts: [{ text: "ping" }] },
      request: req,
    });
    await m.ask<string>("session", "submit", (r) => [sub, r]);
    const [pos1, closed1] = await withTimeout(wait1);
    expect(pos1).toBeGreaterThan(0);
    expect(closed1).toBe(false);

    host.end("o");
    await withTimeout(req.reply.promise);

    const latest = host.events[host.events.length - 1][0];
    const waitClose = m.ask<[number, boolean]>("session", "events_wait", (r) => [latest, r]);
    await m.close();
    const [, closed2] = await withTimeout(waitClose);
    expect(closed2).toBe(true);
  });

  it("close() shuts down running detached grafts, applies their joins without waking, and closes original", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    await branch(m, [
      ["c1", false],
      ["c2", false],
    ]);
    host.end("o");
    expect(await first.promise).toBe("ended");

    await m.close();
    expect(host.logged("reason")).toEqual([
      ["reason", "c1", "failed"],
      ["reason", "c2", "failed"],
    ]);
    expect(host.logged("apply").map((e) => e[1])).toEqual(["c1", "c2"]);
    expect(host.logged("run", "o", "wake")).toEqual([]);
    expect(host.status.c1).toBe("joined");
    expect(host.status.c2).toBe("joined");
    await expect(say(m, "hello")).rejects.toThrow("refused in state closed");
  });

  it("stop failure on one machine still stops remaining machines and surfaces the error", async () => {
    const { host, m } = await started();
    const reply = await say(m, "hi");
    host.end("o");
    await reply.promise;

    hsmRuntime.stop = async (sm) => {
      if ("timelineId" in sm && (sm as { timelineId: string }).timelineId === "o") {
        throw new Error("cannot stop o");
      }
      return await origStop(sm);
    };

    await expect(
      withTimeout(m.ask<void>("session", "shutdown", (r) => r)),
    ).rejects.toThrow("cannot stop o");

    hsmRuntime.stop = origStop;
    expect(host.reports).toContainEqual(["machine", [], "cannot stop o"]);
    expect(m.scribe?.state()).toBe("");
    await m.stop();
  });
});

// ------------------------------------------------------------------ 7. OTEL telemetry cardinality

describe("OTEL telemetry bounded attributes", () => {
  it("emits bounded low-cardinality attributes for spawns, joins, and cancellations", async () => {
    const recorded: Array<{ name: string; value: number; attrs: Record<string, unknown> }> = [];

    const fakeMeter = {
      createCounter(name: string) {
        return {
          add(value: number, attrs?: Record<string, unknown>) {
            recorded.push({ name, value, attrs: attrs ?? {} });
          },
        };
      },
      createHistogram(_name: string) {
        return { record() {} };
      },
    };
    const fakeProvider = {
      getMeter: () => fakeMeter,
    };

    const prevGetMeterProvider = metrics.getMeterProvider;
    metrics.setGlobalMeterProvider(fakeProvider as unknown as Parameters<typeof metrics.setGlobalMeterProvider>[0]);
    resetMetricsCache();

    try {
      const { host, m } = await started();
      const first = await say(m, "go");
      await branch(m, [
        ["secret-branch-1", false],
        ["secret-branch-2", false],
      ]);
      await cancel(m, "o", ["secret-branch-1"]);
      const waking = host.next("run", "o", "wake");
      host.end("secret-branch-2");
      host.end("o");
      await withTimeout(waking);
      host.end("o");
      await withTimeout(first.promise);
      await m.close();

      const forkEvents = recorded.filter((r) => r.name === "graft.fork.count");
      const joinEvents = recorded.filter((r) => r.name === "graft.join.count");
      const stopEvents = recorded.filter(
        (r) => r.name === "graft.tool.calls" && r.attrs["graft.tool_kind"] === "stop",
      );

      expect(forkEvents.length).toBeGreaterThanOrEqual(2);
      expect(joinEvents.length).toBeGreaterThanOrEqual(2);
      expect(stopEvents.length).toBeGreaterThanOrEqual(1);

      const allowedKeys = new Set([
        "graft.timeline_kind",
        "graft.join_reason",
        "graft.outcome",
        "graft.tool_kind",
        "graft.compaction_mode",
      ]);
      for (const item of recorded) {
        for (const [k, v] of Object.entries(item.attrs)) {
          expect(allowedKeys.has(k)).toBe(true);
          expect(String(v)).not.toContain("secret-branch");
        }
      }
    } finally {
      metrics.disable();
      resetMetricsCache();
      void prevGetMeterProvider;
    }
  });
});

// ------------------------------------------------------------------ 8. Adversarial races & fault recovery

describe("Adversarial races and fault recovery", () => {
  it("withdrawal during focus branch commit or storeResult never lets focus answer and marks rows on both views", async () => {
    for (const where of ["commit", "store"] as const) {
      const { host, m } = await started();
      const reply = await say(m, "go");
      const reqId = requestIds.get(reply)!;
      const row = host.log.findIndex((e) => e[0] === "request" && e[1] === "o" && e[2] === "go") + 1;

      if (where === "commit") {
        host.onCommitBranch = (src, b) => {
          m.post("o", "withdraw", reqId);
          host.record("commit", src, b.pairs.map(([g]) => g));
          return "branched";
        };
      } else {
        host.onStoreResult = (tl, use, content, isError) => {
          m.post("o", "withdraw", reqId);
          host.record("result", tl, use.id, content, isError);
        };
      }

      const [, focus] = await branch(m, [["c1", true]]);
      expect(focus).toBe("c1");
      expect(await atRest(m, "c1")).toBe("joined");
      expect(await atRest(m)).toBe("ended");
      expect(host.logged("apply", "c1", CANCELLED)).toHaveLength(1);
      expect(holders(host)).toEqual(["o"]);
      if (where === "commit") {
        expect(host.logged("run", "c1")).toEqual([]);
      } else {
        expect(host.logged("run_cancelled", "c1")).toHaveLength(1);
      }
      expect(await withTimeout(reply.promise)).toBe("ended");
      expect(host.logged("withdrawn")[0]).toEqual(["withdrawn", ["c1", "o"], [row]]);
      expect(host.logged("run", "o", "wake")).toEqual([]);
      await m.stop();
    }
  });

  it("withdrawal arriving mid-spawning is deferred and cancels the newly started focus graft", async () => {
    const { host, m } = await started();
    const reply = await say(m, "go");
    const starting = new Deferred<void>();
    const release = new Deferred<void>();

    hsmRuntime.started = async (ctx, sm, model, cfg) => {
      if ("timelineId" in sm && (sm as { timelineId: string }).timelineId === "c1") {
        starting.resolve(undefined);
        await release.promise;
      }
      return await origStarted(ctx, sm, model, cfg);
    };

    const asking = branch(m, [["c1", true]]);
    await withTimeout(starting.promise);
    await withdraw(m, reply);
    const ended = host.next("run_cancelled", "c1");
    release.resolve(undefined);
    const [, focus] = await withTimeout(asking);
    expect(focus).toBe("c1");
    await withTimeout(ended);
    expect(await atRest(m, "c1")).toBe("joined");
    expect(await atRest(m)).toBe("ended");
    await m.stop();
  });

  it("focus branch whose storeResult fails writes the kept row in flushing before handover", async () => {
    const { host, m } = await started();
    await say(m, "go");
    host.onStoreResult = () => {
      throw new Error("disk full");
    };
    const [, focus] = await branch(m, [["c1", true]]);
    expect(focus).toBe("c1");
    expect(host.status.o).toBe("branched");
    const closed = host.logged("close", "o");
    expect(closed).toEqual([["close", "o", { k: ["branched", false] }]]);
    const closeIdx = host.log.indexOf(closed[0]);
    const branchedIdx = host.log.findIndex((e) => e[0] === "status" && e[1] === "o" && e[2] === "branched");
    expect(closeIdx).toBeLessThan(branchedIdx);
    await m.stop();
  });

  it("a row a focus graft could not mark withdrawn is marked by main before applying its join", async () => {
    const { host, m } = await started();
    const first = await say(m, "go");
    const row = host.log.findIndex((e) => e[0] === "request" && e[1] === "o" && e[2] === "go") + 1;
    await branch(m, [["c1", true]]);

    let failedOnce = false;
    host.onMarkWithdrawn = (timelines, rows) => {
      if (!failedOnce) {
        failedOnce = true;
        throw new Error("cannot mark");
      }
      host.record("withdrawn", [...timelines], [...rows]);
    };

    const applied = host.next("apply", "c1");
    await withdraw(m, first);
    await withTimeout(applied);
    expect(failedOnce).toBe(true);
    expect(await atRest(m, "c1")).toBe("joined");
    const withdrawnIdx = host.log.findIndex(
      (e) =>
        e[0] === "withdrawn" &&
        JSON.stringify(e[1]) === JSON.stringify(["o"]) &&
        JSON.stringify(e[2]) === JSON.stringify([row]),
    );
    const applyIdx = host.log.findIndex(
      (e) => e[0] === "apply" && e[1] === "c1" && e[2] === CANCELLED,
    );
    expect(withdrawnIdx).toBeGreaterThanOrEqual(0);
    expect(withdrawnIdx).toBeLessThan(applyIdx);
    expect(await atRest(m)).toBe("ended");
    await m.stop();
  });

  it("multiple stop failures and report error aggregate into AggregateError on close", async () => {
    const { host, m } = await started();
    const reply = await say(m, "hi");
    host.end("o");
    await reply.promise;

    let reportCount = 0;
    host.onReport = (kind, _src, branches, error) => {
      reportCount += 1;
      const msg = error instanceof Error ? error.message : String(error);
      host.reports.push([kind, [...branches], msg]);
      host.record("report", kind, [...branches], msg);
      if (reportCount === 1) {
        throw new Error("emit failed");
      }
      return [`(harness error: ${described(error)})`, []];
    };

    hsmRuntime.stop = async (sm) => {
      if (sm === m.scribe) {
        throw new Error("cannot stop scribe");
      }
      if ("timelineId" in sm && (sm as { timelineId: string }).timelineId === "o") {
        throw new Error("cannot stop o");
      }
      return await origStop(sm);
    };

    let caught: unknown = null;
    try {
      await withTimeout(m.ask<void>("session", "shutdown", (r) => r));
    } catch (e) {
      caught = e;
    }
    hsmRuntime.stop = origStop;

    expect(caught).toBeInstanceOf(AggregateError);
    const msgs = (caught as AggregateError).errors.map((e: Error) => e.message);
    expect(msgs).toEqual(["cannot stop o", "cannot stop scribe", "emit failed"]);
    await m.stop();
  });

  it("close() waits for a late detached graft spawned mid-shutdown before closing original", async () => {
    const { host, m } = await started();
    await say(m, "go");
    const starting = new Deferred<void>();
    const release = new Deferred<void>();

    hsmRuntime.started = async (ctx, sm, model, cfg) => {
      if ("timelineId" in sm && (sm as { timelineId: string }).timelineId === "c1") {
        starting.resolve(undefined);
        await release.promise;
      }
      return await origStarted(ctx, sm, model, cfg);
    };

    const asking = branch(m, [["c1", false]]);
    await withTimeout(starting.promise);
    const closing = m.ask<void>("session", "shutdown", (r) => r);
    host.hold = new Deferred<void>();
    host.holdTl = "c1";
    const stopping = host.next("run_cancelled", "c1");
    release.resolve(undefined);

    await withTimeout(stopping);
    await withTimeout(asking);
    host.hold.resolve(undefined);
    await withTimeout(closing);

    expect(host.logged("apply", "c1", "failed")).toHaveLength(1);
    expect(host.status.c1).toBe("joined");
    await m.stop();
  });
});
