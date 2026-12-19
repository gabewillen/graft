/**
 * Native Pi <-> Graft SQLite + `@stateforward/hsm.ts` bridge (`PiGraftBridge`).
 *
 * Pi's own `AgentSession` drives `main`'s LLM calls, tool dispatch, slash commands, prompt
 * templates, and other extensions (`@kky42/pi-goal`, `pi-web-access`, MCP servers, etc.).
 * Meanwhile, `PiGraftBridge` keeps `main`'s append-only SQLite + FTS5 timeline (`rootTl`) in sync,
 * renders `main`'s deterministic pointer-joined working view for `pi.on("context")`, syncs Pi's
 * live `ExtensionToolContext.tools` into `Host`, and executes all forked `current` and `detached`
 * branches on genuine `@stateforward/hsm.ts` (`TIMELINE` and `BACKGROUND`) state machines.
 */

import * as hsm from "@stateforward/hsm.ts";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { Api, Message, Model } from "@earendil-works/pi-ai";
import { wrapPiTool, type ToolEventHandler } from "./coding.js";
import { render, type ContentBlock, type Store } from "./db.js";
import {
  Host,
  NOT_RUN_BESIDE_BRANCH,
  cancelIds,
} from "./harness.js";
import {
  BACKGROUND,
  Branch,
  CANCELLED,
  CancelCall,
  Deferred,
  GraftState,
  RequestState,
  SCRIBE,
  SESSION,
  Scribe,
  Session,
  TIMELINE,
  Timeline,
  hsmRuntime,
  type QueuedJoin,
  type Request,
  type ToolUseLike,
} from "./machine/index.js";
import {
  defineModel,
  effect,
  finalState,
  forward,
  initial,
  makeEvent,
  on,
  resolveDeferred,
  state,
  target,
  transition,
  type HsmContext,
  type HsmEvent,
} from "./machine/plumbing.js";
import { toPiContext } from "./providers.js";
import {
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_SEARCH,
  GRAFT_TOOL_STOP,
  RESERVED,
} from "./tools.js";

const GRAFT_OWN_TOOLS: ReadonlySet<string> = RESERVED;

const FALLBACK_MODEL: Pick<Model<Api>, "api" | "provider" | "id"> = {
  api: "anthropic-messages",
  provider: "anthropic",
  id: "unknown",
};

export interface DetachedJoinNotification {
  timeline: string;
  branchName: string;
  reason: string;
  stillRunning: string[];
}

export interface LiveBranchEntry {
  timeline: string;
  name: string;
  focus: boolean;
}

export interface SpawnedBranchSummary {
  timeline: string;
  name: string;
  mode: "current" | "detached";
  skills: string[];
}

export interface PiForkExecutionResult {
  text: string;
  isError: boolean;
  branches: SpawnedBranchSummary[];
  currentBranchName?: string;
  currentReply?: string;
  joinReason?: string;
  terminate: boolean;
}

export interface PiStopExecutionResult {
  text: string;
  isError: boolean;
}

export interface PiSearchExecutionResult {
  text: string;
  isError: boolean;
}

export interface PiGraftBridgeOptions {
  host: Host;
  rootTimeline: string;
  contextId?: string;
  onDetachedJoined?: (info: DetachedJoinNotification) => void;
}

/**
 * Minimal `@stateforward/hsm.ts` coordinator registered at `machines.timelines[rootTl]`.
 * Receives `graft_step`, `focus_joined`, and `graft_queued` from genuine `TIMELINE` / `BACKGROUND`
 * child machines without ever launching a competing `Host._loop` on `main`.
 */
class BridgeRootInstance extends hsm.Instance {
  readonly bridge: PiGraftBridge;
  readonly timelineId: string;
  readonly sourceId: string | null = null;
  readonly kind = "original" as const;
  readonly canFork = true;
  readonly held = false;
  readonly madeFor: readonly Request[] = [];
  readonly req = new RequestState();
  readonly grafts = new GraftState();

  constructor(bridge: PiGraftBridge, rootTimeline: string) {
    super();
    this.bridge = bridge;
    this.timelineId = rootTimeline;
  }
}

const BRIDGE_ROOT = defineModel(
  "BridgeRoot",
  initial(target("active")),
  state(
    "active",
    transition(
      ...on("graft_step"),
      effect<BridgeRootInstance>((_ctx: HsmContext, inst: BridgeRootInstance, event: HsmEvent) => {
        const [child, reply] = event.data as [string, Deferred<boolean>];
        inst.bridge._onGraftStep(child, reply);
      }),
    ),
    transition(
      ...on("focus_joined"),
      effect<BridgeRootInstance>((_ctx: HsmContext, inst: BridgeRootInstance, event: HsmEvent) => {
        const [join] = event.data as [QueuedJoin];
        inst.bridge._onFocusJoined(join);
      }),
    ),
    transition(
      ...on("graft_queued"),
      effect<BridgeRootInstance>((_ctx: HsmContext, inst: BridgeRootInstance, event: HsmEvent) => {
        inst.bridge._onBackgroundQueued(event.data as QueuedJoin);
      }),
    ),
    transition(...on("close"), target("../closed")),
  ),
  finalState("closed"),
);

export class PiGraftBridge {
  readonly host: Host;
  readonly store: Store;
  readonly rootTimeline: string;
  readonly sessionId: string;
  readonly contextId: string;

  private readonly _onDetachedJoined?: (info: DetachedJoinNotification) => void;
  private _bridgeRoot: BridgeRootInstance | null = null;
  private _started = false;
  private _closing = false;
  private _forkInProgress = false;
  private _activeCurrentTimeline: string | null = null;

  private readonly _recordedToolUseIds = new Set<string>();
  private readonly _recordedToolResultIds = new Set<string>();
  private readonly _liveBranches = new Map<string, LiveBranchEntry>();
  private readonly _stoppingIds = new Set<string>();
  private readonly _focusWaiters = new Map<string, Deferred<QueuedJoin>>();
  private readonly _activeFocusCancel = new Map<string, () => void>();
  private readonly _pendingBackgroundJoins: QueuedJoin[] = [];
  private readonly _preExecutedStops = new Map<string, PiStopExecutionResult>();

  constructor(options: PiGraftBridgeOptions) {
    this.host = options.host;
    this.store = options.host.store;
    this.rootTimeline = options.rootTimeline;
    this.sessionId = options.host.sessionId;
    this.contextId = options.contextId ?? `pi:${this.sessionId}`;
    this._onDetachedJoined = options.onDetachedJoined;
  }

  get started(): boolean {
    return this._started;
  }

  get liveBranches(): ReadonlyMap<string, LiveBranchEntry> {
    return this._liveBranches;
  }

  activeCurrentTimeline(): string | null {
    let tl = this._activeCurrentTimeline;
    if (!tl) {
      return null;
    }
    const seen = new Set<string>();
    while (tl && !seen.has(tl)) {
      seen.add(tl);
      const sm: Timeline | undefined = this.host.machines.timelines[tl];
      const nestedFocus: string | null | undefined = sm?.grafts?.focus;
      if (nestedFocus && this.host.machines.timelines[nestedFocus]) {
        tl = nestedFocus;
      } else {
        break;
      }
    }
    return tl;
  }

  hasActiveCurrentBranch(): boolean {
    return this.activeCurrentTimeline() !== null;
  }

  steerCurrentBranch(text: string): { timeline: string; branchName: string } | null {
    const tl = this.activeCurrentTimeline();
    const trimmed = text.trim();
    if (!tl || !trimmed) {
      return null;
    }
    this.host.enqueueSteer(tl, trimmed);
    return { timeline: tl, branchName: this.host.shown(tl) };
  }

  async start(): Promise<void> {
    if (this._started) {
      return;
    }
    this._closing = false;

    if (this.store.timeline(this.rootTimeline) === null) {
      const skills = this.store.skillNames().includes("search") ? ["fork", "search"] : ["fork"];
      this.store.createTimeline(this.rootTimeline, null, skills, "active", null, this.sessionId);
    }
    this.store.registerSession(this.sessionId, this.rootTimeline, this.contextId, this.host.cwd);

    // Seed dedup sets from any existing rows when resuming a session.
    for (const row of this.store.view(this.rootTimeline)) {
      if (row.kind === "tool_use") {
        try {
          const parsed = JSON.parse(row.content) as { id?: string };
          if (typeof parsed.id === "string" && parsed.id) {
            this._recordedToolUseIds.add(parsed.id);
          }
        } catch {
          // ignore malformed historical row
        }
      } else if (row.kind === "tool_result") {
        try {
          const parsed = JSON.parse(row.content) as { tool_use_id?: string };
          if (typeof parsed.tool_use_id === "string" && parsed.tool_use_id) {
            this._recordedToolResultIds.add(parsed.tool_use_id);
          }
        } catch {
          // ignore malformed historical row
        }
      }
    }

    const machines = this.host.machines;
    const position = this.store.eventPosition(this.sessionId);
    machines.scribe = new Scribe(machines);
    await hsmRuntime.started(null, machines.scribe, SCRIBE, hsm.Config({ ID: "scribe" }));
    machines.session = new Session(machines, this.contextId, position);
    machines.session.root = this.rootTimeline;
    await hsmRuntime.started(null, machines.session, SESSION, hsm.Config({ ID: "session" }));

    const root = new BridgeRootInstance(this, this.rootTimeline);
    this._bridgeRoot = root;
    machines.timelines[this.rootTimeline] = root as unknown as Timeline;
    machines.root = this.rootTimeline;
    await hsmRuntime.started(null, root, BRIDGE_ROOT, hsm.Config({ ID: this.rootTimeline }));
    this._started = true;
  }

  async close(): Promise<void> {
    this._closing = true;
    this._activeCurrentTimeline = null;

    // Cancel active current branches first.
    for (const cancel of this._activeFocusCancel.values()) {
      try {
        cancel();
      } catch {
        // best-effort cancel
      }
    }
    this._activeFocusCancel.clear();

    // Cancel all running detached BACKGROUND HSMs and wait briefly for them to reach `queued`.
    const detachedWaits: Promise<unknown>[] = [];
    for (const [child, info] of this._liveBranches) {
      if (!info.focus) {
        this._stoppingIds.add(child);
        const sm = this.host.machines.timelines[child];
        if (sm && sm.state()) {
          try {
            detachedWaits.push(this.host.joinQueued(child).catch(() => {}));
            this.host.machines.post(child, "cancel");
          } catch {
            // best-effort cancel
          }
        }
      }
    }

    if (detachedWaits.length > 0) {
      await Promise.race([
        Promise.allSettled(detachedWaits),
        new Promise<void>((resolve) => setTimeout(resolve, 1000)),
      ]);
    }

    // Resolve any dangling focus waiters so callers never hang on shutdown.
    for (const [child, waiter] of this._focusWaiters) {
      resolveDeferred(waiter, { child, reason: CANCELLED, trigger: null });
    }
    this._focusWaiters.clear();
    this._liveBranches.clear();
    this._stoppingIds.clear();
    this._pendingBackgroundJoins.length = 0;
    this._preExecutedStops.clear();

    if (this._bridgeRoot && this._bridgeRoot.state()) {
      try {
        await hsm.Dispatch(null, this._bridgeRoot, makeEvent("close"));
      } catch {
        // ignore if already stopped
      }
    }
    await this.host.machines.stop();
    this._bridgeRoot = null;
    this._started = false;
  }

  // ------------------------------------------------------------------ main timeline sync

  isToolCallHandled(toolCallId: string): boolean {
    return this._recordedToolResultIds.has(toolCallId);
  }

  hasUnclosedToolUse(): boolean {
    return this.host.missingResults(this.rootTimeline, null).length > 0;
  }

  ensureViewClosed(notifyDetached = false): void {
    const missing = this.host.missingResults(this.rootTimeline, null);
    if (missing.length > 0) {
      for (const m of missing) {
        this._recordedToolResultIds.add(m.use.id);
      }
      this.host.storeResults(this.rootTimeline, missing);
    }
    this.flushPendingJoins(notifyDetached);
  }

  recordUserMessage(text: string): number {
    this.ensureViewClosed(false);
    const rid = this.store.addTurn(this.rootTimeline, "user", "text", text);
    this.host.trace(`[${this.rootTimeline}] user (row ${rid}): ${text}`);
    return rid;
  }

  recordAssistantMessage(blocks: readonly ContentBlock[]): void {
    const toStore: ContentBlock[] = [];
    for (const b of blocks) {
      if (b.type === "tool_use") {
        if (this._recordedToolUseIds.has(b.id)) {
          continue;
        }
        this._recordedToolUseIds.add(b.id);
        toStore.push(b);
      } else {
        toStore.push(b);
      }
    }
    if (toStore.length > 0) {
      this.host.storeBlocks(this.rootTimeline, toStore);
    }
  }

  recordToolResult(
    use: { id: string; name?: string },
    content: string,
    isError: boolean,
    mark?: "ran" | "not_run",
  ): boolean {
    if (this._recordedToolResultIds.has(use.id)) {
      return false;
    }
    this._recordedToolResultIds.add(use.id);
    this.host.storeResults(this.rootTimeline, [{ use, content, isError, mark }]);
    this.flushPendingJoins(false);
    return true;
  }

  graftMainSection(): string {
    return this.host.graftInstructions(this.rootTimeline);
  }

  renderMainContext(model?: Pick<Model<Api>, "api" | "provider" | "id">): Message[] {
    if (!this._forkInProgress && !this.hasUnclosedToolUse()) {
      this.flushPendingJoins(false);
    }
    const rows = this.store.workingView(this.rootTimeline);
    if (rows.length === 0) {
      return [];
    }
    const rendered = render(rows, true);
    const targetModel = model ?? FALLBACK_MODEL;
    return toPiContext("", rendered, [], targetModel).messages;
  }

  // ------------------------------------------------------------------ dynamic tool sync

  syncRuntimeTools(
    agentTools: readonly AgentTool[] | undefined,
    cwd: string,
    onToolEvent?: ToolEventHandler,
  ): string[] {
    if (!agentTools || agentTools.length === 0) {
      return [...this.host.baseTools];
    }
    const wrapped = [];
    const seen = new Set<string>();
    for (const t of agentTools) {
      if (!t || !t.name || GRAFT_OWN_TOOLS.has(t.name) || seen.has(t.name)) {
        continue;
      }
      seen.add(t.name);
      wrapped.push(wrapPiTool(t, cwd, onToolEvent));
    }
    if (wrapped.length === 0) {
      return [...this.host.baseTools];
    }
    const names = wrapped.map((t) => t.name);
    this.host.setRuntimeTools(wrapped, names);
    return names;
  }

  // ------------------------------------------------------------------ tool executions

  async executePiFork(
    toolCallId: string,
    params: unknown,
    signal?: AbortSignal,
    onUpdate?: (text: string) => void,
  ): Promise<PiForkExecutionResult> {
    const inputObj =
      params !== null && typeof params === "object" && !Array.isArray(params)
        ? (params as Record<string, unknown>)
        : {};
    const use: ToolUseLike = { id: toolCallId, name: GRAFT_TOOL_FORK, input: inputObj };

    // Ensure the assistant's `graft_fork` tool_use exists in SQLite (handles direct tool invocations too).
    if (!this._recordedToolUseIds.has(toolCallId)) {
      this.recordAssistantMessage([
        { type: "tool_use", id: toolCallId, name: GRAFT_TOOL_FORK, input: inputObj },
      ]);
    }

    // Close any sibling tool_use calls from the same assistant turn BEFORE preparing the branch so
    // `branchTurn(rootTl, use)` and `validate()` see a valid closed conversation.
    const missingSiblings = this.host
      .missingResults(this.rootTimeline, null)
      .filter((m) => m.use.id !== toolCallId);
    for (const sibling of missingSiblings) {
      if (sibling.use.name === GRAFT_TOOL_STOP) {
        const stopInput = this._toolUseInputInRoot(sibling.use.id);
        const stopUse: ToolUseLike = {
          id: sibling.use.id,
          name: GRAFT_TOOL_STOP,
          input: stopInput ?? {},
        };
        const res = await this._executeStopCore(stopUse);
        this._preExecutedStops.set(sibling.use.id, res);
      } else {
        this._recordedToolResultIds.add(sibling.use.id);
        this.host.storeResults(this.rootTimeline, [
          {
            use: sibling.use,
            content: NOT_RUN_BESIDE_BRANCH,
            isError: true,
          },
        ]);
      }
    }

    const prepAc = new AbortController();
    const onPrepAbort = (): void => prepAc.abort(signal?.reason);
    if (signal) {
      if (signal.aborted) {
        prepAc.abort(signal.reason);
      } else {
        signal.addEventListener("abort", onPrepAbort, { once: true });
      }
    }

    const branch = new Branch({
      use,
      reply: this.host.machines.future(),
      store: true,
    });

    let prepared;
    try {
      prepared = await this.host.prepareBranch(this.rootTimeline, branch, prepAc.signal);
    } finally {
      signal?.removeEventListener("abort", onPrepAbort);
    }

    if (typeof prepared === "string") {
      this.recordToolResult(use, prepared, true, "ran");
      return {
        text: prepared,
        isError: true,
        branches: [],
        terminate: false,
      };
    }

    branch.pairs = prepared.pairs;
    branch.data = prepared.data;
    branch.names = prepared.names ? { ...prepared.names } : {};
    branch.wake = prepared.wake ? { ...prepared.wake } : {};
    branch.canFork = prepared.canFork ? { ...prepared.canFork } : {};

    const forkText = this.host.commitBranch(this.rootTimeline, branch);
    this._recordedToolResultIds.add(toolCallId);
    this.host.storeResults(this.rootTimeline, [
      { use, content: forkText, isError: false, mark: "ran" },
    ]);

    const spawned: SpawnedBranchSummary[] = [];
    for (const [child, focus] of branch.pairs) {
      const name = branch.names[child] ?? child;
      const skills = this.store
        .skillsFor(child)
        .map((s) => s.name)
        .filter((n) => n !== "fork" && n !== "merge" && n !== "detached");
      spawned.push({
        timeline: child,
        name,
        mode: focus ? "current" : "detached",
        skills,
      });
      this._liveBranches.set(child, { timeline: child, name, focus });
      if (this._bridgeRoot) {
        this._bridgeRoot.grafts.live[child] = focus;
        this._bridgeRoot.grafts.made[child] = focus;
        this._bridgeRoot.grafts.wake[child] = focus ? (branch.wake[child] ?? true) : true;
      }
    }

    // Spawn detached branches first, then current branch (matching `spawnActivity` in timeline.ts).
    const detachedPairs = branch.pairs.filter(([, f]) => !f);
    const focusPair = branch.pairs.find(([, f]) => f);

    this._forkInProgress = true;
    try {
      for (const [child] of detachedPairs) {
        const sm = new Timeline({
          machines: this.host.machines,
          timelineId: child,
          sourceId: this.rootTimeline,
          kind: "background",
          held: false,
          canFork: branch.canFork[child] ?? false,
        });
        this.host.machines.timelines[child] = sm;
        await hsmRuntime.started(null, sm, BACKGROUND, hsm.Config({ ID: child }));
      }

      if (!focusPair) {
        this._forkInProgress = false;
        this.flushPendingJoins(false);
        return {
          text: forkText,
          isError: false,
          branches: spawned,
          terminate: false,
        };
      }

      const [focusChild] = focusPair;
      const focusName = branch.names[focusChild] ?? focusChild;
      const focusReq = this.host.machines.request("", null);
      const focusDeferred = new Deferred<QueuedJoin>();
      this._focusWaiters.set(focusChild, focusDeferred);

      const sm = new Timeline({
        machines: this.host.machines,
        timelineId: focusChild,
        sourceId: this.rootTimeline,
        kind: "focus",
        held: false,
        answering: focusReq,
        canFork: branch.canFork[focusChild] ?? false,
      });
      this.host.machines.timelines[focusChild] = sm;

      let cancelSent = false;
      const cancelFocus = (): void => {
        if (cancelSent) {
          return;
        }
        cancelSent = true;
        focusReq.reply.cancel();
        if (sm.state()) {
          try {
            this.host.machines.post(focusChild, "withdraw", focusReq.id);
          } catch {
            // ignore if already stopped
          }
        }
      };
      this._activeFocusCancel.set(focusChild, cancelFocus);

      if (signal) {
        signal.addEventListener("abort", cancelFocus, { once: true });
      }

      let join: QueuedJoin;
      this._activeCurrentTimeline = focusChild;
      try {
        onUpdate?.(`Running branch ${focusName}…`);
        await hsmRuntime.started(null, sm, TIMELINE, hsm.Config({ ID: focusChild }));
        if (signal?.aborted) {
          cancelFocus();
        }

        join = await focusDeferred.promise;
      } finally {
        if (this._activeCurrentTimeline === focusChild) {
          this._activeCurrentTimeline = null;
        }
        if (signal) {
          signal.removeEventListener("abort", cancelFocus);
        }
        this._activeFocusCancel.delete(focusChild);
        this._focusWaiters.delete(focusChild);
        this._liveBranches.delete(focusChild);
        if (this._bridgeRoot) {
          delete this._bridgeRoot.grafts.live[focusChild];
        }
      }

      const stillRunning = this._runningDetachedIds();
      const [committed] = this.host.applyJoin(this.rootTimeline, join, stillRunning);
      this._finalizeChildMachine(focusChild, committed);

      const replyText = this._branchReplyText(focusChild);
      const wake = branch.wake[focusChild] ?? true;
      const shouldTerminate =
        !wake &&
        Boolean(join.repliedCleanly) &&
        join.reason === "done" &&
        stillRunning.length === 0 &&
        !signal?.aborted;

      this._forkInProgress = false;
      // Drain any detached branches that completed while `current` was running.
      // Only send a detached-merge wakeup if we are terminating `main`'s turn here.
      this.flushPendingJoins(shouldTerminate);

      const summaryParts: string[] = [];
      if (replyText) {
        summaryParts.push(replyText);
      } else {
        summaryParts.push(`Branch ${focusName} merged (${join.reason}).`);
      }
      if (detachedPairs.length > 0) {
        const runningNames = this._runningDetachedIds().map((c) => this.host.shown(c));
        if (runningNames.length > 0) {
          summaryParts.push(`Detached still running: ${runningNames.join(", ")}.`);
        }
      }

      return {
        text: summaryParts.join("\n\n"),
        isError: false,
        branches: spawned,
        currentBranchName: focusName,
        currentReply: replyText,
        joinReason: join.reason,
        terminate: shouldTerminate,
      };
    } catch (err) {
      this._forkInProgress = false;
      this.flushPendingJoins(false);
      throw err;
    }
  }

  async executePiStop(toolCallId: string, params: unknown): Promise<PiStopExecutionResult> {
    const cached = this._preExecutedStops.get(toolCallId);
    if (cached) {
      this._preExecutedStops.delete(toolCallId);
      return cached;
    }
    const inputObj =
      params !== null && typeof params === "object" && !Array.isArray(params)
        ? (params as Record<string, unknown>)
        : {};
    const use: ToolUseLike = { id: toolCallId, name: GRAFT_TOOL_STOP, input: inputObj };
    if (!this._recordedToolUseIds.has(toolCallId)) {
      this.recordAssistantMessage([
        { type: "tool_use", id: toolCallId, name: GRAFT_TOOL_STOP, input: inputObj },
      ]);
    }
    return await this._executeStopCore(use);
  }

  executePiSearch(toolCallId: string, params: unknown): PiSearchExecutionResult {
    const inputObj =
      params !== null && typeof params === "object" && !Array.isArray(params)
        ? (params as Record<string, unknown>)
        : {};
    const use: ToolUseLike = { id: toolCallId, name: GRAFT_TOOL_SEARCH, input: inputObj };
    if (!this._recordedToolUseIds.has(toolCallId)) {
      this.recordAssistantMessage([
        { type: "tool_use", id: toolCallId, name: GRAFT_TOOL_SEARCH, input: inputObj },
      ]);
    }

    const started = Date.now();
    const query = typeof inputObj.query === "string" ? inputObj.query.trim().slice(0, 60) : "";
    const summary = query ? `${GRAFT_TOOL_SEARCH} "${query}"` : GRAFT_TOOL_SEARCH;
    this.host.emitBranchEvent({
      type: "tool_activity",
      timeline: this.rootTimeline,
      branchName: null,
      kind: "original",
      tool: GRAFT_TOOL_SEARCH,
      summary,
      phase: "start",
    });

    const [content, isError] = this.host.search(this.rootTimeline, inputObj);
    const durationMs = Date.now() - started;

    this.host.emitBranchEvent({
      type: "tool_activity",
      timeline: this.rootTimeline,
      branchName: null,
      kind: "original",
      tool: GRAFT_TOOL_SEARCH,
      summary,
      phase: "end",
      isError,
      durationMs,
    });

    this.recordToolResult(use, content, isError, "ran");
    return { text: content, isError };
  }

  async stopNamedDetached(
    names: readonly string[],
  ): Promise<{ stopped: string[]; notes: string[] }> {
    const stopped: string[] = [];
    const notes: string[] = [];
    for (const name of names) {
      const tl = this.store.timelineNamed(name, this.sessionId);
      if (!tl) {
        notes.push(`\`${name}\`: no such branch`);
        continue;
      }
      const info = this._liveBranches.get(tl);
      if (!info || info.focus) {
        notes.push(`\`${name}\`: not a running detached branch`);
        continue;
      }
      try {
        this._stoppingIds.add(tl);
        this.host.machines.post(tl, "cancel");
        stopped.push(name);
      } catch (err) {
        notes.push(`\`${name}\`: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    return { stopped, notes };
  }

  async stopAllActive(): Promise<number> {
    let count = 0;
    for (const cancel of this._activeFocusCancel.values()) {
      try {
        cancel();
        count += 1;
      } catch {
        // best-effort cancel
      }
    }
    for (const [child, info] of this._liveBranches) {
      if (!info.focus) {
        this._stoppingIds.add(child);
        const sm = this.host.machines.timelines[child];
        if (sm && sm.state()) {
          try {
            this.host.machines.post(child, "cancel");
            count += 1;
          } catch {
            // best-effort cancel
          }
        }
      }
    }
    return count;
  }

  // ------------------------------------------------------------------ internal HSM callbacks

  /** @internal */
  _onGraftStep(child: string, reply: Deferred<boolean>): void {
    if (this._closing || this._stoppingIds.has(child)) {
      const sm = this.host.machines.timelines[child];
      if (sm && sm.state()) {
        forward(sm, "cancel");
      }
      return;
    }
    resolveDeferred(reply, true);
  }

  /** @internal */
  _onFocusJoined(join: QueuedJoin): void {
    const waiter = this._focusWaiters.get(join.child);
    if (waiter) {
      resolveDeferred(waiter, join);
    }
  }

  /** @internal */
  _onBackgroundQueued(join: QueuedJoin): void {
    this._stoppingIds.delete(join.child);
    if (this._closing) {
      this._liveBranches.delete(join.child);
      if (this._bridgeRoot) {
        delete this._bridgeRoot.grafts.live[join.child];
      }
      this._finalizeChildMachine(join.child, false);
      return;
    }
    this._pendingBackgroundJoins.push(join);
    this.flushPendingJoins(true);
  }

  flushPendingJoins(notifyDetached: boolean): void {
    if (this._closing || this._forkInProgress || this._pendingBackgroundJoins.length === 0) {
      return;
    }
    if (this.hasUnclosedToolUse()) {
      return;
    }

    const notifications: DetachedJoinNotification[] = [];
    while (this._pendingBackgroundJoins.length > 0) {
      const join = this._pendingBackgroundJoins.shift()!;
      this._liveBranches.delete(join.child);
      if (this._bridgeRoot) {
        delete this._bridgeRoot.grafts.live[join.child];
      }
      const stillRunning = this._runningDetachedIds();
      const [committed] = this.host.applyJoin(this.rootTimeline, join, stillRunning);
      this._finalizeChildMachine(join.child, committed);
      notifications.push({
        timeline: join.child,
        branchName: this.host.shown(join.child),
        reason: join.reason,
        stillRunning: stillRunning.map((c) => this.host.shown(c)),
      });
    }

    if (notifyDetached && this._onDetachedJoined) {
      for (const info of notifications) {
        this._onDetachedJoined(info);
      }
    }
  }

  // ------------------------------------------------------------------ private helpers

  private async _executeStopCore(use: ToolUseLike): Promise<PiStopExecutionResult> {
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
    const call = new CancelCall({ use, ids, problems });
    const outcomes: Record<string, string> = {};
    const toWait: string[] = [];

    for (const tl of ids) {
      if (tl === this.rootTimeline) {
        outcomes[tl] = "main cannot be stopped";
        continue;
      }
      const live = this._liveBranches.get(tl);
      const alreadyPending = this._pendingBackgroundJoins.some((j) => j.child === tl);
      if (live && !live.focus && !alreadyPending) {
        this._stoppingIds.add(tl);
        toWait.push(tl);
        const sm = this.host.machines.timelines[tl];
        if (sm && sm.state()) {
          this.host.machines.post(tl, "cancel");
        }
      } else if (this._bridgeRoot && this._bridgeRoot.grafts.made[tl] === true) {
        outcomes[tl] =
          "it was forked as the current branch; only a detached branch can be stopped";
      } else if (this._bridgeRoot && tl in this._bridgeRoot.grafts.made) {
        outcomes[tl] = "it has already finished or was already stopped; nothing to stop";
      } else {
        outcomes[tl] = "no such branch";
      }
    }

    for (const tl of toWait) {
      try {
        await this.host.joinQueued(tl);
      } catch {
        // already terminal or stopped
      }
      const pending = this._pendingBackgroundJoins.find((j) => j.child === tl);
      outcomes[tl] = pending?.reason ?? CANCELLED;
    }

    const [content, isError] = this.host.cancelText(call, outcomes);
    this.recordToolResult(use, content, isError, "ran");
    return { text: content, isError };
  }

  private _runningDetachedIds(): string[] {
    const queued = new Set(this._pendingBackgroundJoins.map((j) => j.child));
    const out: string[] = [];
    for (const [child, info] of this._liveBranches) {
      if (!info.focus && !queued.has(child)) {
        out.push(child);
      }
    }
    return out;
  }

  private _finalizeChildMachine(child: string, committed: boolean): void {
    const sm = this.host.machines.timelines[child];
    if (sm && sm.state()) {
      forward(sm, committed ? "join_commit" : "join_rollback");
    }
  }

  private _branchReplyText(child: string): string {
    const rows = this.store.workingView(child);
    const parts: string[] = [];
    for (const r of rows) {
      if (
        r.role === "assistant" &&
        r.kind === "text" &&
        this.store.isDescendantOrSelf(r.owner_timeline, child) &&
        r.content.trim()
      ) {
        parts.push(r.content.trim());
      }
    }
    return parts.join("\n\n");
  }

  private _toolUseInputInRoot(toolUseId: string): Record<string, unknown> | null {
    const rows = this.store.view(this.rootTimeline);
    for (let i = rows.length - 1; i >= 0; i--) {
      const r = rows[i];
      if (r.kind !== "tool_use") {
        continue;
      }
      try {
        const parsed = JSON.parse(r.content) as { id?: string; input?: unknown };
        if (parsed.id === toolUseId) {
          return parsed.input && typeof parsed.input === "object" && !Array.isArray(parsed.input)
            ? (parsed.input as Record<string, unknown>)
            : {};
        }
      } catch {
        // ignore
      }
    }
    return null;
  }
}
