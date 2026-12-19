/**
 * `GraftAgent`: Graft's interface to its host, the A2A operations in-process (spec: Host Interface).
 *
 * Faithful TypeScript port of `graft/agent.py`.
 */

import * as crypto from "node:crypto";
import * as a2a from "./a2a.js";
import {
  A2AError,
  AgentCard,
  AgentInterface,
  AgentSkill,
  CancelTaskRequest,
  GetTaskRequest,
  InvalidParams,
  ListTasksRequest,
  ListTasksResponse,
  SendMessageRequest,
  SendMessageResponse,
  StreamResponse,
  SubscribeToTaskRequest,
  Task,
  TaskNotCancelable,
  TaskNotFound,
  UnsupportedOperation,
} from "./a2a.js";
import type { Skill, Store } from "./db.js";
import {
  Host,
  MODEL_CALL_TIMEOUT,
  type BeforeForkHook,
  type BranchLifecycleEvent,
  type Seeder,
  type TextDeltaEvent,
  type ThinkingDeltaEvent,
} from "./harness.js";
import { Submission, TransitionRefused, described } from "./machine/index.js";
import type { Provider } from "./providers.js";
import {
  BASE_SYSTEM,
  BUILTIN,
  MIN_BRANCH_SKILLS_TO_FORK,
  install,
  loadSkills,
  syncSkills,
} from "./skills.js";
import type { CompactionMode } from "./telemetry.js";
import { byName, type GraftTool } from "./tools.js";

export const DEFAULT_PAGE_SIZE = 50;
export const IN_PROCESS_URL = "urn:graft:in-process";
export const IN_PROCESS_BINDING = "GRAFT-INPROC";

const BUILTIN_SET: ReadonlySet<string> = new Set(BUILTIN);

export class HarnessError extends A2AError {
  override readonly code = -32603;
  override readonly a2aName = "InternalError";
}

export interface GraftConfig {
  persona?: string | (() => string);
  baseTools?: readonly string[];
  allowEmptySkills?: boolean;
  alwaysGrantSearch?: boolean;
  catalogSkills?: readonly string[] | null;
  maxSteps?: number;
  compactTokens?: number | null;
  compactionMode?: CompactionMode;
  seeder?: Seeder | null;
  windowTokens?: number | null | "auto";
  callTimeout?: number | null;
  names?: () => string;
  nonce?: string | null;
  trace?: (line: string) => void;
  beforeFork?: BeforeForkHook | null;
  skills?: readonly Skill[] | null;
  skillsDir?: string | null;
  minBranchSkillsToFork?: number | null;
  ids?: () => string;
  contextId?: string | null;
  sessionId?: string;
  cwd?: string | null;
  name?: string;
  description?: string;
  version?: string;
  interfaces?: AgentInterface[];
  onTextDelta?: (ev: TextDeltaEvent) => void;
  onThinkingDelta?: (ev: ThinkingDeltaEvent) => void;
  onBranchEvent?: (ev: BranchLifecycleEvent) => void;
}

type ParsableClass<T> = {
  new (...args: any[]): T;
  fromDict(value: unknown, where?: string): T;
};

function parseRequest<T extends { toDict(): Record<string, unknown> }>(
  cls: ParsableClass<T>,
  request: T | Record<string, unknown>,
): T {
  let raw: unknown = request;
  if (request instanceof cls) {
    try {
      raw = request.toDict();
    } catch (err) {
      const errName = err instanceof Error ? err.name : "Error";
      throw new InvalidParams(`not a valid ${cls.name}: ${errName}`);
    }
  }
  if (raw !== null && typeof raw === "object" && !Array.isArray(raw)) {
    return cls.fromDict(raw);
  }
  throw new InvalidParams(`expected a ${cls.name} or its JSON object`);
}

/**
 * Convenience helper to construct a `SendMessageRequest` from a user prompt string.
 */
export function userMessage(
  text: string,
  options: {
    taskId?: string | null;
    contextId?: string | null;
    messageId?: string;
    metadata?: Record<string, unknown> | null;
    returnImmediately?: boolean;
    historyLength?: number | null;
  } = {},
): SendMessageRequest {
  return new SendMessageRequest({
    message: new a2a.Message({
      messageId: options.messageId ?? crypto.randomUUID(),
      role: a2a.ROLE_USER,
      parts: [new a2a.Part({ text })],
      taskId: options.taskId ?? null,
      contextId: options.contextId ?? null,
      metadata: options.metadata ?? null,
    }),
    configuration: new a2a.SendMessageConfiguration({
      returnImmediately: options.returnImmediately ?? false,
      historyLength: options.historyLength ?? null,
    }),
  });
}

/**
 * Fold a task's A2A event log into its current `Task` snapshot.
 */
export function fold(
  events: readonly Record<string, unknown>[],
  historyLength?: number | null,
): Task {
  const first = events[0].task as Record<string, unknown>;
  const history = Array.isArray(first.history)
    ? [...(first.history as Record<string, unknown>[])]
    : [];
  const task: Record<string, unknown> = {
    id: first.id,
    contextId: first.contextId,
    status: { ...(first.status as Record<string, unknown>) },
    history,
  };
  const seen = new Set<string>(
    history.map((m) => `${String(m.role)}:${String(m.messageId)}`),
  );
  for (let i = 1; i < events.length; i++) {
    const upd = events[i].statusUpdate as Record<string, unknown>;
    const status = upd.status as Record<string, unknown>;
    task.status = status;
    const msg = status.message as Record<string, unknown> | undefined | null;
    if (msg) {
      const key = `${String(msg.role)}:${String(msg.messageId)}`;
      if (!seen.has(key)) {
        seen.add(key);
        history.push(msg);
      }
    }
  }
  if (historyLength !== undefined && historyLength !== null) {
    task.history = historyLength > 0 ? history.slice(-historyLength) : [];
  }
  if ((task.history as unknown[]).length === 0) {
    delete task.history;
  }
  return Task.fromDict(task);
}

function isErrorEvent(event: Record<string, unknown>): string | null {
  const upd = event.statusUpdate as Record<string, unknown> | undefined;
  const status = upd?.status as Record<string, unknown> | undefined;
  const body = (status?.message ?? event.message ?? {}) as Record<string, unknown>;
  const meta = (body.metadata ?? {}) as Record<string, unknown>;
  const graftMeta = (meta.graft ?? {}) as Record<string, unknown>;
  if (body.role === a2a.ROLE_AGENT && graftMeta.error) {
    const parts = Array.isArray(body.parts) ? (body.parts as Array<{ text?: string }>) : [];
    return parts.map((p) => p.text ?? "").join("");
  }
  return null;
}

export class GraftAgent {
  readonly config: Required<
    Pick<
      GraftConfig,
      | "persona"
      | "maxSteps"
      | "compactionMode"
      | "sessionId"
      | "name"
      | "description"
      | "version"
      | "interfaces"
    >
  > &
    GraftConfig;
  readonly store: Store;
  readonly sessionId: string;
  readonly contextId: string;
  readonly rootTimeline: string;
  readonly host: Host;
  private readonly _ids: () => string;

  constructor(
    store: Store,
    provider: Provider,
    options: { tools?: readonly GraftTool[]; config?: GraftConfig } = {},
  ) {
    const cfg = options.config ?? {};
    this.config = {
      ...cfg,
      persona: cfg.persona ?? BASE_SYSTEM,
      maxSteps: cfg.maxSteps ?? 10,
      compactionMode: cfg.compactionMode ?? "turns",
      sessionId: cfg.sessionId || "default",
      name: cfg.name ?? "graft",
      description:
        cfg.description ?? "One assistant that works on several parts of a request at once.",
      version: cfg.version ?? "0.1.0",
      interfaces: cfg.interfaces ?? [
        new AgentInterface({ url: IN_PROCESS_URL, protocolBinding: IN_PROCESS_BINDING }),
      ],
    };
    this.store = store;
    this.sessionId = this.config.sessionId;
    this._ids = cfg.ids ?? (() => crypto.randomUUID());

    const existing = store.session(this.sessionId);
    const known = existing?.context_id ?? store.contextId(this.sessionId);
    if (known !== null && cfg.contextId !== undefined && cfg.contextId !== null && cfg.contextId !== known) {
      throw new Error(
        `session ${JSON.stringify(this.sessionId)} holds context ${JSON.stringify(known)}, not ${JSON.stringify(cfg.contextId)}`,
      );
    }
    this.contextId = known ?? cfg.contextId ?? this._ids();
    this.rootTimeline =
      existing?.root_timeline ?? (this.sessionId === "default" ? "o" : `${this.sessionId}:o`);

    const tools = options.tools ? [...options.tools] : [];
    const given = byName(tools);
    let syncedNames: string[] | null = null;
    const hasCustomSkills =
      (cfg.skills !== undefined && cfg.skills !== null) ||
      (cfg.skillsDir !== undefined && cfg.skillsDir !== null);
    if (hasCustomSkills || store.skillNames().length === 0) {
      let skills: readonly Skill[] | null | undefined = cfg.skills;
      if (cfg.skillsDir !== undefined && cfg.skillsDir !== null) {
        const diskSkills = loadSkills(cfg.skillsDir);
        skills = skills === undefined || skills === null ? diskSkills : [...diskSkills, ...skills];
      }
      const defs: Record<string, ReturnType<GraftTool["definition"]>> = {};
      for (const [name, t] of Object.entries(given)) {
        defs[name] = t.definition();
      }
      if (hasCustomSkills) {
        syncedNames = syncSkills(store, defs, skills);
      } else {
        install(store, defs, skills);
      }
    }

    const catalogSkills =
      cfg.catalogSkills !== undefined
        ? cfg.catalogSkills
        : syncedNames !== null
          ? syncedNames.filter((n) => !BUILTIN_SET.has(n))
          : null;

    this.host = new Host({
      store,
      provider,
      tools,
      baseTools: cfg.baseTools,
      allowEmptySkills: cfg.allowEmptySkills,
      alwaysGrantSearch: cfg.alwaysGrantSearch,
      catalogSkills,
      trace: cfg.trace,
      maxSteps: this.config.maxSteps,
      persona: this.config.persona,
      nonce: cfg.nonce ?? null,
      compactTokens: cfg.compactTokens ?? null,
      compactionMode: this.config.compactionMode,
      seeder: cfg.seeder ?? null,
      windowTokens: cfg.windowTokens ?? "auto",
      callTimeout: cfg.callTimeout === undefined ? MODEL_CALL_TIMEOUT : cfg.callTimeout,
      names: cfg.names,
      beforeFork: cfg.beforeFork ?? null,
      minBranchSkillsToFork:
        cfg.minBranchSkillsToFork === undefined
          ? MIN_BRANCH_SKILLS_TO_FORK
          : cfg.minBranchSkillsToFork,
      sessionId: this.sessionId,
      cwd: cfg.cwd ?? null,
      onTextDelta: cfg.onTextDelta,
      onThinkingDelta: cfg.onThinkingDelta,
      onBranchEvent: cfg.onBranchEvent,
    });
  }

  // ------------------------------------------------------------------ lifetime
  async start(): Promise<void> {
    await this.host.start(
      this.rootTimeline,
      this.contextId,
      this.store.eventPosition(this.sessionId),
    );
  }

  async close(): Promise<void> {
    await this.host.close();
  }

  // ------------------------------------------------------------------ discovery
  card(): AgentCard {
    const rows = this.store.db
      .prepare("SELECT name, description FROM skills WHERE parent IS NULL ORDER BY skill_id")
      .all() as Array<{ name: string; description: string }>;
    const skills = rows
      .filter(
        (r) =>
          !BUILTIN_SET.has(r.name) &&
          (this.host.catalogSkills === null || this.host.catalogSkills.has(r.name)),
      )
      .map(
        (r) =>
          new AgentSkill({
            id: r.name,
            name: r.name,
            description: r.description,
            tags: [r.name],
          }),
      );
    return new AgentCard({
      name: this.config.name,
      description: this.config.description,
      version: this.config.version,
      supportedInterfaces: [...this.config.interfaces],
      skills,
    });
  }

  // ------------------------------------------------------------------ reading the log
  private _taskEvents(taskId: string, upto: number | null = null): Record<string, unknown>[] {
    return this.store.taskEvents(taskId, upto, this.sessionId).map(([, e]) => e);
  }

  getTask(request: GetTaskRequest | Record<string, unknown>): Task {
    const req = parseRequest(GetTaskRequest, request);
    const events = this._taskEvents(req.id);
    if (events.length === 0) {
      throw new TaskNotFound(`task ${JSON.stringify(req.id.slice(0, 64))} not found`);
    }
    return fold(events, req.historyLength);
  }

  listTasks(request?: ListTasksRequest | Record<string, unknown> | null): ListTasksResponse {
    const req = parseRequest(ListTasksRequest, request ?? {});
    const rows =
      req.contextId !== null && req.contextId !== this.contextId
        ? []
        : this.store
            .taskIndex(this.sessionId)
            .filter(([, , state]) => req.status === null || req.status === state)
            .map(([tid, last]) => [tid, last] as const);
    const size = req.pageSize ?? DEFAULT_PAGE_SIZE;
    const token = req.pageToken ?? "0";
    if (!/^\d{1,12}$/.test(token) || Number(token) > rows.length) {
      throw new InvalidParams("pageToken is not one this agent gave");
    }
    const start = Number(token);
    const page = rows
      .slice(start, start + size)
      .map(([tid]) => fold(this._taskEvents(tid), req.historyLength));
    const end = start + page.length;
    return new ListTasksResponse({
      tasks: page,
      nextPageToken: end < rows.length ? String(end) : "",
      pageSize: size,
      totalSize: rows.length,
    });
  }

  private async _wait(cursor: number): Promise<[number, boolean]> {
    try {
      return await this.host.machines.ask<[number, boolean]>(
        "session",
        "events_wait",
        (reply) => [cursor, reply],
      );
    } catch (error) {
      if (error instanceof A2AError) {
        throw error;
      }
      if (error instanceof TransitionRefused) {
        return [this.store.eventPosition(this.sessionId), true];
      }
      throw new HarnessError(
        `(harness error: the event log could not be written: ${described(error)})`,
      );
    }
  }

  private async *_events(
    cursor: number,
    taskId: string,
  ): AsyncGenerator<[number, Record<string, unknown>]> {
    let pos = cursor;
    while (true) {
      const rows = this.store.eventsAfter(pos, null, 1000, this.sessionId);
      for (const [seq, event] of rows) {
        pos = seq;
        const body = (event.task ?? event.statusUpdate) as Record<string, unknown> | undefined;
        if (body !== undefined) {
          const id = "task" in event ? body.id : body.taskId;
          if (id === taskId) {
            yield [seq, event];
          }
        }
      }
      if (rows.length === 0) {
        const [, final] = await this._wait(pos);
        if (final && this.store.eventsAfter(pos, null, 1, this.sessionId).length === 0) {
          throw new UnsupportedOperation("the agent closed before the task ended");
        }
      }
    }
  }

  // ------------------------------------------------------------------ messages
  private async _submit(req: SendMessageRequest): Promise<[string, string, number]> {
    const message = req.message;
    if (message.contextId !== null && message.contextId !== this.contextId) {
      throw new InvalidParams("message.contextId names another context");
    }
    const followUp = message.taskId !== null;
    const taskId = followUp ? message.taskId! : this._ids();
    const sent = new a2a.Message({
      messageId: message.messageId,
      role: message.role,
      parts: message.parts,
      contextId: this.contextId,
      taskId,
      metadata: message.metadata,
      extensions: message.extensions,
      referenceTaskIds: message.referenceTaskIds,
    });
    this.store.setSessionTitle(this.sessionId, message.text);
    const cursor = this.store.eventPosition(this.sessionId);
    const request = this.host.machines.request(message.text, taskId, message.metadata);
    let answer: string;
    try {
      answer = await this.host.machines.ask<string>("session", "submit", (reply) => [
        new Submission({
          task: taskId,
          followUp,
          message: sent.toDict(),
          request,
        }),
        reply,
      ]);
    } catch (err) {
      if (err instanceof TransitionRefused) {
        throw new UnsupportedOperation("the agent is closed");
      }
      throw err;
    }
    if (answer === "not_found") {
      throw new TaskNotFound(`task ${JSON.stringify(taskId.slice(0, 64))} not found`);
    }
    if (answer === "terminal") {
      throw new UnsupportedOperation(`task ${JSON.stringify(taskId.slice(0, 64))} is in a terminal state`);
    }
    if (answer !== "accepted") {
      throw new UnsupportedOperation("the agent is closed");
    }
    return [taskId, message.messageId, cursor];
  }

  private async *_updates(
    taskId: string,
    messageId: string,
    cursor: number,
    until: ReadonlySet<string>,
  ): AsyncGenerator<[number, Record<string, unknown>, boolean]> {
    let mine = false;
    let error: string | null = null;
    for await (const [seq, event] of this._events(cursor, taskId)) {
      if (!mine) {
        let carried: Record<string, unknown> = {};
        if ("task" in event) {
          const hist = (event.task as Record<string, unknown>).history as
            | Record<string, unknown>[]
            | undefined;
          if (hist && hist.length > 0) {
            carried = hist[hist.length - 1];
          }
        } else {
          const upd = event.statusUpdate as Record<string, unknown>;
          const st = upd.status as Record<string, unknown>;
          carried = (st.message as Record<string, unknown> | undefined) ?? {};
        }
        mine = carried.messageId === messageId && carried.role === a2a.ROLE_USER;
        if (!mine) {
          continue;
        }
      }
      error = error ?? isErrorEvent(event);
      const payload = (event.task ?? event.statusUpdate) as Record<string, unknown>;
      const status = payload.status as Record<string, unknown>;
      const state = status.state as string;
      const statusMsg = status.message as Record<string, unknown> | undefined;
      const last =
        until.has(state) &&
        !("task" in event) &&
        !(state === a2a.SUBMITTED && statusMsg?.messageId === messageId);
      yield [seq, event, last];
      if (last) {
        break;
      }
    }
    if (error !== null) {
      throw new HarnessError(error);
    }
  }

  async send(request: SendMessageRequest | Record<string, unknown>): Promise<SendMessageResponse> {
    const req = parseRequest(SendMessageRequest, request);
    const [taskId, messageId, cursor] = await this._submit(req);
    const until: ReadonlySet<string> = req.configuration.returnImmediately
      ? new Set()
      : new Set([...a2a.INTERRUPTED, ...a2a.TERMINAL]);
    let upto = cursor;
    for await (const [seq] of this._updates(taskId, messageId, cursor, until)) {
      upto = seq;
      if (req.configuration.returnImmediately) {
        break;
      }
    }
    return new SendMessageResponse(
      fold(this._taskEvents(taskId, upto), req.configuration.historyLength),
    );
  }

  async *stream(
    request: SendMessageRequest | Record<string, unknown>,
  ): AsyncGenerator<StreamResponse> {
    const req = parseRequest(SendMessageRequest, request);
    const [taskId, messageId, cursor] = await this._submit(req);
    let first = true;
    for await (const [seq, event] of this._updates(taskId, messageId, cursor, a2a.TERMINAL)) {
      if (first) {
        first = false;
        yield new StreamResponse({ task: fold(this._taskEvents(taskId, seq)) });
        continue;
      }
      yield StreamResponse.fromDict(event);
    }
  }

  async *subscribe(
    request: SubscribeToTaskRequest | Record<string, unknown>,
  ): AsyncGenerator<StreamResponse> {
    const req = parseRequest(SubscribeToTaskRequest, request);
    const events = this.store.taskEvents(req.id, null, this.sessionId);
    if (events.length === 0) {
      throw new TaskNotFound(`task ${JSON.stringify(req.id.slice(0, 64))} not found`);
    }
    const task = fold(events.map(([, e]) => e));
    if (a2a.TERMINAL.has(task.status.state)) {
      throw new UnsupportedOperation(`task ${JSON.stringify(req.id.slice(0, 64))} is in a terminal state`);
    }
    yield new StreamResponse({ task });
    let error: string | null = null;
    for await (const [, event] of this._events(events[events.length - 1][0], req.id)) {
      error = error ?? isErrorEvent(event);
      yield StreamResponse.fromDict(event);
      const upd = event.statusUpdate as Record<string, unknown>;
      const status = upd.status as Record<string, unknown>;
      if (a2a.TERMINAL.has(status.state as string)) {
        break;
      }
    }
    if (error !== null) {
      throw new HarnessError(error);
    }
  }

  async cancelTask(request: CancelTaskRequest | Record<string, unknown>): Promise<Task> {
    const req = parseRequest(CancelTaskRequest, request);
    const cursor = this.store.eventPosition(this.sessionId);
    let answer: string;
    try {
      answer = await this.host.machines.ask<string>("session", "cancel_task", (reply) => [
        req.id,
        reply,
      ]);
    } catch (err) {
      if (err instanceof TransitionRefused) {
        throw new UnsupportedOperation("the agent is closed");
      }
      throw err;
    }
    if (answer === "not_found") {
      throw new TaskNotFound(`task ${JSON.stringify(req.id.slice(0, 64))} not found`);
    }
    if (answer === "terminal") {
      throw new TaskNotCancelable(`task ${JSON.stringify(req.id.slice(0, 64))} is in a terminal state`);
    }
    if (answer !== "accepted") {
      throw new UnsupportedOperation("the agent is closed");
    }
    for await (const [seq, event] of this._events(cursor, req.id)) {
      const body = event.statusUpdate as Record<string, unknown> | undefined;
      if (body) {
        const status = body.status as Record<string, unknown>;
        if (status.state === a2a.CANCELED) {
          return fold(this._taskEvents(req.id, seq));
        }
      }
    }
    throw new Error("unreachable");
  }
}
