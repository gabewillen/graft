/**
 * Model provider abstraction for pi-graft: neutral blocks <-> Pi's ModelRegistry.streamSimple,
 * plus a deterministic FakeProvider for offline tests.
 *
 * Faithful TypeScript port of `graft/providers.py` plus the Pi v1.5.2 provider bridge.
 */

import type { ThinkingLevel } from "@earendil-works/pi-agent-core";
import type {
  Api,
  AssistantMessage,
  AssistantMessageEvent,
  Context,
  JsonObject,
  Message,
  Model,
  ModelsSimpleStreamOptions,
  TextContent,
  ThinkingContent,
  Tool,
  ToolCall,
  Usage,
} from "@earendil-works/pi-ai";
import type { ModelRegistry } from "@earendil-works/pi-coding-agent";
import type { ContentBlock, NeutralMessage, ToolUseBlock } from "./db.js";
import type { ToolDefinition } from "./tools.js";

// Context windows (input tokens) by model id prefix, longest prefix wins.
export const CONTEXT_WINDOWS: Readonly<Record<string, number>> = {
  "claude-fable-5": 1_000_000,
  "claude-mythos-5": 1_000_000,
  "claude-opus-5": 1_000_000,
  "claude-opus-4-8": 1_000_000,
  "claude-opus-4-7": 1_000_000,
  "claude-opus-4-6": 1_000_000,
  "claude-sonnet-5": 1_000_000,
  "claude-sonnet-4-6": 1_000_000,
  "claude-haiku-5": 1_000_000,
  "claude-haiku-4-5": 200_000,
  "gpt-6": 400_000,
  "gpt-5": 400_000,
  "gpt-4.1": 1_000_000,
  "gpt-4o": 128_000,
  o3: 200_000,
  "o4-mini": 200_000,
  "gabe-xai/grok-4.7": 500_000,
  "gabe-xai/grok-4.6": 500_000,
  "grok-4.7": 500_000,
  "grok-4.6": 500_000,
  "gemini-2.5": 1_000_000,
  "gemini-3": 1_000_000,
};

export function contextWindow(model: string | null | undefined): number | null {
  if (!model) {
    return null;
  }
  const mid = model
    .replace(/^anthropic[./]/, "")
    .replace(/^openai[./]/, "")
    .replace(/^google[./]/, "");
  let best: string | null = null;
  for (const key of Object.keys(CONTEXT_WINDOWS)) {
    if (mid.startsWith(key) && (best === null || key.length > best.length)) {
      best = key;
    }
  }
  return best !== null ? CONTEXT_WINDOWS[best] : null;
}

export function windowTokensFor(provider: Provider): number | null {
  const env = process.env.GRAFT_WINDOW_TOKENS;
  if (env !== undefined && env.trim() !== "") {
    const parsed = Number.parseInt(env.trim(), 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
  }
  if (typeof provider.contextWindow === "function") {
    const reported = provider.contextWindow();
    if (typeof reported === "number" && reported > 0) {
      return reported;
    }
  }
  return contextWindow(provider.model);
}

/**
 * Prefix a per-run nonce to the start of the first message (never mutating stored rows).
 */
export function prefixNonce(
  messages: readonly NeutralMessage[],
  nonce: string | null | undefined,
): NeutralMessage[] {
  if (!nonce || messages.length === 0) {
    return [...messages];
  }
  const first: NeutralMessage = {
    role: messages[0].role,
    content: [...messages[0].content],
  };
  const tag = `[conversation ${nonce}]`;
  if (first.content.length > 0 && first.content[0].type === "text") {
    first.content[0] = {
      ...first.content[0],
      text: `${tag}\n${first.content[0].text}`,
    };
  } else {
    first.content.unshift({ type: "text", text: tag });
  }
  return [first, ...messages.slice(1)];
}

export interface UsageRecord {
  calls: number;
  input: number;
  uncached: number;
  cached: number;
  cacheWrite: number;
  output: number;
}

export interface CallStats extends UsageRecord {
  tag: string;
  model: string;
  effort?: string | null;
  site?: string | null;
  durationMs?: number;
}

export function emptyUsage(): UsageRecord {
  return { calls: 0, input: 0, uncached: 0, cached: 0, cacheWrite: 0, output: 0 };
}

export function addUsage(into: UsageRecord, delta: UsageRecord): UsageRecord {
  into.calls += delta.calls;
  into.input += delta.input;
  into.uncached += delta.uncached;
  into.cached += delta.cached;
  into.cacheWrite += delta.cacheWrite;
  into.output += delta.output;
  return into;
}

export interface ProviderCallOptions {
  maxTokens?: number;
  model?: string | null;
  effort?: string | null;
  effortExplicit?: boolean;
  site?: string | null;
  tag?: string;
  signal?: AbortSignal;
  onTextDelta?: (delta: string) => void;
  onThinkingDelta?: (delta: string) => void;
}

export interface ProviderResponse {
  blocks: ContentBlock[];
  call: CallStats | null;
}

export interface Provider {
  readonly name: string;
  readonly model: string;
  readonly usage: UsageRecord;
  readonly byTag: Record<string, UsageRecord>;
  readonly byModel: Record<string, UsageRecord>;
  readonly callLog: CallStats[];
  call(
    system: string,
    messages: readonly NeutralMessage[],
    tools: readonly ToolDefinition[],
    options?: ProviderCallOptions,
  ): Promise<ProviderResponse>;
  retag?(entry: CallStats | null | undefined, tag: string): void;
  contextWindow?(): number | null;
}

export abstract class BaseProvider implements Provider {
  abstract readonly name: string;
  abstract readonly model: string;

  readonly usage: UsageRecord = emptyUsage();
  readonly byTag: Record<string, UsageRecord> = {};
  readonly byModel: Record<string, UsageRecord> = {};
  readonly callLog: CallStats[] = [];

  abstract call(
    system: string,
    messages: readonly NeutralMessage[],
    tools: readonly ToolDefinition[],
    options?: ProviderCallOptions,
  ): Promise<ProviderResponse>;

  contextWindow(): number | null {
    return contextWindow(this.model);
  }

  protected recordUsage(params: {
    uncached: number;
    output: number;
    cached?: number;
    cacheWrite?: number;
    tag?: string;
    model?: string;
    effort?: string | null;
    site?: string | null;
    durationMs?: number;
  }): CallStats {
    const uncached = Math.max(0, Math.trunc(params.uncached));
    const cached = Math.max(0, Math.trunc(params.cached ?? 0));
    const cacheWrite = Math.max(0, Math.trunc(params.cacheWrite ?? 0));
    const output = Math.max(0, Math.trunc(params.output));
    const input = uncached + cached + cacheWrite;
    const tag = params.tag || "untagged";
    const model = params.model || this.model || "?";
    const delta: UsageRecord = { calls: 1, input, uncached, cached, cacheWrite, output };
    const entry: CallStats = {
      ...delta,
      tag,
      model,
      effort: params.effort ?? null,
      site: params.site ?? null,
      durationMs: params.durationMs,
    };
    addUsage(this.usage, delta);
    if (!this.byTag[tag]) {
      this.byTag[tag] = emptyUsage();
    }
    addUsage(this.byTag[tag], delta);
    if (!this.byModel[model]) {
      this.byModel[model] = emptyUsage();
    }
    addUsage(this.byModel[model], delta);
    this.callLog.push(entry);
    return entry;
  }

  retag(entry: CallStats | null | undefined, tag: string): void {
    if (!entry || entry.tag === tag) {
      return;
    }
    const oldBucket = this.byTag[entry.tag];
    if (oldBucket) {
      oldBucket.calls -= entry.calls;
      oldBucket.input -= entry.input;
      oldBucket.uncached -= entry.uncached;
      oldBucket.cached -= entry.cached;
      oldBucket.cacheWrite -= entry.cacheWrite;
      oldBucket.output -= entry.output;
    }
    if (!this.byTag[tag]) {
      this.byTag[tag] = emptyUsage();
    }
    addUsage(this.byTag[tag], entry);
    entry.tag = tag;
  }
}

// ------------------------------------------------------------------ FakeProvider

export type FakePolicy = (
  system: string,
  messages: readonly NeutralMessage[],
  tools: readonly ToolDefinition[],
  options?: ProviderCallOptions,
) => ContentBlock[] | Promise<ContentBlock[]>;

export interface RecordedFakeCall {
  system: string;
  messages: NeutralMessage[];
  tools: ToolDefinition[];
  model: string;
  effort: string | null;
  site: string | null;
  tag: string;
}

export class FakeProvider extends BaseProvider {
  readonly name = "fake";
  readonly model: string;
  readonly policy: FakePolicy;
  readonly calls: RecordedFakeCall[] = [];
  private readonly _window: number | null;

  constructor(
    policy: FakePolicy,
    options: { model?: string; contextWindow?: number | null } = {},
  ) {
    super();
    this.policy = policy;
    this.model = options.model ?? "fake";
    this._window = options.contextWindow ?? null;
  }

  override contextWindow(): number | null {
    return this._window;
  }

  async call(
    system: string,
    messages: readonly NeutralMessage[],
    tools: readonly ToolDefinition[],
    options: ProviderCallOptions = {},
  ): Promise<ProviderResponse> {
    if (options.signal?.aborted) {
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    }
    const started = Date.now();
    const model = options.model || this.model;
    const tag = options.tag || "untagged";
    this.calls.push({
      system,
      messages: messages.map((m) => ({ role: m.role, content: [...m.content] })),
      tools: [...tools],
      model,
      effort: options.effort ?? null,
      site: options.site ?? null,
      tag,
    });
    const blocks = await this.policy(system, messages, tools, options);
    if (options.signal?.aborted) {
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    }
    if (options.onThinkingDelta) {
      for (const b of blocks) {
        if (b.type === "thinking" && typeof b.thinking === "string" && b.thinking) {
          options.onThinkingDelta(b.thinking);
        }
      }
    }
    if (options.onTextDelta) {
      for (const b of blocks) {
        if (b.type === "text" && b.text) {
          options.onTextDelta(b.text);
        }
      }
    }
    const outChars = blocks.reduce((acc, b) => {
      if (b.type === "text") return acc + b.text.length;
      if (b.type === "tool_use") return acc + b.name.length + JSON.stringify(b.input).length;
      return acc;
    }, 0);
    const call = this.recordUsage({
      uncached: 0,
      output: Math.ceil(outChars / 4),
      tag,
      model,
      effort: options.effort ?? null,
      site: options.site ?? null,
      durationMs: Date.now() - started,
    });
    return { blocks, call };
  }
}

// ------------------------------------------------------------------ PiModelProvider

const VALID_THINKING_LEVELS: ReadonlySet<ThinkingLevel> = new Set([
  "off",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
]);

function normalizeThinkingLevel(raw: string | null | undefined): ThinkingLevel | undefined {
  if (!raw) {
    return undefined;
  }
  const lower = raw.trim().toLowerCase();
  if (lower === "none") {
    return "off";
  }
  if (VALID_THINKING_LEVELS.has(lower as ThinkingLevel)) {
    return lower as ThinkingLevel;
  }
  return undefined;
}

function zeroPiUsage(): Usage {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

/**
 * Convert Graft's provider-neutral rendered messages and tool definitions into Pi's `Context`
 * (`systemPrompt`, `messages`, `tools`), which Pi's `ModelRegistry.streamSimple` normalizes
 * into a `TranscriptContext` (leading `SystemMessage` with prompt + `toolsAdded`).
 */
export function toPiContext(
  system: string,
  messages: readonly NeutralMessage[],
  tools: readonly ToolDefinition[],
  model: Pick<Model<Api>, "api" | "provider" | "id">,
): Context {
  const piMessages: Message[] = [];
  const toolNamesById = new Map<string, string>();
  const now = Date.now();

  for (const m of messages) {
    if (m.role === "user") {
      let pendingTexts: TextContent[] = [];
      const flushTexts = (): void => {
        if (pendingTexts.length > 0) {
          piMessages.push({
            role: "user",
            content: pendingTexts,
            timestamp: now,
          });
          pendingTexts = [];
        }
      };

      for (const b of m.content) {
        if (b.type === "tool_result") {
          flushTexts();
          const toolName = toolNamesById.get(b.tool_use_id) ?? "tool";
          piMessages.push({
            role: "toolResult",
            toolCallId: b.tool_use_id,
            toolName,
            content: [{ type: "text", text: String(b.content ?? "") }],
            isError: Boolean(b.is_error),
            timestamp: now,
          });
        } else if (b.type === "text") {
          pendingTexts.push({ type: "text", text: b.text });
        }
      }
      flushTexts();
    } else {
      const content: (TextContent | ThinkingContent | ToolCall)[] = [];
      let hasToolCall = false;
      for (const b of m.content) {
        if (b.type === "text") {
          content.push({ type: "text", text: b.text });
        } else if (b.type === "tool_use") {
          hasToolCall = true;
          toolNamesById.set(b.id, b.name);
          content.push({
            type: "toolCall",
            id: b.id,
            name: b.name,
            arguments: (b.input && typeof b.input === "object" ? b.input : {}) as JsonObject,
          });
        } else if (b.type === "thinking") {
          if (typeof b.redacted === "string") {
            content.push({
              type: "thinking",
              thinking: "",
              thinkingSignature: b.redacted,
              redacted: true,
            });
          } else {
            const thinkingText = typeof b.thinking === "string" ? b.thinking : "";
            const sig = typeof b.signature === "string" ? b.signature : undefined;
            content.push({
              type: "thinking",
              thinking: thinkingText,
              ...(sig !== undefined ? { thinkingSignature: sig } : {}),
            });
          }
        }
      }
      if (content.length > 0) {
        piMessages.push({
          role: "assistant",
          content,
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: zeroPiUsage(),
          stopReason: hasToolCall ? "toolUse" : "stop",
          timestamp: now,
        });
      }
    }
  }

  // Some providers (e.g. Anthropic) require the first non-system turn to be a user turn.
  // A branch forked with `messages: []` + `reason` renders assistant-first (its parent's fork turn),
  // so prepend a minimal wire-only user turn without modifying stored rows.
  if (piMessages.length > 0 && piMessages[0].role !== "user") {
    piMessages.unshift({
      role: "user",
      content: [{ type: "text", text: "." }],
      timestamp: now,
    });
  }

  const piTools: Tool[] = tools.map((t) => ({
    name: t.name,
    description: t.description,
    parameters: t.inputSchema,
  }));

  return {
    systemPrompt: system,
    messages: piMessages,
    ...(piTools.length > 0 ? { tools: piTools } : {}),
  };
}

/**
 * Convert Pi's final `AssistantMessage` content blocks into Graft's provider-neutral blocks.
 */
export function fromPiAssistantMessage(msg: AssistantMessage): ContentBlock[] {
  const blocks: ContentBlock[] = [];
  for (const b of msg.content) {
    if (b.type === "text") {
      if (b.text) {
        blocks.push({ type: "text", text: b.text });
      }
    } else if (b.type === "toolCall") {
      const input =
        b.arguments && typeof b.arguments === "object" && !Array.isArray(b.arguments)
          ? ({ ...b.arguments } as Record<string, unknown>)
          : {};
      if (b.argumentsError) {
        input._unparseable_arguments = b.argumentsError;
      }
      const toolUse: ToolUseBlock = {
        type: "tool_use",
        id: b.id,
        name: b.name,
        input,
      };
      blocks.push(toolUse);
    } else if (b.type === "thinking") {
      if (b.redacted && b.thinkingSignature) {
        blocks.push({ type: "thinking", redacted: b.thinkingSignature });
      } else if (b.thinking || b.thinkingSignature) {
        const tb: { type: "thinking"; thinking: string; signature?: string } = {
          type: "thinking",
          thinking: b.thinking,
        };
        if (b.thinkingSignature) {
          tb.signature = b.thinkingSignature;
        }
        blocks.push(tb);
      }
    }
  }
  return blocks;
}

/** Waits before each retry of a model call that failed transiently: three retries, then the error stands. */
export const RETRY_DELAYS_MS: readonly number[] = [2000, 8000, 20000];

const TRANSIENT_MODEL_ERROR =
  /\b(408|425|429|500|502|503|504|529)\b|rate.?limit|too many requests|overloaded|unavailable|resource.?exhausted|quota|timed? ?out|timeout|deadline|ECONNRESET|ECONNREFUSED|ETIMEDOUT|EPIPE|socket hang up|fetch failed|network|connection|internal (server )?error|try again/i;

/** An error from a model call, marked with whether any text or tool call had streamed before it. */
export function modelError(message: string, streamed: boolean): Error {
  const err = new Error(message);
  (err as Error & { streamed?: boolean }).streamed = streamed;
  return err;
}

/**
 * Whether a failed model call may be retried: a model error (see `modelError`) raised before any text
 * or tool call streamed (a retry would show the user the same output twice), not an abort, that reads
 * as a rate limit, overload, timeout or network fault rather than a bad request such as a context
 * overflow.
 */
export function isTransientModelError(err: unknown): boolean {
  if (!(err instanceof Error) || err.name === "AbortError") {
    return false;
  }
  if ((err as Error & { streamed?: boolean }).streamed !== false) {
    return false;
  }
  if (/context|too long|maximum.*tokens|token limit/i.test(err.message)) {
    return false;
  }
  return TRANSIENT_MODEL_ERROR.test(err.message);
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const aborted = () => {
      clearTimeout(timer);
      const err = new Error("Aborted");
      err.name = "AbortError";
      reject(err);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", aborted);
      resolve();
    }, ms);
    signal?.addEventListener("abort", aborted, { once: true });
  });
}

export interface PiModelProviderOptions {
  modelRegistry: Pick<ModelRegistry, "find" | "getAvailable" | "getAll" | "streamSimple">;
  model?: Model<Api>;
  thinkingLevel?: ThinkingLevel;
  sessionId?: string;
}

export class PiModelProvider extends BaseProvider {
  private readonly registry: Pick<
    ModelRegistry,
    "find" | "getAvailable" | "getAll" | "streamSimple"
  >;
  private _model: Model<Api> | undefined;
  private _thinkingLevel: ThinkingLevel | undefined;
  private readonly _sessionId: string | undefined;

  constructor(options: PiModelProviderOptions) {
    super();
    this.registry = options.modelRegistry;
    this._model = options.model;
    this._thinkingLevel = options.thinkingLevel;
    this._sessionId = options.sessionId;
  }

  get name(): string {
    return this._model?.provider ?? "pi";
  }

  get model(): string {
    return this._model?.id ?? "unknown";
  }

  get activeModel(): Model<Api> | undefined {
    return this._model;
  }

  get thinkingLevel(): ThinkingLevel | undefined {
    return this._thinkingLevel;
  }

  setModel(model: Model<Api> | undefined): void {
    this._model = model;
  }

  setThinkingLevel(level: ThinkingLevel | undefined): void {
    this._thinkingLevel = level;
  }

  override contextWindow(): number | null {
    if (this._model && this._model.contextWindow > 0) {
      return this._model.contextWindow;
    }
    return contextWindow(this._model?.id);
  }

  resolveModel(override?: string | null): Model<Api> {
    if (override && override.trim()) {
      const spec = override.trim();
      const slash = spec.indexOf("/");
      if (slash > 0) {
        const provider = spec.slice(0, slash);
        const modelId = spec.slice(slash + 1);
        const direct = this.registry.find(provider, modelId);
        if (direct) {
          return direct;
        }
      }
      if (this._model) {
        const sameProvider = this.registry.find(this._model.provider, spec);
        if (sameProvider) {
          return sameProvider;
        }
      }
      const available = this.registry.getAvailable();
      const matchAvail = available.find(
        (m) => m.id === spec || `${m.provider}/${m.id}` === spec,
      );
      if (matchAvail) {
        return matchAvail;
      }
      const all = this.registry.getAll();
      const matchAll = all.find((m) => m.id === spec || `${m.provider}/${m.id}` === spec);
      if (matchAll) {
        return matchAll;
      }
      throw new Error(`Graft model override ${JSON.stringify(spec)} was not found in Pi's model registry`);
    }
    if (this._model) {
      return this._model;
    }
    const available = this.registry.getAvailable();
    if (available.length > 0) {
      this._model = available[0];
      return available[0];
    }
    throw new Error("No model is selected or available in Pi's model registry");
  }

  async call(
    system: string,
    messages: readonly NeutralMessage[],
    tools: readonly ToolDefinition[],
    options: ProviderCallOptions = {},
  ): Promise<ProviderResponse> {
    for (let attempt = 0; ; attempt++) {
      try {
        return await this._callOnce(system, messages, tools, options);
      } catch (err) {
        const delay = RETRY_DELAYS_MS[attempt];
        if (delay === undefined || !isTransientModelError(err) || options.signal?.aborted) {
          throw err;
        }
        await sleep(delay, options.signal);
      }
    }
  }

  private async _callOnce(
    system: string,
    messages: readonly NeutralMessage[],
    tools: readonly ToolDefinition[],
    options: ProviderCallOptions,
  ): Promise<ProviderResponse> {
    if (options.signal?.aborted) {
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    }

    const started = Date.now();
    const targetModel = this.resolveModel(options.model);
    const context = toPiContext(system, messages, tools, targetModel);

    // Respect per-site env effort overrides when explicitly configured; otherwise use Pi's active thinking level.
    const envEffort = options.effortExplicit ? normalizeThinkingLevel(options.effort) : undefined;
    const reasoning = envEffort ?? this._thinkingLevel;

    const streamOptions: ModelsSimpleStreamOptions = {
      ...(options.signal ? { signal: options.signal } : {}),
      ...(options.maxTokens ? { maxTokens: options.maxTokens } : {}),
      ...(reasoning && reasoning !== "off" && targetModel.reasoning ? { reasoning } : {}),
      ...(this._sessionId ? { sessionId: this._sessionId } : {}),
    };

    const eventStream = this.registry.streamSimple(targetModel, context, streamOptions);

    let finalMessage: AssistantMessage | null = null;
    let streamedText = "";
    let streamedThinking = "";
    const streamedToolCalls: ToolCall[] = [];

    for await (const ev of eventStream as AsyncIterable<AssistantMessageEvent>) {
      if (ev.type === "text_delta") {
        streamedText += ev.delta;
        options.onTextDelta?.(ev.delta);
      } else if (ev.type === "thinking_delta") {
        streamedThinking += ev.delta;
        options.onThinkingDelta?.(ev.delta);
      } else if (ev.type === "toolcall_end") {
        streamedToolCalls.push(ev.toolCall);
      } else if (ev.type === "done") {
        finalMessage = ev.message;
      } else if (ev.type === "error") {
        if (ev.reason === "aborted" || options.signal?.aborted) {
          const err = new Error(ev.error.errorMessage || "Aborted");
          err.name = "AbortError";
          throw err;
        }
        throw modelError(
          ev.error.errorMessage || `Model stream error (${targetModel.provider}/${targetModel.id})`,
          streamedText !== "" || streamedToolCalls.length > 0,
        );
      }
    }

    if (options.signal?.aborted) {
      const err = new Error("Aborted");
      err.name = "AbortError";
      throw err;
    }

    if (!finalMessage && typeof eventStream.result === "function") {
      try {
        finalMessage = await eventStream.result();
      } catch {
        finalMessage = null;
      }
    }

    let blocks: ContentBlock[];
    let uncached = 0;
    let cached = 0;
    let cacheWrite = 0;
    let output = 0;

    if (finalMessage) {
      if (finalMessage.stopReason === "aborted") {
        const err = new Error(finalMessage.errorMessage || "Aborted");
        err.name = "AbortError";
        throw err;
      }
      if (finalMessage.stopReason === "error") {
        throw modelError(
          finalMessage.errorMessage || `Model call failed (${targetModel.id})`,
          streamedText !== "" || streamedToolCalls.length > 0,
        );
      }
      blocks = fromPiAssistantMessage(finalMessage);
      if (finalMessage.usage) {
        uncached = finalMessage.usage.input ?? 0;
        cached = finalMessage.usage.cacheRead ?? 0;
        cacheWrite = finalMessage.usage.cacheWrite ?? 0;
        output = finalMessage.usage.output ?? 0;
      }
    } else {
      blocks = [];
      if (streamedThinking) {
        blocks.push({ type: "thinking", thinking: streamedThinking });
      }
      if (streamedText) {
        blocks.push({ type: "text", text: streamedText });
      }
      for (const tc of streamedToolCalls) {
        blocks.push({
          type: "tool_use",
          id: tc.id,
          name: tc.name,
          input: (tc.arguments && typeof tc.arguments === "object" ? { ...tc.arguments } : {}),
        });
      }
    }

    const call = this.recordUsage({
      uncached,
      output,
      cached,
      cacheWrite,
      tag: options.tag || "untagged",
      model: `${targetModel.provider}/${targetModel.id}`,
      effort: reasoning ?? null,
      site: options.site ?? null,
      durationMs: Date.now() - started,
    });

    return { blocks, call };
  }
}
