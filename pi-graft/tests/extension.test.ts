import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { AgentMessage, AgentTool, AgentToolResult } from "@earendil-works/pi-agent-core";
import type {
  AssistantMessage,
  AssistantMessageEvent,
  Context,
  Model,
  ModelsSimpleStreamOptions,
} from "@earendil-works/pi-ai";
import type {
  BeforeAgentStartEvent,
  ContextEventResult,
  CustomMessage,
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionToolContext,
  MessageRenderer,
  ToolCallEventResult,
  ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { PiModelProvider, fromPiAssistantMessage, toPiContext } from "../src/providers.js";

// Mock peer dependencies (`@earendil-works/pi-coding-agent` and `@earendil-works/pi-tui`)
// which are provided at runtime by Pi's jiti loader and are intentionally NOT in node_modules/.
vi.mock("@earendil-works/pi-tui", () => {
  class Text {
    text: string;
    constructor(text = "") {
      this.text = text;
    }
    setText(t: string) {
      this.text = t;
    }
    invalidate() {}
    render() {
      return this.text.split("\n");
    }
  }
  class Markdown {
    text: string;
    constructor(text = "") {
      this.text = text;
    }
    setText(t: string) {
      this.text = t;
    }
    invalidate() {}
    render() {
      return this.text.split("\n");
    }
  }
  return { Text, Markdown };
});

const mockHostState = vi.hoisted(() => ({
  agentDir: "/tmp/mock-pi-agent-dir",
  loadSkillsImpl: () => ({ skills: [] as any[], diagnostics: [] as any[] }),
}));

function makeMockAgentTool(
  name: string,
  fn?: (args: Record<string, unknown>, signal?: AbortSignal) => Promise<string> | string,
): AgentTool<any> {
  return {
    name,
    label: name,
    description: `Mock ${name} tool`,
    parameters: {
      type: "object",
      properties: {
        path: { type: "string" },
        command: { type: "string" },
        query: { type: "string" },
      },
    },
    execute: async (_id: string, params: Record<string, unknown>, signal?: AbortSignal) => {
      const text = fn ? await fn(params, signal) : `${name}:${JSON.stringify(params)}`;
      return { content: [{ type: "text", text }], details: undefined };
    },
  };
}

vi.mock("@earendil-works/pi-coding-agent", () => {
  return {
    getAgentDir: () => mockHostState.agentDir,
    loadSkills: (opts: any) => (mockHostState.loadSkillsImpl as any)(opts),
    createReadTool: () => makeMockAgentTool("read"),
    createGrepTool: () => makeMockAgentTool("grep"),
    createFindTool: () => makeMockAgentTool("find"),
    createLsTool: () => makeMockAgentTool("ls"),
    createEditTool: () => makeMockAgentTool("edit"),
    createWriteTool: () => makeMockAgentTool("write"),
    createBashTool: () =>
      makeMockAgentTool("bash", async (params, signal) => {
        if (params.command === "sleep") {
          await new Promise<void>((resolve, reject) => {
            const t = setTimeout(resolve, 5000);
            signal?.addEventListener("abort", () => {
              clearTimeout(t);
              reject(new Error("Aborted"));
            });
          });
        }
        return `ran:${String(params.command ?? "")}`;
      }),
    getMarkdownTheme: () => ({
      heading: (s: string) => s,
      link: (s: string) => s,
      linkUrl: (s: string) => s,
      code: (s: string) => s,
      codeBlock: (s: string) => s,
      codeBlockBorder: (s: string) => s,
      quote: (s: string) => s,
      quoteBorder: (s: string) => s,
      hr: (s: string) => s,
      listBullet: (s: string) => s,
      bold: (s: string) => s,
      italic: (s: string) => s,
      strikethrough: (s: string) => s,
      underline: (s: string) => s,
    }),
  };
});

import { Store, validate } from "../src/db.js";
import graftExtension, { parseMinBranchSkills } from "../src/extension.js";
import { LONE_DETACHED, SKIPPED_STEERED } from "../src/harness.js";

const cleanupDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-graft-ext-"));
  cleanupDirs.push(dir);
  return dir;
}

afterEach(() => {
  mockHostState.agentDir = "/tmp/mock-pi-agent-dir";
  mockHostState.loadSkillsImpl = () => ({ skills: [], diagnostics: [] });
  while (cleanupDirs.length > 0) {
    const dir = cleanupDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function makeTestModel(id = "claude-sonnet-4-6", provider = "anthropic"): Model {
  return {
    id,
    name: id,
    api: "anthropic-messages",
    provider,
    baseUrl: "https://api.example.test",
    input: ["text"],
    reasoning: true,
    contextWindow: 200_000,
    maxTokens: 8192,
    cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
  };
}

function makeFakeEventStream(events: AssistantMessageEvent[], finalMsg?: AssistantMessage) {
  return {
    async *[Symbol.asyncIterator]() {
      for (const ev of events) {
        yield ev;
      }
    },
    async result() {
      if (finalMsg) return finalMsg;
      const done = events.find((e) => e.type === "done");
      if (done && done.type === "done") return done.message;
      throw new Error("no final message");
    },
  };
}

function makeAssistantMsg(
  model: Model,
  content: AssistantMessage["content"],
  opts: {
    stopReason?: AssistantMessage["stopReason"];
    input?: number;
    output?: number;
    cacheRead?: number;
    cacheWrite?: number;
    errorMessage?: string;
  } = {},
): AssistantMessage {
  return {
    role: "assistant",
    content,
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: {
      input: opts.input ?? 100,
      output: opts.output ?? 25,
      cacheRead: opts.cacheRead ?? 40,
      cacheWrite: opts.cacheWrite ?? 10,
      totalTokens:
        (opts.input ?? 100) + (opts.output ?? 25) + (opts.cacheRead ?? 40) + (opts.cacheWrite ?? 10),
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: opts.stopReason ?? "stop",
    errorMessage: opts.errorMessage,
    timestamp: Date.now(),
  };
}

function makePromptOptions(cwd: string, sections: Record<string, string> = {}) {
  return {
    cwd,
    selectedTools: ["read", "bash", "edit", "write", "graft_fork", "graft_stop", "graft_search"],
    hiddenTools: [],
    toolSnippets: {},
    toolGuidelines: {},
    promptGuidelines: [],
    appendSystemPrompt: "",
    sections: { ...sections },
    contextFiles: [],
    skills: [],
  };
}

function messageText(msg: any): string {
  if (!msg) return "";
  if (typeof msg.content === "string") return msg.content;
  if (Array.isArray(msg.content)) {
    return msg.content
      .filter((b: any) => b.type === "text" && typeof b.text === "string")
      .map((b: any) => b.text)
      .join("\n");
  }
  return "";
}

describe("PiModelProvider stream & context translation", () => {
  it("translates neutral messages (including assistant-first and toolResult) to Pi Context and streams events", async () => {
    const model = makeTestModel();
    const altModel = makeTestModel("claude-haiku-4-5", "anthropic");
    let capturedContext: Context | null = null;
    let capturedOptions: ModelsSimpleStreamOptions | undefined;

    const finalMsg = makeAssistantMsg(
      model,
      [
        { type: "thinking", thinking: "plan step", thinkingSignature: "sig-1" },
        { type: "text", text: "Hello Pi!" },
        { type: "toolCall", id: "tc-1", name: "read", arguments: { path: "README.md" } },
      ],
      { stopReason: "toolUse", input: 120, output: 30, cacheRead: 80, cacheWrite: 20 },
    );

    const registry = {
      find: (p: string, id: string) =>
        p === "anthropic" && id === altModel.id ? altModel : p === "anthropic" && id === model.id ? model : undefined,
      getAvailable: () => [model, altModel],
      getAll: () => [model, altModel],
      streamSimple: (_m: Model, ctx: Context, opts?: ModelsSimpleStreamOptions) => {
        capturedContext = ctx;
        capturedOptions = opts;
        return makeFakeEventStream(
          [
            { type: "start", partial: finalMsg },
            { type: "thinking_delta", contentIndex: 0, delta: "plan ", partial: finalMsg },
            { type: "text_delta", contentIndex: 1, delta: "Hello ", partial: finalMsg },
            { type: "text_delta", contentIndex: 1, delta: "Pi!", partial: finalMsg },
            {
              type: "toolcall_end",
              contentIndex: 2,
              toolCall: { type: "toolCall", id: "tc-1", name: "read", arguments: { path: "README.md" } },
              partial: finalMsg,
            },
            { type: "done", reason: "toolUse", message: finalMsg },
          ],
          finalMsg,
        ) as any;
      },
    };

    const provider = new PiModelProvider({
      modelRegistry: registry,
      model,
      thinkingLevel: "medium",
      sessionId: "sess-1",
    });

    const deltas: string[] = [];
    const thinkDeltas: string[] = [];
    const resp = await provider.call(
      "System prompt here",
      [
        { role: "user", content: [{ type: "text", text: "Read readme" }] },
        {
          role: "assistant",
          content: [{ type: "tool_use", id: "prev-1", name: "ls", input: { path: "." } }],
        },
        {
          role: "user",
          content: [
            { type: "tool_result", tool_use_id: "prev-1", content: "README.md", is_error: false },
            { type: "text", text: "Now open it" },
          ],
        },
      ],
      [{ name: "read", description: "Read file", inputSchema: { type: "object", properties: {} } }],
      {
        tag: "original",
        onTextDelta: (d) => deltas.push(d),
        onThinkingDelta: (d) => thinkDeltas.push(d),
      },
    );

    expect(deltas).toEqual(["Hello ", "Pi!"]);
    expect(thinkDeltas).toEqual(["plan "]);
    expect(capturedContext!.systemPrompt).toBe("System prompt here");
    expect(capturedContext!.tools).toHaveLength(1);
    expect(capturedContext!.messages.map((m) => m.role)).toEqual([
      "user",
      "assistant",
      "toolResult",
      "user",
    ]);
    const toolResMsg = capturedContext!.messages[2];
    expect(toolResMsg.role === "toolResult" && toolResMsg.toolName).toBe("ls");
    expect(capturedOptions?.reasoning).toBe("medium");

    expect(resp.blocks).toEqual([
      { type: "thinking", thinking: "plan step", signature: "sig-1" },
      { type: "text", text: "Hello Pi!" },
      { type: "tool_use", id: "tc-1", name: "read", input: { path: "README.md" } },
    ]);

    expect(provider.usage.calls).toBe(1);
    expect(provider.usage.uncached).toBe(120);
    expect(provider.usage.cached).toBe(80);
    expect(provider.usage.cacheWrite).toBe(20);
    expect(provider.usage.input).toBe(220);
    expect(provider.usage.output).toBe(30);

    // Assistant-first neutral view (e.g. reason-only branch seed) prepends wire-only "." user turn
    const assistantFirstCtx = toPiContext(
      "sys",
      [{ role: "assistant", content: [{ type: "tool_use", id: "f1", name: "graft_fork", input: {} }] }],
      [],
      model,
    );
    expect(assistantFirstCtx.messages[0].role).toBe("user");
    expect(assistantFirstCtx.messages[1].role).toBe("assistant");

    // Redacted thinking roundtrip
    const redactedBlocks = fromPiAssistantMessage(
      makeAssistantMsg(model, [
        { type: "thinking", thinking: "", thinkingSignature: "opaque-blob", redacted: true },
      ]),
    );
    expect(redactedBlocks).toEqual([{ type: "thinking", redacted: "opaque-blob" }]);
  });

  it("propagates stream error and AbortError cleanly", async () => {
    const model = makeTestModel();
    const errMsg = makeAssistantMsg(model, [], {
      stopReason: "error",
      errorMessage: "invalid request: unknown field",
    });
    const provider = new PiModelProvider({
      modelRegistry: {
        find: () => model,
        getAvailable: () => [model],
        getAll: () => [model],
        streamSimple: () =>
          makeFakeEventStream([{ type: "error", reason: "error", error: errMsg }], errMsg) as any,
      },
      model,
    });

    await expect(
      provider.call("sys", [{ role: "user", content: [{ type: "text", text: "hi" }] }], []),
    ).rejects.toThrow("invalid request: unknown field");

    const ac = new AbortController();
    ac.abort();
    await expect(
      provider.call("sys", [{ role: "user", content: [{ type: "text", text: "hi" }] }], [], {
        signal: ac.signal,
      }),
    ).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("graftExtension (native Pi lifecycle & tool composition)", () => {
  function createMockHarness(
    cwd: string,
    branchStreamHandler: (model: Model, ctx: Context, opts?: ModelsSimpleStreamOptions) => any,
    initialFlags: Record<string, boolean | string> = {},
    hostOptions: {
      isProjectTrusted?: boolean;
      systemPrompt?: string;
      activeTools?: string[];
      runtimeTools?: AgentTool<any>[];
      settings?: Record<string, unknown>;
      commands?: Array<{
        name: string;
        description?: string;
        source: "extension" | "prompt" | "skill";
        sourceInfo: {
          path: string;
          source: string;
          scope: "user" | "project" | "temporary";
          origin: "package" | "top-level";
          baseDir?: string;
        };
      }>;
    } = {},
  ) {
    const handlers = new Map<string, Array<(event: any, ctx: any) => any>>();
    const registeredTools = new Map<string, ToolDefinition<any, any, any>>();
    const commands = new Map<string, { description?: string; handler: (args: string, ctx: any) => Promise<void> }>();
    const flags = new Map<string, { type: "boolean" | "string"; default?: boolean | string; description?: string }>();
    const flagValues = new Map<string, boolean | string>(Object.entries(initialFlags));
    const renderers = new Map<string, MessageRenderer<any>>();
    const sentMessages: Array<{
      customType: string;
      content: unknown;
      display: boolean;
      details?: unknown;
      options?: { triggerTurn?: boolean; deliverAs?: "steer" | "followUp" | "nextTurn" };
    }> = [];
    const notifications: Array<{ message: string; type?: string }> = [];
    const statuses = new Map<string, string | undefined>();
    const widgets = new Map<string, string[] | undefined>();
    const branchEntries: any[] = [];

    let activeTools = [
      ...(hostOptions.activeTools ?? ["read", "bash", "edit", "write", "grep", "find", "ls"]),
    ];
    let liveSystemPrompt = hostOptions.systemPrompt ?? "You are Pi, an expert coding assistant.";
    const model = makeTestModel();

    const pi: ExtensionAPI = {
      on: ((event: string, handler: any) => {
        const list = handlers.get(event) ?? [];
        list.push(handler);
        handlers.set(event, list);
        return () => {
          const cur = handlers.get(event) ?? [];
          handlers.set(
            event,
            cur.filter((h) => h !== handler),
          );
        };
      }) as any,
      registerTool: (tool) => {
        registeredTools.set(tool.name, tool);
        if (!activeTools.includes(tool.name)) {
          activeTools.push(tool.name);
        }
      },
      registerCommand: (name, options) => {
        commands.set(name, { description: options.description, handler: options.handler });
      },
      registerShortcut: () => {},
      registerFlag: (name, options) => {
        flags.set(name, options);
        if (!flagValues.has(name) && options.default !== undefined) {
          flagValues.set(name, options.default);
        }
      },
      getFlag: (name) => flagValues.get(name),
      registerMessageRenderer: (customType, renderer) => {
        renderers.set(customType, renderer);
      },
      sendMessage: (msg, options) => {
        sentMessages.push({
          customType: msg.customType,
          content: msg.content,
          display: msg.display,
          details: msg.details,
          options,
        });
      },
      sendUserMessage: () => {},
      appendEntry: () => {},
      getActiveTools: () => [...activeTools],
      setActiveTools: (names: string[]) => {
        activeTools = [...names];
      },
      getSettings: () => hostOptions.settings ?? {},
      getCommands: () => hostOptions.commands ?? [],
      getThinkingLevel: () => "low",
      setThinkingLevel: () => {},
    };

    const ctx: ExtensionCommandContext = {
      cwd,
      mode: "tui",
      hasUI: true,
      model,
      thinkingLevel: "low",
      isIdle: () => true,
      isProjectTrusted: () => hostOptions.isProjectTrusted ?? true,
      signal: undefined,
      abort: () => {},
      hasPendingMessages: () => false,
      shutdown: () => {},
      getSystemPrompt: () => liveSystemPrompt,
      waitForIdle: async () => {},
      sessionManager: {
        getCwd: () => cwd,
        getSessionDir: () => cwd,
        getSessionId: () => "pi-sess-test",
        getSessionFile: () => undefined,
        getSessionName: () => "test",
        getBranch: () => branchEntries,
        getEntries: () => branchEntries,
      },
      modelRegistry: {
        getAll: () => [model],
        getAvailable: () => [model],
        find: (_p: string, id: string) => (id === model.id ? model : undefined),
        hasConfiguredAuth: () => true,
        streamSimple: branchStreamHandler,
        complete: async () => makeAssistantMsg(model, []),
      } as any,
      ui: {
        select: async () => undefined,
        confirm: async () => false,
        input: async () => undefined,
        notify: (message, type) => {
          notifications.push({ message, type });
        },
        onTerminalInput: () => () => {},
        setStatus: (key, text) => {
          statuses.set(key, text);
        },
        setWorkingMessage: () => {},
        setWorkingVisible: () => {},
        setWidget: (key: string, content: any) => {
          widgets.set(key, Array.isArray(content) ? content : undefined);
        },
        theme: {
          fg: (_c: string, t: string) => t,
          bg: (_c: string, t: string) => t,
          bold: (t: string) => t,
          italic: (t: string) => t,
          underline: (t: string) => t,
          inverse: (t: string) => t,
          strikethrough: (t: string) => t,
        },
      },
    };

    const makeToolCtx = (extraTools?: AgentTool<any>[]): ExtensionToolContext => ({
      ...ctx,
      tools: extraTools ?? hostOptions.runtimeTools ?? [
        makeMockAgentTool("read"),
        makeMockAgentTool("bash"),
      ],
      executeTool: async () => {
        throw new Error("not used directly");
      },
    });

    const emit = async (event: string, payload: any): Promise<any> => {
      let last: any;
      for (const h of handlers.get(event) ?? []) {
        last = await h(payload, ctx);
      }
      return last;
    };

    const setLiveSystemPrompt = (next: string): void => {
      liveSystemPrompt = next;
    };

    return {
      pi,
      ctx,
      model,
      handlers,
      registeredTools,
      flags,
      commands,
      renderers,
      sentMessages,
      notifications,
      statuses,
      widgets,
      branchEntries,
      makeToolCtx,
      emit,
      setLiveSystemPrompt,
      getActiveTools: () => [...activeTools],
    };
  }

  it("registers tools/flags/commands without hijacking pi.on('input'), runs a current branch with live progress, and projects pointer-joined main context", async () => {
    const cwd = makeTempDir();
    const dbFile = path.join(cwd, "custom.db");
    const graftLiveWidgetCalls: Array<string[] | undefined> = [];
    const graftBranchesNonEmptySnapshots: string[][] = [];
    const partialUpdates: string[] = [];

    let resolveStep2Started!: () => void;
    const step2Started = new Promise<void>((r) => {
      resolveStep2Started = r;
    });
    let releaseStep2!: () => void;
    const step2Gate = new Promise<void>((r) => {
      releaseStep2 = r;
    });

    let branchCalls = 0;
    const harness = createMockHarness(
      cwd,
      (model) => {
        branchCalls += 1;
        if (branchCalls === 1) {
          const msg = makeAssistantMsg(
            model,
            [
              { type: "thinking", thinking: "Inspecting HANDOFF.md in branch" },
              { type: "toolCall", id: "b-read-1", name: "read", arguments: { path: "HANDOFF.md" } },
            ],
            { stopReason: "toolUse" },
          );
          return makeFakeEventStream(
            [
              { type: "start", partial: msg },
              {
                type: "thinking_delta",
                contentIndex: 0,
                delta: "Inspecting HANDOFF.md in branch",
                partial: msg,
              },
              {
                type: "toolcall_end",
                contentIndex: 1,
                toolCall: { type: "toolCall", id: "b-read-1", name: "read", arguments: { path: "HANDOFF.md" } },
                partial: msg,
              },
              { type: "done", reason: "toolUse", message: msg },
            ],
            msg,
          );
        }
        const msg = makeAssistantMsg(
          model,
          [
            { type: "thinking", thinking: "Summarizing HANDOFF findings" },
            { type: "text", text: "Checked HANDOFF.md: all tests green." },
          ],
          { stopReason: "stop" },
        );
        return {
          async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
            yield { type: "start", partial: msg };
            yield {
              type: "thinking_delta",
              contentIndex: 0,
              delta: "Summarizing HANDOFF findings",
              partial: msg,
            };
            resolveStep2Started();
            await step2Gate;
            yield {
              type: "text_delta",
              contentIndex: 1,
              delta: "Checked HANDOFF.md: all tests green.",
              partial: msg,
            };
            yield { type: "done", reason: "stop", message: msg };
          },
          async result() {
            return msg;
          },
        };
      },
      { "graft-db": dbFile },
    );

    const origSetWidget = harness.ctx.ui.setWidget;
    harness.ctx.ui.setWidget = ((key: string, content: any) => {
      if (key === "graft-live") {
        graftLiveWidgetCalls.push(Array.isArray(content) ? [...content] : undefined);
      }
      if (key === "graft-branches" && Array.isArray(content) && content.length > 0) {
        graftBranchesNonEmptySnapshots.push([...content]);
      }
      origSetWidget(key, content);
    }) as any;

    graftExtension(harness.pi);

    // `input` handler only intercepts `steer` while a `current` branch is active; idle prompts pass straight through
    expect(
      await harness.emit("input", { type: "input", text: "hello", source: "interactive" }),
    ).toEqual({ action: "continue" });
    expect(
      await harness.emit("input", {
        type: "input",
        text: "steer idle",
        source: "interactive",
        streamingBehavior: "steer",
      }),
    ).toEqual({ action: "continue" });

    // Real Pi tools, flags, commands registered
    expect([...harness.registeredTools.keys()].sort()).toEqual([
      "graft_fork",
      "graft_search",
      "graft_stop",
    ]);
    expect([...harness.flags.keys()].sort()).toEqual([
      "graft-db",
      "graft-min-branch-skills",
      "graft-skills-dir",
      "no-graft",
    ]);
    expect([...harness.commands.keys()].sort()).toEqual([
      "branches",
      "dump",
      "graft",
      "search",
      "sessions",
      "stop",
      "usage",
    ]);

    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    expect(harness.statuses.get("graft")).toBe("graft: idle");
    expect(fs.existsSync(dbFile)).toBe(true);

    // Turn 1: user prompt flows through native before_agent_start + context
    const promptOpts = makePromptOptions(cwd);
    const startEvt: BeforeAgentStartEvent = {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Check repo status",
      systemPrompt: "You are Pi, an expert coding assistant.",
      systemPromptOptions: promptOpts,
    };
    await harness.emit("before_agent_start", startEvt);

    // Injects sections.graft without modifying Pi's base prompt
    expect(promptOpts.sections.graft).toContain("## fork");
    expect(promptOpts.sections.graft).toContain("graft_search(query, limit?, scope?)");

    // `context` returns [#1]-tagged SQLite view
    const ctxRes1 = (await harness.emit("context", {
      type: "context",
      messages: [{ role: "user", content: [{ type: "text", text: "Check repo status" }], timestamp: 1 }],
    })) as ContextEventResult;
    expect(ctxRes1.messages).toHaveLength(1);
    expect(messageText(ctxRes1.messages![0])).toBe("[#1] Check repo status");

    // Main emits assistant toolCall -> graft_fork(current={...})
    const forkCallMsg = makeAssistantMsg(
      harness.model,
      [
        {
          type: "toolCall",
          id: "tc-fork-1",
          name: "graft_fork",
          arguments: {
            current: {
              id: "status-check",
              skills: [],
              messages: [1],
              reason: "inspect repo status",
            },
          },
        },
      ],
      { stopReason: "toolUse" },
    );
    await harness.emit("message_end", { type: "message_end", message: forkCallMsg });

    // Execute registered `graft_fork` tool
    const forkTool = harness.registeredTools.get("graft_fork")!;
    const forkPromise = forkTool.execute(
      "tc-fork-1",
      {
        current: {
          id: "status-check",
          skills: [],
          messages: [1],
          reason: "inspect repo status",
        },
      },
      undefined,
      (partial) => partialUpdates.push(messageText(partial)),
      harness.makeToolCtx([
        makeMockAgentTool("read", () => "NOISY_RAW_HANDOFF_CONTENT_SHOULD_STAY_OFF_MAIN"),
      ]),
    );

    try {
      await step2Started;
      await new Promise((r) => setTimeout(r, 15));

      // Live progress streams strictly to the native `fork` tool card via onUpdate
      expect(partialUpdates.length).toBeGreaterThan(0);
      const latestUpdate = partialUpdates[partialUpdates.length - 1];
      expect(latestUpdate).toContain("status-check");
      expect(latestUpdate).toContain("step 2");
      expect(latestUpdate).toContain("Summarizing HANDOFF findings");
      expect(latestUpdate).toContain("read HANDOFF.md");

      // Neither `graft-live` nor `graft-branches` is rendered during a current-only branch
      expect(graftLiveWidgetCalls).toHaveLength(0);
      expect(harness.widgets.get("graft-live")).toBeUndefined();
      expect(harness.widgets.get("graft-branches")).toBeUndefined();
      expect(graftBranchesNonEmptySnapshots).toHaveLength(0);
    } finally {
      releaseStep2();
    }

    const forkResult = (await forkPromise) as AgentToolResult<any>;
    expect(forkResult.isError).toBe(false);
    expect(forkResult.terminate).toBeUndefined();
    expect(messageText(forkResult)).toContain("Checked HANDOFF.md: all tests green.");
    expect(graftLiveWidgetCalls).toHaveLength(0);
    expect(harness.widgets.get("graft-live")).toBeUndefined();
    expect(graftBranchesNonEmptySnapshots).toHaveLength(0);

    // Renderers smoke check
    const callComp = forkTool.renderCall!(
      { current: { id: "status-check", reason: "inspect repo status" } },
      harness.ctx.ui.theme,
      {} as any,
    );
    expect(callComp.render(80)[0]).toContain("graft_fork");
    expect(callComp.render(80)[0]).toContain("status-check");
    const resComp = forkTool.renderResult!(
      forkResult,
      { expanded: false, isPartial: false },
      harness.ctx.ui.theme,
      {} as any,
    );
    expect(resComp.render(80).join("\n")).toContain("Checked HANDOFF.md: all tests green.");

    // Next `context` call sees pointer-joined branch text + merge() + merge result with ZERO branch tool noise!
    const ctxRes2 = (await harness.emit("context", {
      type: "context",
      messages: [],
    })) as ContextEventResult;
    const serialized = JSON.stringify(ctxRes2.messages);
    expect(serialized).toContain("Checked HANDOFF.md: all tests green.");
    expect(serialized).toContain("merge-status-check");
    expect(serialized).toContain("status-check merged.");
    expect(serialized).not.toContain("NOISY_RAW_HANDOFF_CONTENT_SHOULD_STAY_OFF_MAIN");

    // Slash commands work cleanly
    for (const [cmd, arg] of [
      ["graft", "status"],
      ["branches", ""],
      ["usage", ""],
      ["sessions", ""],
      ["search", "NOISY_RAW_HANDOFF"],
      ["dump", ""],
    ] as const) {
      const before = harness.sentMessages.length;
      await harness.commands.get(cmd)!.handler(arg, harness.ctx);
      expect(harness.sentMessages.length).toBe(before + 1);
      expect(harness.sentMessages[before].customType).toBe("graft-info");
    }

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    expect(harness.statuses.get("graft")).toBeUndefined();
  });

  it("composes natively with @kky42/pi-goal custom triggerTurn messages, preserves extension-injected custom reminders, and handles unknown / typos like /gaol", async () => {
    const cwd = makeTempDir();
    let capturedBranchSystem = "";

    const harness = createMockHarness(cwd, (model, ctx) => {
      capturedBranchSystem = ctx.systemPrompt ?? "";
      const msg = makeAssistantMsg(model, [{ type: "text", text: "Goal step done." }]);
      return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // 1) @kky42/pi-goal starts a turn via pi.sendMessage({ customType: "pi-codex-goal", ... }, { triggerTurn: true })
    const goalTriggerMsg: CustomMessage = {
      role: "custom",
      customType: "pi-codex-goal",
      content: "<goal>Implement native Pi lifecycle composition</goal>",
      display: true,
      timestamp: 1001,
    };
    const promptOpts = makePromptOptions(cwd, {
      goal: "<goal_state>Active goal: ship native Pi composition</goal_state>",
    });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "custom",
      message: goalTriggerMsg,
      systemPrompt:
        "You are Pi.\n\n<goal>\n<goal_state>Active goal: ship native Pi composition</goal_state>\n</goal>",
      systemPromptOptions: promptOpts,
    });

    expect(promptOpts.sections.graft).toContain("## fork");
    expect(promptOpts.sections.goal).toContain("Active goal");

    // Another extension's before_agent_start also returned `{ message: reminderMsg }`
    const reminderMsg: CustomMessage = {
      role: "custom",
      customType: "pi-goal-reminder",
      content: "Verify all tests before closing the goal.",
      display: false,
      timestamp: 1002,
    };

    const ctxAfterGoal = (await harness.emit("context", {
      type: "context",
      messages: [goalTriggerMsg as unknown as AgentMessage, reminderMsg as unknown as AgentMessage],
    })) as ContextEventResult;

    // SQLite view contains `[#1] <goal>...` (not duplicated), AND trailing `pi-goal-reminder` is preserved!
    expect(ctxAfterGoal.messages).toHaveLength(2);
    expect(ctxAfterGoal.messages![0].role).toBe("user");
    expect(messageText(ctxAfterGoal.messages![0])).toBe(
      "[#1] <goal>Implement native Pi lifecycle composition</goal>",
    );
    expect((ctxAfterGoal.messages![1] as any).role).toBe("custom");
    expect((ctxAfterGoal.messages![1] as any).customType).toBe("pi-goal-reminder");

    // Fork a branch while pi-goal's <goal> section is active in ctx.getSystemPrompt() (alongside <graft>)
    harness.setLiveSystemPrompt(
      "You are Pi.\n\n<goal>\nActive goal: ship native Pi composition\n</goal>\n\n<graft>\n## fork\nMAIN ONLY\n</graft>",
    );
    const forkCallMsg = makeAssistantMsg(
      harness.model,
      [
        {
          type: "toolCall",
          id: "tc-goal-fork",
          name: "graft_fork",
          arguments: {
            current: { id: "goal-work", skills: [], messages: [1], reason: "do goal step", wake: false },
          },
        },
      ],
      { stopReason: "toolUse" },
    );
    await harness.emit("message_end", { type: "message_end", message: forkCallMsg });
    const forkRes = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-goal-fork",
      { current: { id: "goal-work", skills: [], messages: [1], reason: "do goal step", wake: false } },
      undefined,
      undefined,
      harness.makeToolCtx(),
    );

    // wake: false + clean reply => terminate: true
    expect(forkRes.terminate).toBe(true);
    // Branch inherited <goal> section from Pi's system prompt, WITHOUT main's <graft> / ## fork!
    expect(capturedBranchSystem).toContain("Active goal: ship native Pi composition");
    expect(capturedBranchSystem).not.toContain("MAIN ONLY");
    expect(capturedBranchSystem).toContain("## merge");

    // 2) Unknown slash typo `/gaol resume` flows natively through before_agent_start ("user")
    const typoOpts = makePromptOptions(cwd);
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "/gaol resume",
      systemPrompt: "You are Pi.",
      systemPromptOptions: typoOpts,
    });
    const ctxAfterTypo = (await harness.emit("context", {
      type: "context",
      messages: [],
    })) as ContextEventResult;
    const lastMsg = ctxAfterTypo.messages![ctxAfterTypo.messages!.length - 1];
    expect(messageText(lastMsg)).toContain("/gaol resume");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("exposes third-party extension tools (pi-web-access web_search) and MCP tools to BOTH current and detached branches", async () => {
    const cwd = makeTempDir();
    const invoked: string[] = [];

    const webSearchTool = makeMockAgentTool("web_search", (args) => {
      invoked.push(`web_search:${String(args.query ?? "")}`);
      return `Web result for ${String(args.query ?? "")}`;
    });
    const mcpLookupTool = makeMockAgentTool("mcp__docs__lookup", (args) => {
      invoked.push(`mcp__docs__lookup:${String(args.query ?? "")}`);
      return `MCP doc for ${String(args.query ?? "")}`;
    });

    const branchStep = new Map<string, number>();
    const harness = createMockHarness(cwd, (model, ctx) => {
      const sys = ctx.systemPrompt ?? "";
      const isCurrent = sys.includes("id cur-web");
      const branchId = isCurrent ? "cur-web" : "det-mcp";
      const step = (branchStep.get(branchId) ?? 0) + 1;
      branchStep.set(branchId, step);

      const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      expect(toolNames.has("web_search")).toBe(true);
      expect(toolNames.has("mcp__docs__lookup")).toBe(true);
      expect(toolNames.has("graft_search")).toBe(true);
      expect(toolNames.has("graft_fork")).toBe(false);

      if (step === 1) {
        const call = isCurrent
          ? { type: "toolCall" as const, id: "ws-1", name: "web_search", arguments: { query: "pi extensions" } }
          : { type: "toolCall" as const, id: "mcp-1", name: "mcp__docs__lookup", arguments: { query: "hsm" } };
        const msg = makeAssistantMsg(model, [call], { stopReason: "toolUse" });
        return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
      }
      const msg = makeAssistantMsg(model, [
        { type: "text", text: isCurrent ? "Current web search finished." : "Detached MCP lookup finished." },
      ]);
      return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
    });

    const graftBranchesSnapshots: string[][] = [];
    const origSetWidget = harness.ctx.ui.setWidget;
    harness.ctx.ui.setWidget = ((key: string, content: any) => {
      if (key === "graft-branches" && Array.isArray(content)) {
        graftBranchesSnapshots.push([...content]);
      }
      origSetWidget(key, content);
    }) as any;

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Search web and MCP docs",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    const forkArgs = {
      current: { id: "cur-web", skills: [], messages: [1], reason: "search web" },
      detached: [{ id: "det-mcp", skills: [], messages: [1], reason: "lookup mcp docs" }],
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-ext-tools", name: "graft_fork", arguments: forkArgs }],
        { stopReason: "toolUse" },
      ),
    });

    const forkRes = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-ext-tools",
      forkArgs,
      undefined,
      undefined,
      harness.makeToolCtx([
        makeMockAgentTool("read"),
        webSearchTool,
        mcpLookupTool,
        // Own tools in ctx.tools must be filtered out from branch baseTools
        makeMockAgentTool("graft_fork"),
        makeMockAgentTool("graft_stop"),
        makeMockAgentTool("graft_search"),
      ]),
    );
    expect(forkRes.isError).toBe(false);

    // Wait briefly for detached branch to finish & commit join
    await new Promise((r) => setTimeout(r, 100));

    expect(invoked).toContain("web_search:pi extensions");
    expect(invoked).toContain("mcp__docs__lookup:hsm");
    // `graft-branches` only ever lists detached branches, never `current` branches
    expect(graftBranchesSnapshots.length).toBeGreaterThan(0);
    for (const snap of graftBranchesSnapshots) {
      const rendered = snap.join("\n");
      expect(rendered).toContain("det-mcp");
      expect(rendered).not.toContain("cur-web");
    }

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("does not strip or collide with a third-party AgentTool literally named `search` alongside `graft_search`", async () => {
    const cwd = makeTempDir();
    const externalInvocations: string[] = [];
    const bareThirdPartySearch = makeMockAgentTool("search", (args) => {
      externalInvocations.push(`third_party_search:${String(args.query ?? "")}`);
      return `EXT_SEARCH_RESULT:${String(args.query ?? "")}`;
    });

    let branchStep = 0;
    let sawToolNames: Set<string> = new Set();
    let lastBranchResultText = "";

    const harness = createMockHarness(cwd, (model, ctx) => {
      branchStep += 1;
      sawToolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      if (branchStep === 1) {
        const msg = makeAssistantMsg(
          model,
          [
            {
              type: "toolCall",
              id: "tp-search-1",
              name: "search",
              arguments: { query: "quarterly-roadmap" },
            },
          ],
          { stopReason: "toolUse" },
        );
        return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
      }
      const lastToolRes = [...ctx.messages].reverse().find((m) => m.role === "toolResult");
      lastBranchResultText = messageText(lastToolRes);
      const msg = makeAssistantMsg(model, [{ type: "text", text: "Used third-party search cleanly." }]);
      return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Run third-party bare search tool",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    const forkArgs = {
      current: { id: "bare-search-check", skills: [], messages: [1], reason: "call bare search" },
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-bare-search", name: "graft_fork", arguments: forkArgs }],
        { stopReason: "toolUse" },
      ),
    });

    const res = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-bare-search",
      forkArgs,
      undefined,
      undefined,
      harness.makeToolCtx([
        makeMockAgentTool("read"),
        bareThirdPartySearch,
        makeMockAgentTool("graft_fork"),
        makeMockAgentTool("graft_stop"),
        makeMockAgentTool("graft_search"),
      ]),
    );
    expect(res.isError).toBe(false);
    expect(sawToolNames.has("search")).toBe(true);
    expect(sawToolNames.has("graft_search")).toBe(true);
    expect(sawToolNames.has("graft_merge")).toBe(true);
    expect(sawToolNames.has("graft_fork")).toBe(false);
    expect(externalInvocations).toEqual(["third_party_search:quarterly-roadmap"]);
    expect(lastBranchResultText).toBe("EXT_SEARCH_RESULT:quarterly-roadmap");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("automatically grants `graft_search` to forked branches even with skills: [] so branches recall dropped tool outputs without sqlite3", async () => {
    const cwd = makeTempDir();
    let branch1Step = 0;
    let branch2Step = 0;
    let branch2SearchOutput = "";

    const harness = createMockHarness(cwd, (model, ctx) => {
      const sys = ctx.systemPrompt ?? "";
      if (sys.includes("id first-scan")) {
        branch1Step += 1;
        if (branch1Step === 1) {
          const msg = makeAssistantMsg(
            model,
            [{ type: "toolCall", id: "r-secret", name: "read", arguments: { path: "build.log" } }],
            { stopReason: "toolUse" },
          );
          return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
        }
        const msg = makeAssistantMsg(model, [{ type: "text", text: "Build log scanned cleanly." }]);
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      }

      // Branch 2: forked with skills: [] — MUST have `graft_search` automatically!
      branch2Step += 1;
      const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      expect(toolNames.has("graft_search")).toBe(true);

      if (branch2Step === 1) {
        const msg = makeAssistantMsg(
          model,
          [
            {
              type: "toolCall",
              id: "b2-search",
              name: "graft_search",
              arguments: { query: "SECRET_BUILD_HASH_99142" },
            },
          ],
          { stopReason: "toolUse" },
        );
        return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
      }
      const lastToolRes = [...ctx.messages].reverse().find((m) => m.role === "toolResult");
      branch2SearchOutput = messageText(lastToolRes);
      const msg = makeAssistantMsg(model, [{ type: "text", text: "Found hash via search." }]);
      return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Scan build log",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    // Branch 1 reads build.log (containing SECRET_BUILD_HASH_99142), then replies without quoting it
    const fork1Args = {
      current: { id: "first-scan", skills: [], messages: [1], reason: "read build.log" },
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-f1", name: "graft_fork", arguments: fork1Args }],
        { stopReason: "toolUse" },
      ),
    });
    await harness.registeredTools.get("graft_fork")!.execute(
      "tc-f1",
      fork1Args,
      undefined,
      undefined,
      harness.makeToolCtx([
        makeMockAgentTool("read", () => "Artifact built: SECRET_BUILD_HASH_99142"),
      ]),
    );

    // Branch 2 is forked with skills: [] (NOT listing "search") and recalls SECRET_BUILD_HASH_99142 via graft_search()
    const fork2Args = {
      current: { id: "recall-hash", skills: [], messages: [1], reason: "find the build hash" },
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-f2", name: "graft_fork", arguments: fork2Args }],
        { stopReason: "toolUse" },
      ),
    });
    const res2 = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-f2",
      fork2Args,
      undefined,
      undefined,
      harness.makeToolCtx([makeMockAgentTool("read")]),
    );
    expect(res2.isError).toBe(false);
    expect(branch2SearchOutput).toContain("SECRET_BUILD_HASH_99142");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("runs detached background branches concurrently via BACKGROUND HSMs, wakes main via graft-merge, enforces LONE_DETACHED, and supports stop()", async () => {
    const cwd = makeTempDir();
    let releaseB1!: () => void;
    const b1Gate = new Promise<void>((r) => {
      releaseB1 = r;
    });
    let releaseB2!: () => void;
    const b2Gate = new Promise<void>((r) => {
      releaseB2 = r;
    });

    const harness = createMockHarness(cwd, (model, ctx, opts) => {
      const sys = ctx.systemPrompt ?? "";
      const isB1 = sys.includes("id det-one");
      const gate = isB1 ? b1Gate : b2Gate;
      const reply = isB1 ? "Detached one result." : "Detached two result.";
      const msg = makeAssistantMsg(model, [{ type: "text", text: reply }]);
      const abortMsg = makeAssistantMsg(model, [], { stopReason: "aborted", errorMessage: "Aborted" });
      return {
        async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
          yield { type: "start", partial: msg };
          let aborted = false;
          await new Promise<void>((resolve) => {
            const onAbort = () => {
              aborted = true;
              resolve();
            };
            opts?.signal?.addEventListener("abort", onAbort, { once: true });
            void gate.then(() => {
              opts?.signal?.removeEventListener("abort", onAbort);
              resolve();
            });
          });
          if (aborted || opts?.signal?.aborted) {
            yield { type: "error", reason: "aborted", error: abortMsg };
            return;
          }
          yield { type: "done", reason: "stop", message: msg };
        },
        async result() {
          return opts?.signal?.aborted ? abortMsg : msg;
        },
      };
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Run two parallel checks",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    // Lone detached branch is refused
    const loneArgs = { detached: [{ id: "solo", skills: [], messages: [1], reason: "only one" }] };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-lone", name: "graft_fork", arguments: loneArgs }],
        { stopReason: "toolUse" },
      ),
    });
    const loneRes = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-lone",
      loneArgs,
      undefined,
      undefined,
      harness.makeToolCtx(),
    );
    expect(loneRes.isError).toBe(true);
    expect(messageText(loneRes)).toContain(LONE_DETACHED);

    // Two detached branches start immediately and run concurrently
    const detArgs = {
      detached: [
        { id: "det-one", skills: [], messages: [1], reason: "part one" },
        { id: "det-two", skills: [], messages: [1], reason: "part two" },
      ],
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-det", name: "graft_fork", arguments: detArgs }],
        { stopReason: "toolUse" },
      ),
    });
    const detRes = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-det",
      detArgs,
      undefined,
      undefined,
      harness.makeToolCtx(),
    );
    expect(detRes.isError).toBe(false);
    expect(messageText(detRes)).toContain("det-one");
    expect(messageText(detRes)).toContain("det-two");
    expect(harness.statuses.get("graft")).toBe("graft: 2 detached");
    const twoDetWidget = harness.widgets.get("graft-branches");
    expect(twoDetWidget).toBeDefined();
    expect(twoDetWidget!.join("\n")).toContain("det-one");
    expect(twoDetWidget!.join("\n")).toContain("det-two");

    // Release det-one -> commits pointer-join and posts hidden graft-merge followUp wakeup!
    releaseB1();
    await new Promise((r) => setTimeout(r, 80));

    const oneDetWidget = harness.widgets.get("graft-branches");
    expect(oneDetWidget).toBeDefined();
    expect(oneDetWidget!.join("\n")).not.toContain("det-one");
    expect(oneDetWidget!.join("\n")).toContain("det-two");

    const mergeWake = harness.sentMessages.find((m) => m.customType === "graft-merge");
    expect(mergeWake).toBeDefined();
    expect(mergeWake?.display).toBe(false);
    expect(mergeWake?.options).toEqual({ triggerTurn: true, deliverAs: "followUp" });
    expect(String(mergeWake?.content)).toContain("det-one");

    // Simulate Pi waking main with graft-merge -> must NOT duplicate a user turn, and context has det-one's reply!
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "custom",
      message: {
        role: "custom",
        customType: "graft-merge",
        content: mergeWake!.content,
        display: false,
        timestamp: 2000,
      },
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });
    const ctxAfterMerge = (await harness.emit("context", {
      type: "context",
      messages: [],
    })) as ContextEventResult;
    const serialized = JSON.stringify(ctxAfterMerge.messages);
    expect(serialized).toContain("Detached one result.");
    expect(serialized).toContain("det-one merged.");
    expect(serialized).not.toContain("Detached branch det-one merged");

    // Stop det-two via the registered `graft_stop` tool
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-stop-2", name: "graft_stop", arguments: { ids: ["det-two"] } }],
        { stopReason: "toolUse" },
      ),
    });
    const stopRes = await harness.registeredTools.get("graft_stop")!.execute(
      "tc-stop-2",
      { ids: ["det-two"] },
      undefined,
      undefined,
      harness.makeToolCtx(),
    );
    expect(stopRes.isError).toBe(false);
    expect(messageText(stopRes)).toContain("stopped -> det-two");

    releaseB2();
    await new Promise((r) => setTimeout(r, 50));
    expect(harness.widgets.get("graft-branches")).toBeUndefined();
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("blocks non-stop sibling tools beside fork via tool_call and handles both [read, fork] and [fork, read] orderings", async () => {
    const cwd = makeTempDir();
    const harness = createMockHarness(cwd, (model) => {
      const msg = makeAssistantMsg(model, [{ type: "text", text: "Branch succeeded." }]);
      return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Do work",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    // Assistant emits [graft_fork, read] in the same message
    const mixedMsg = makeAssistantMsg(
      harness.model,
      [
        {
          type: "toolCall",
          id: "tc-fork-mixed",
          name: "graft_fork",
          arguments: { current: { id: "clean-b", skills: [], messages: [1], reason: "work" } },
        },
        {
          type: "toolCall",
          id: "tc-read-sibling",
          name: "read",
          arguments: { path: "README.md" },
        },
      ],
      { stopReason: "toolUse" },
    );
    await harness.emit("message_end", { type: "message_end", message: mixedMsg });

    // Sibling `read` is blocked by tool_call
    const blockDecision = (await harness.emit("tool_call", {
      type: "tool_call",
      toolCallId: "tc-read-sibling",
      toolName: "read",
      input: { path: "README.md" },
    })) as ToolCallEventResult;
    expect(blockDecision).toEqual({ block: true, reason: "not executed: call graft_fork on its own" });

    // `graft_stop` beside `graft_fork` is NOT blocked
    const stopAllowed = await harness.emit("tool_call", {
      type: "tool_call",
      toolCallId: "tc-stop-sibling",
      toolName: "graft_stop",
      input: { ids: ["x"] },
    });
    expect(stopAllowed).toBeUndefined();

    // Executing `graft_fork` BEFORE `read`'s toolResult arrives still validates and commits cleanly!
    const forkRes = await harness.registeredTools.get("graft_fork")!.execute(
      "tc-fork-mixed",
      { current: { id: "clean-b", skills: [], messages: [1], reason: "work" } },
      undefined,
      undefined,
      harness.makeToolCtx(),
    );
    expect(forkRes.isError).toBe(false);
    expect(messageText(forkRes)).toContain("Branch succeeded.");

    // Late message_end for blocked `read` is deduplicated cleanly
    await harness.emit("message_end", {
      type: "message_end",
      message: {
        role: "toolResult",
        toolCallId: "tc-read-sibling",
        toolName: "read",
        content: [{ type: "text", text: "not executed: call graft_fork on its own" }],
        isError: true,
        timestamp: Date.now(),
      },
    });

    const ctxAfter = (await harness.emit("context", { type: "context", messages: [] })) as ContextEventResult;
    const readResults = (ctxAfter.messages ?? []).filter(
      (m: any) => m.role === "toolResult" && m.toolCallId === "tc-read-sibling",
    );
    expect(readResults).toHaveLength(1);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("cancels a running current branch cleanly when Pi's AbortSignal fires (Esc) and leaves SQLite rootTl valid", async () => {
    const cwd = makeTempDir();
    let resolveStarted!: () => void;
    const branchStarted = new Promise<void>((r) => {
      resolveStarted = r;
    });
    let abortedBySignal = false;

    const harness = createMockHarness(cwd, (model, _ctx, opts) => {
      const msg = makeAssistantMsg(model, [{ type: "text", text: "Should not finish" }]);
      const abortMsg = makeAssistantMsg(model, [], { stopReason: "aborted", errorMessage: "Aborted" });
      return {
        async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
          yield { type: "start", partial: msg };
          resolveStarted();
          await new Promise<void>((resolve) => {
            if (opts?.signal?.aborted) {
              abortedBySignal = true;
              resolve();
              return;
            }
            opts?.signal?.addEventListener(
              "abort",
              () => {
                abortedBySignal = true;
                resolve();
              },
              { once: true },
            );
          });
          yield { type: "error", reason: "aborted", error: abortMsg };
        },
        async result() {
          return abortMsg;
        },
      };
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Run slow branch",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    const forkArgs = {
      current: { id: "slow-cur", skills: [], messages: [1], reason: "take a while" },
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-cancel-cur", name: "graft_fork", arguments: forkArgs }],
        { stopReason: "toolUse" },
      ),
    });

    const ac = new AbortController();
    const forkPromise = harness.registeredTools.get("graft_fork")!.execute(
      "tc-cancel-cur",
      forkArgs,
      ac.signal,
      undefined,
      harness.makeToolCtx(),
    );

    await branchStarted;
    ac.abort();

    const forkRes = await Promise.race([
      forkPromise,
      new Promise<"timeout">((r) => setTimeout(() => r("timeout"), 1500)),
    ]);
    expect(forkRes).not.toBe("timeout");
    expect(abortedBySignal).toBe(true);
    expect(harness.widgets.get("graft-live")).toBeUndefined();
    expect(harness.widgets.get("graft-branches")).toBeUndefined();
    expect(harness.statuses.get("graft")).toBe("graft: idle");

    // Next turn works cleanly with a valid SQLite workingView
    await harness.emit("agent_settled", { type: "agent_settled", aborted: true });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Follow up after cancel",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });
    const ctxAfterCancel = (await harness.emit("context", {
      type: "context",
      messages: [],
    })) as ContextEventResult;
    const lastText = messageText(ctxAfterCancel.messages![ctxAfterCancel.messages!.length - 1]);
    expect(lastText).toContain("Follow up after cancel");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("toggles /graft off and /graft on via setActiveTools, cancels compaction only when enabled, and lists discovered Pi skills", async () => {
    const cwd = makeTempDir();
    const skillDir = path.join(cwd, "mock-skills");
    const autoDir = path.join(skillDir, "orca-helper");
    fs.mkdirSync(autoDir, { recursive: true });
    const autoSkillFile = path.join(autoDir, "SKILL.md");
    fs.writeFileSync(
      autoSkillFile,
      `---
name: orca-helper
description: Manage Orca worktrees and terminals.
allowed-tools: Bash Read
---

Use \`orca worktree ls\`.
`,
    );

    mockHostState.loadSkillsImpl = () => ({
      skills: [
        {
          name: "orca-helper",
          description: "Manage Orca worktrees and terminals.",
          filePath: autoSkillFile,
          baseDir: autoDir,
          disableModelInvocation: false,
          sourceInfo: { path: autoSkillFile, source: "local", scope: "user", origin: "top-level" },
        },
      ],
      diagnostics: [],
    });

    const harness = createMockHarness(
      cwd,
      (model) => {
        const msg = makeAssistantMsg(model, [{ type: "text", text: "ok" }]);
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      },
      {},
      { activeTools: ["read", "bash"] },
    );

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    expect(harness.getActiveTools()).toEqual(
      expect.arrayContaining(["read", "bash", "graft_fork", "graft_stop", "graft_search"]),
    );

    // Compaction cancelled while enabled
    expect(await harness.emit("session_before_compact", { type: "session_before_compact" })).toEqual({
      cancel: true,
    });

    // /graft skills lists discovered Pi skills
    const beforeSkills = harness.sentMessages.length;
    await harness.commands.get("graft")!.handler("skills", harness.ctx);
    expect(String(harness.sentMessages[beforeSkills].content)).toContain("`orca-helper`");

    // /graft off removes fork, stop, search from active tools & passes context/compaction through
    await harness.commands.get("graft")!.handler("off", harness.ctx);
    expect(harness.statuses.get("graft")).toBe("graft: off");
    expect(harness.getActiveTools()).toEqual(["read", "bash"]);
    expect(
      await harness.emit("context", {
        type: "context",
        messages: [{ role: "user", content: "hi", timestamp: 1 }],
      }),
    ).toBeUndefined();
    expect(await harness.emit("session_before_compact", { type: "session_before_compact" })).toBeUndefined();

    // /graft on restores graft_fork, graft_stop, graft_search
    await harness.commands.get("graft")!.handler("on", harness.ctx);
    expect(harness.statuses.get("graft")).toBe("graft: idle");
    expect(harness.getActiveTools()).toEqual(
      expect.arrayContaining(["read", "bash", "graft_fork", "graft_stop", "graft_search"]),
    );

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("steers an active current branch mid-tool batch, skips remaining tools, shows live steer UI, and merges steer + reply into valid main SQLite view", async () => {
    const cwd = makeTempDir();
    const dbFile = path.join(cwd, "steer-mid-tool.db");
    const partialUpdates: string[] = [];
    const executedTools: string[] = [];
    const capturedBranchContexts: Context[] = [];

    let resolveToolAStarted!: () => void;
    const toolAStarted = new Promise<void>((r) => {
      resolveToolAStarted = r;
    });
    let releaseToolA!: () => void;
    const toolAGate = new Promise<void>((r) => {
      releaseToolA = r;
    });

    let branchStep = 0;
    const harness = createMockHarness(
      cwd,
      (model, ctx) => {
        branchStep += 1;
        capturedBranchContexts.push(ctx);
        if (branchStep === 1) {
          const msg = makeAssistantMsg(
            model,
            [
              { type: "toolCall", id: "b-tool-a", name: "tool_a", arguments: { query: "first" } },
              { type: "toolCall", id: "b-tool-b", name: "tool_b", arguments: { query: "second" } },
            ],
            { stopReason: "toolUse" },
          );
          return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
        }
        const msg = makeAssistantMsg(
          model,
          [{ type: "text", text: "Pivoted to staff/admin per your steer." }],
          { stopReason: "stop" },
        );
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      },
      { "graft-db": dbFile },
    );

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Audit user permissions",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });

    const forkArgs = {
      current: {
        id: "audit-perms",
        skills: [],
        messages: [1],
        reason: "audit user permissions",
        wake: false,
      },
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-fork-steer-1", name: "graft_fork", arguments: forkArgs }],
        { stopReason: "toolUse" },
      ),
    });

    const forkPromise = harness.registeredTools.get("graft_fork")!.execute(
      "tc-fork-steer-1",
      forkArgs,
      undefined,
      (partial) => partialUpdates.push(messageText(partial)),
      harness.makeToolCtx([
        makeMockAgentTool("tool_a", async () => {
          executedTools.push("tool_a");
          resolveToolAStarted();
          await toolAGate;
          return "tool_a_result_ok";
        }),
        makeMockAgentTool("tool_b", async () => {
          executedTools.push("tool_b");
          return "tool_b_should_not_run";
        }),
      ]),
    );

    await toolAStarted;

    // Emit interactive steer while tool_a is running
    const steerRes = await harness.emit("input", {
      type: "input",
      text: "pivot to staff/admin",
      source: "interactive",
      streamingBehavior: "steer",
    });
    expect(steerRes).toEqual({ action: "handled" });
    expect(harness.notifications).toContainEqual({
      message: "Steered branch audit-perms",
      type: "info",
    });
    expect(partialUpdates.some((u) => u.includes("↳ steer: pivot to staff/admin"))).toBe(true);

    releaseToolA();
    const forkRes = await forkPromise;
    expect(forkRes.isError).toBe(false);
    expect(forkRes.terminate).toBe(true);
    expect(messageText(forkRes)).toContain("Pivoted to staff/admin per your steer.");

    // tool_a completed, tool_b was skipped
    expect(executedTools).toEqual(["tool_a"]);
    expect(branchStep).toBe(2);

    // Next LLM call inside the current branch saw tool_a ok, tool_b skipped, AND user steer message
    const step2Msgs = capturedBranchContexts[1].messages;
    const toolBResult = step2Msgs.find(
      (m) => m.role === "toolResult" && m.toolCallId === "b-tool-b",
    );
    expect(toolBResult).toBeDefined();
    expect(toolBResult && toolBResult.role === "toolResult" && toolBResult.isError).toBe(true);
    expect(messageText(toolBResult)).toBe(SKIPPED_STEERED.text);
    const lastBranchMsg = step2Msgs[step2Msgs.length - 1];
    expect(lastBranchMsg.role).toBe("user");
    expect(messageText(lastBranchMsg)).toBe("pivot to staff/admin");

    // Verify main's SQLite workingView has BOTH steer & steered reply pointer-joined and validates cleanly
    const ctxAfter = (await harness.emit("context", {
      type: "context",
      messages: [],
    })) as ContextEventResult;
    const serializedMain = JSON.stringify(ctxAfter.messages);
    expect(serializedMain).toContain("pivot to staff/admin");
    expect(serializedMain).toContain("Pivoted to staff/admin per your steer.");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    const verifyStore = new Store(dbFile);
    try {
      const rootTl = verifyStore.session("pi-sess-test")!.root_timeline;
      const view = verifyStore.workingView(rootTl);
      expect(validate(view, rootTl)).toEqual([]);
      const texts = view.filter((r) => r.kind === "text").map((r) => `${r.role}:${r.content}`);
      expect(texts).toContain("user:pivot to staff/admin");
      expect(texts).toContain("assistant:Pivoted to staff/admin per your steer.");
    } finally {
      verifyStore.close();
    }
  });

  it("keeps a current branch in the loop when steered during its final plain reply or graft_merge call", async () => {
    for (const mode of ["plain_reply", "graft_merge"] as const) {
      const cwd = makeTempDir();
      const dbFile = path.join(cwd, `steer-${mode}.db`);
      const capturedBranchContexts: Context[] = [];

      let resolveCall1Started!: () => void;
      const call1Started = new Promise<void>((r) => {
        resolveCall1Started = r;
      });
      let releaseCall1!: () => void;
      const call1Gate = new Promise<void>((r) => {
        releaseCall1 = r;
      });

      let branchStep = 0;
      const harness = createMockHarness(
        cwd,
        (model, ctx) => {
          branchStep += 1;
          capturedBranchContexts.push(ctx);
          if (branchStep === 1) {
            const msg =
              mode === "plain_reply"
                ? makeAssistantMsg(model, [{ type: "text", text: "Initial reply before steer." }], {
                    stopReason: "stop",
                  })
                : makeAssistantMsg(
                    model,
                    [
                      {
                        type: "toolCall",
                        id: "b-merge-1",
                        name: "graft_merge",
                        arguments: { reason: "done" },
                      },
                    ],
                    { stopReason: "toolUse" },
                  );
            return {
              async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
                yield { type: "start", partial: msg };
                resolveCall1Started();
                await call1Gate;
                yield {
                  type: "done",
                  reason: mode === "plain_reply" ? "stop" : "toolUse",
                  message: msg,
                };
              },
              async result() {
                return msg;
              },
            };
          }
          const msg = makeAssistantMsg(
            model,
            [{ type: "text", text: `Handled late steer in ${mode}.` }],
            { stopReason: "stop" },
          );
          return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
        },
        { "graft-db": dbFile },
      );

      graftExtension(harness.pi);
      await harness.emit("session_start", { type: "session_start", reason: "startup" });
      await harness.emit("before_agent_start", {
        type: "before_agent_start",
        messageType: "user",
        prompt: "Check billing config",
        systemPrompt: "You are Pi.",
        systemPromptOptions: makePromptOptions(cwd),
      });

      const forkArgs = {
        current: {
          id: `late-${mode.replace("_", "-")}`,
          skills: [],
          messages: [1],
          reason: "check billing",
        },
      };
      await harness.emit("message_end", {
        type: "message_end",
        message: makeAssistantMsg(
          harness.model,
          [{ type: "toolCall", id: `tc-fork-${mode}`, name: "graft_fork", arguments: forkArgs }],
          { stopReason: "toolUse" },
        ),
      });

      const forkPromise = harness.registeredTools.get("graft_fork")!.execute(
        `tc-fork-${mode}`,
        forkArgs,
        undefined,
        undefined,
        harness.makeToolCtx(),
      );

      await call1Started;
      const steerRes = await harness.emit("input", {
        type: "input",
        text: "also verify EU VAT rules",
        source: "interactive",
        streamingBehavior: "steer",
      });
      expect(steerRes).toEqual({ action: "handled" });
      releaseCall1();

      const forkRes = await forkPromise;
      expect(forkRes.isError).toBe(false);
      expect(branchStep).toBe(2);
      expect(messageText(forkRes)).toContain(`Handled late steer in ${mode}.`);

      const step2Msgs = capturedBranchContexts[1].messages;
      expect(step2Msgs[step2Msgs.length - 1].role).toBe("user");
      expect(messageText(step2Msgs[step2Msgs.length - 1])).toBe("also verify EU VAT rules");
      if (mode === "graft_merge") {
        const mergeRes = step2Msgs.find(
          (m) => m.role === "toolResult" && m.toolCallId === "b-merge-1",
        );
        expect(mergeRes).toBeDefined();
        expect(messageText(mergeRes)).toBe(SKIPPED_STEERED.text);
      }

      await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

      const verifyStore = new Store(dbFile);
      try {
        const rootTl = verifyStore.session("pi-sess-test")!.root_timeline;
        const view = verifyStore.workingView(rootTl);
        expect(validate(view, rootTl)).toEqual([]);
        const texts = view.filter((r) => r.kind === "text").map((r) => `${r.role}:${r.content}`);
        expect(texts).toContain("user:also verify EU VAT rules");
        expect(texts).toContain(`assistant:Handled late steer in ${mode}.`);
      } finally {
        verifyStore.close();
      }
    }
  });

  it("passes non-steer and main-level inputs through unchanged and syncs main user steers via message_end without duplicating initial prompt", async () => {
    const cwd = makeTempDir();
    const dbFile = path.join(cwd, "steer-passthrough.db");

    let resolveBranchStarted!: () => void;
    const branchStarted = new Promise<void>((r) => {
      resolveBranchStarted = r;
    });
    let releaseBranch!: () => void;
    const branchGate = new Promise<void>((r) => {
      releaseBranch = r;
    });

    const harness = createMockHarness(
      cwd,
      (model) => {
        const msg = makeAssistantMsg(model, [{ type: "text", text: "Branch done." }]);
        return {
          async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
            yield { type: "start", partial: msg };
            resolveBranchStarted();
            await branchGate;
            yield { type: "done", reason: "stop", message: msg };
          },
          async result() {
            return msg;
          },
        };
      },
      { "graft-db": dbFile },
    );

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // No active current branch: idle, followUp, and main-level steer ALL pass through
    expect(
      await harness.emit("input", {
        type: "input",
        text: "normal prompt",
        source: "interactive",
      }),
    ).toEqual({ action: "continue" });
    expect(
      await harness.emit("input", {
        type: "input",
        text: "queued follow-up",
        source: "interactive",
        streamingBehavior: "followUp",
      }),
    ).toEqual({ action: "continue" });
    expect(
      await harness.emit("input", {
        type: "input",
        text: "steer main during bash",
        source: "interactive",
        streamingBehavior: "steer",
      }),
    ).toEqual({ action: "continue" });

    // Main turn starts via before_agent_start, then emits user message_end (must NOT duplicate!)
    await harness.emit("before_agent_start", {
      type: "before_agent_start",
      messageType: "user",
      prompt: "Run tests on main",
      systemPrompt: "You are Pi.",
      systemPromptOptions: makePromptOptions(cwd),
    });
    await harness.emit("message_end", {
      type: "message_end",
      message: {
        role: "user",
        content: [{ type: "text", text: "Run tests on main" }],
        timestamp: 1,
      },
    });
    // Main runs bash tool, then receives a main-level steering user message via message_end
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-bash-1", name: "bash", arguments: { command: "npm test" } }],
        { stopReason: "toolUse" },
      ),
    });
    await harness.emit("message_end", {
      type: "message_end",
      message: {
        role: "toolResult",
        toolCallId: "tc-bash-1",
        toolName: "bash",
        content: [{ type: "text", text: "ok" }],
        isError: false,
        timestamp: 2,
      },
    });
    await harness.emit("message_end", {
      type: "message_end",
      message: {
        role: "user",
        content: "Focus only on failing unit tests",
        timestamp: 3,
      },
    });

    const ctxAfterMainSteer = (await harness.emit("context", {
      type: "context",
      messages: [],
    })) as ContextEventResult;
    const userTexts = (ctxAfterMainSteer.messages ?? [])
      .filter((m: any) => m.role === "user")
      .map((m: any) => messageText(m));
    expect(userTexts.filter((t) => t.includes("Run tests on main"))).toHaveLength(1);
    expect(userTexts.filter((t) => t.includes("Focus only on failing unit tests"))).toHaveLength(1);

    // While a current branch IS active, followUp, extension-sourced steer, and blank steer still pass through!
    const forkArgs = {
      current: { id: "cur-pass", skills: [], messages: [1], reason: "work" },
    };
    await harness.emit("message_end", {
      type: "message_end",
      message: makeAssistantMsg(
        harness.model,
        [{ type: "toolCall", id: "tc-fork-pass", name: "graft_fork", arguments: forkArgs }],
        { stopReason: "toolUse" },
      ),
    });
    const forkPromise = harness.registeredTools.get("graft_fork")!.execute(
      "tc-fork-pass",
      forkArgs,
      undefined,
      undefined,
      harness.makeToolCtx(),
    );
    await branchStarted;

    expect(
      await harness.emit("input", {
        type: "input",
        text: "after branch finishes",
        source: "interactive",
        streamingBehavior: "followUp",
      }),
    ).toEqual({ action: "continue" });
    expect(
      await harness.emit("input", {
        type: "input",
        text: "extension automated steer",
        source: "extension",
        streamingBehavior: "steer",
      }),
    ).toEqual({ action: "continue" });
    expect(
      await harness.emit("input", {
        type: "input",
        text: "   ",
        source: "interactive",
        streamingBehavior: "steer",
      }),
    ).toEqual({ action: "continue" });

    releaseBranch();
    await forkPromise;

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });

    const verifyStore = new Store(dbFile);
    try {
      const rootTl = verifyStore.session("pi-sess-test")!.root_timeline;
      const view = verifyStore.workingView(rootTl);
      expect(validate(view, rootTl)).toEqual([]);
      const rootUserTexts = view
        .filter((r) => r.role === "user" && r.kind === "text")
        .map((r) => r.content);
      expect(rootUserTexts).toEqual(["Run tests on main", "Focus only on failing unit tests"]);
    } finally {
      verifyStore.close();
    }
  });

  it("parses --graft-min-branch-skills values cleanly", () => {
    expect(parseMinBranchSkills(undefined)).toBe(2);
    expect(parseMinBranchSkills("none")).toBeNull();
    expect(parseMinBranchSkills("0")).toBeNull();
    expect(parseMinBranchSkills("3")).toBe(3);
  });
});
