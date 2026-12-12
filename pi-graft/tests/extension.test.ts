import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  AssistantMessage,
  AssistantMessageEvent,
  Context,
  Model,
  ModelsSimpleStreamOptions,
} from "@earendil-works/pi-ai";
import type {
  ExtensionAPI,
  ExtensionCommandContext,
  ExtensionContext,
  InputEvent,
  InputEventResult,
  MessageRenderer,
  TerminalInputHandler,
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
    constructor(text: string) {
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

vi.mock("@earendil-works/pi-coding-agent", () => {
  const makeTool = (name: string, fn?: (args: Record<string, unknown>, signal?: AbortSignal) => Promise<string>) => ({
    name,
    label: name,
    description: `Mock ${name} tool`,
    parameters: { type: "object", properties: { path: { type: "string" }, command: { type: "string" } } },
    execute: async (_id: string, params: Record<string, unknown>, signal?: AbortSignal) => {
      const text = fn ? await fn(params, signal) : `${name}:${JSON.stringify(params)}`;
      return { content: [{ type: "text", text }], details: undefined };
    },
  });
  return {
    getAgentDir: () => mockHostState.agentDir,
    loadSkills: (opts: any) => (mockHostState.loadSkillsImpl as any)(opts),
    createReadTool: () => makeTool("read"),
    createGrepTool: () => makeTool("grep"),
    createFindTool: () => makeTool("find"),
    createLsTool: () => makeTool("ls"),
    createEditTool: () => makeTool("edit"),
    createWriteTool: () => makeTool("write"),
    createBashTool: () =>
      makeTool("bash", async (params, signal) => {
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

import graftExtension, { parseMinBranchSkills } from "../src/extension.js";
import { LONE_DETACHED } from "../src/harness.js";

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
      { type: "thinking", thinking: "plan ", signature: "sig-1" },
      { type: "text", text: "Hello Pi!" },
      { type: "tool_use", id: "tc-1", name: "read", input: { path: "README.md" } },
    ].map((b) => (b.type === "thinking" ? { ...b, thinking: "plan step" } : b)));

    expect(provider.usage.calls).toBe(1);
    expect(provider.usage.uncached).toBe(120);
    expect(provider.usage.cached).toBe(80);
    expect(provider.usage.cacheWrite).toBe(20);
    expect(provider.usage.input).toBe(220);
    expect(provider.usage.output).toBe(30);

    // Assistant-first neutral view (e.g. reason-only branch seed) prepends wire-only "." user turn
    const assistantFirstCtx = toPiContext(
      "sys",
      [{ role: "assistant", content: [{ type: "tool_use", id: "f1", name: "fork", input: {} }] }],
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

describe("graftExtension (Option B Pi extension)", () => {
  function createMockHarness(
    cwd: string,
    streamHandler: (model: Model, ctx: Context, opts?: ModelsSimpleStreamOptions) => any,
    initialFlags: Record<string, boolean | string> = {},
    hostOptions: {
      isProjectTrusted?: boolean;
      systemPrompt?: string;
      activeTools?: string[];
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
    const commands = new Map<string, { description?: string; handler: (args: string, ctx: any) => Promise<void> }>();
    const flags = new Map<string, { type: "boolean" | "string"; default?: boolean | string; description?: string }>();
    const flagValues = new Map<string, boolean | string>(Object.entries(initialFlags));
    const renderers = new Map<string, MessageRenderer<any>>();
    const sentMessages: Array<{ customType: string; content: unknown; display: boolean; details?: unknown }> = [];
    const notifications: Array<{ message: string; type?: string }> = [];
    const statuses = new Map<string, string | undefined>();
    const widgets = new Map<string, string[] | undefined>();
    const terminalListeners = new Set<TerminalInputHandler>();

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
      sendMessage: (msg) => {
        sentMessages.push({
          customType: msg.customType,
          content: msg.content,
          display: msg.display,
          details: msg.details,
        });
      },
      sendUserMessage: () => {},
      appendEntry: () => {},
      getActiveTools: () =>
        hostOptions.activeTools ?? ["read", "bash", "edit", "write", "grep", "find", "ls"],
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
      getSystemPrompt: () =>
        hostOptions.systemPrompt ?? "You are Pi, an expert coding assistant.",
      waitForIdle: async () => {},
      sessionManager: {
        getCwd: () => cwd,
        getSessionDir: () => cwd,
        getSessionId: () => "pi-sess-test",
        getSessionFile: () => undefined,
        getSessionName: () => "test",
      },
      modelRegistry: {
        getAll: () => [model],
        getAvailable: () => [model],
        find: (_p: string, id: string) => (id === model.id ? model : undefined),
        hasConfiguredAuth: () => true,
        streamSimple: streamHandler,
        complete: async () => makeAssistantMsg(model, []),
      } as any,
      ui: {
        select: async () => undefined,
        confirm: async () => false,
        input: async () => undefined,
        notify: (message, type) => {
          notifications.push({ message, type });
        },
        onTerminalInput: (handler) => {
          terminalListeners.add(handler);
          return () => terminalListeners.delete(handler);
        },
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

    const emit = async (event: string, payload: any): Promise<any> => {
      let last: any;
      for (const h of handlers.get(event) ?? []) {
        last = await h(payload, ctx);
      }
      return last;
    };

    return {
      pi,
      ctx,
      model,
      flags,
      commands,
      renderers,
      sentMessages,
      notifications,
      statuses,
      widgets,
      terminalListeners,
      emit,
    };
  }

  it("registers all CLI flags, commands, renderers, intercepts input, toggles /graft off/on, and cleans up on shutdown", async () => {
    const cwd = makeTempDir();
    const dbFile = path.join(cwd, "custom.db");
    const widgetSnapshots: Array<string[] | undefined> = [];

    const harness = createMockHarness(
      cwd,
      (model) => {
        const msg = makeAssistantMsg(model, [{ type: "text", text: "Reply from Graft!" }]);
        return makeFakeEventStream(
          [
            { type: "start", partial: msg },
            { type: "text_delta", contentIndex: 0, delta: "Reply ", partial: msg },
            { type: "text_delta", contentIndex: 0, delta: "from Graft!", partial: msg },
            { type: "done", reason: "stop", message: msg },
          ],
          msg,
        );
      },
      { "graft-db": dbFile },
    );

    const origSetWidget = harness.ctx.ui.setWidget;
    harness.ctx.ui.setWidget = ((key: string, content: any) => {
      if (key === "graft-live") {
        widgetSnapshots.push(Array.isArray(content) ? [...content] : undefined);
      }
      origSetWidget(key, content);
    }) as any;

    graftExtension(harness.pi);

    // Flags & commands & renderers registered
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
    expect(harness.renderers.has("graft-reply")).toBe(true);
    expect(harness.renderers.has("graft-activity")).toBe(true);
    expect(harness.renderers.has("graft-info")).toBe(true);

    // Start session
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    expect(harness.statuses.get("graft")).toBe("graft: idle");
    expect(fs.existsSync(dbFile)).toBe(true);
    expect(harness.terminalListeners.size).toBe(1);

    // Input interception returns { action: "handled" } and posts reply
    const inputEvt: InputEvent = { type: "input", text: "hello graft", source: "interactive" };
    const res = (await harness.emit("input", inputEvt)) as InputEventResult;
    expect(res).toEqual({ action: "handled" });

    // Saw live widget updates and cleared at end
    expect(widgetSnapshots.some((w) => w && w.join("\n").includes("Reply from Graft!"))).toBe(true);
    expect(harness.widgets.get("graft-live")).toBeUndefined();

    // Posted graft-user and graft-reply
    const reply = harness.sentMessages.find((m) => m.customType === "graft-reply");
    expect(reply?.content).toBe("Reply from Graft!");

    // Slash commands emit formatted info
    for (const [cmd, arg] of [
      ["graft", "status"],
      ["branches", ""],
      ["usage", ""],
      ["sessions", ""],
      ["search", "hello"],
      ["dump", ""],
    ] as const) {
      const before = harness.sentMessages.length;
      await harness.commands.get(cmd)!.handler(arg, harness.ctx);
      expect(harness.sentMessages.length).toBe(before + 1);
      expect(harness.sentMessages[before].customType).toBe("graft-info");
    }

    // Slash command passthrough in input handler
    const slashRes = (await harness.emit("input", {
      type: "input",
      text: "/branches",
      source: "interactive",
    })) as InputEventResult;
    expect(slashRes).toEqual({ action: "continue" });

    // /graft off switches input to passthrough { action: "continue" }
    await harness.commands.get("graft")!.handler("off", harness.ctx);
    expect(harness.statuses.get("graft")).toBe("graft: off");
    const offRes = (await harness.emit("input", {
      type: "input",
      text: "normal pi turn",
      source: "interactive",
    })) as InputEventResult;
    expect(offRes).toEqual({ action: "continue" });

    // /graft on re-enables takeover
    await harness.commands.get("graft")!.handler("on", harness.ctx);
    expect(harness.statuses.get("graft")).toBe("graft: idle");

    // Renderer smoke checks
    const replyComp = harness.renderers.get("graft-reply")!(
      { role: "custom", customType: "graft-reply", content: "**bold**", display: true, timestamp: 0 },
      { expanded: false, outputPad: 0, keyText: () => "", keyHint: () => "ctrl+o to expand" },
      harness.ctx.ui.theme,
    );
    expect(replyComp?.render(80)).toEqual(["**bold**"]);

    const actCollapsed = harness.renderers.get("graft-activity")!(
      {
        role: "custom",
        customType: "graft-activity",
        content: "fork -> exp",
        display: true,
        details: { summary: "fork -> exp", lines: ["fork -> exp", "merge <- exp"] },
        timestamp: 0,
      },
      { expanded: false, outputPad: 0, keyText: () => "", keyHint: () => "ctrl+o to expand" },
      harness.ctx.ui.theme,
    );
    expect(actCollapsed?.render(80)[0]).toContain("fork -> exp");

    // Shutdown cleans up store, agent, status, and terminal input listener
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    expect(harness.terminalListeners.size).toBe(0);
    expect(harness.statuses.get("graft")).toBeUndefined();
  });

  it("handles model_select, thinking_level_select, and Esc cancellation during an active detached task", async () => {
    const cwd = makeTempDir();
    let callCount = 0;

    const harness = createMockHarness(cwd, (model, ctx) => {
      callCount += 1;
      const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      if (toolNames.has("fork")) {
        if (callCount === 1) {
          const msg = makeAssistantMsg(
            model,
            [
              {
                type: "toolCall",
                id: "fork-bg",
                name: "fork",
                arguments: {
                  detached: [
                    {
                      id: "bg-runner",
                      skills: [],
                      messages: [1],
                      reason: "run slow bash",
                    },
                    {
                      id: "bg-runner-2",
                      skills: [],
                      messages: [1],
                      reason: "run slow bash too",
                    },
                  ],
                },
              },
            ],
            { stopReason: "toolUse" },
          );
          return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
        }
        const msg = makeAssistantMsg(model, [{ type: "text", text: "Started bg-runner." }]);
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      }
      // Detached branch runs slow bash
      const msg = makeAssistantMsg(
        model,
        [{ type: "toolCall", id: "bash-1", name: "bash", arguments: { command: "sleep" } }],
        { stopReason: "toolUse" },
      );
      return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // Switch model and thinking level live
    const newModel = makeTestModel("claude-opus-4-6", "anthropic");
    await harness.emit("model_select", {
      type: "model_select",
      model: newModel,
      previousModel: harness.model,
      source: "set",
    });
    await harness.emit("thinking_level_select", {
      type: "thinking_level_select",
      level: "high",
      previousLevel: "low",
    });

    const res = (await harness.emit("input", {
      type: "input",
      text: "run slow command",
      source: "interactive",
    })) as InputEventResult;
    expect(res).toEqual({ action: "handled" });

    // Detached branch is running -> status shows detached and Esc consumes input & cancels task
    const [listener] = [...harness.terminalListeners];
    expect(listener).toBeDefined();
    const consumed = listener("\x1b");
    expect(consumed).toEqual({ consume: true });
    expect(harness.notifications.some((n) => n.message.includes("Cancelling"))).toBe(true);

    // Wait briefly for cancel to propagate cleanly
    await new Promise((r) => setTimeout(r, 100));
    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("parses --graft-min-branch-skills values cleanly", () => {
    expect(parseMinBranchSkills(undefined)).toBe(2);
    expect(parseMinBranchSkills("none")).toBeNull();
    expect(parseMinBranchSkills("0")).toBeNull();
    expect(parseMinBranchSkills("3")).toBe(3);
  });

  it("shows live step progress, streamed thinking, tool activity, (Esc to cancel), and progressive activity flush during multi-step current branch runs", async () => {
    const cwd = makeTempDir();
    const widgetSnapshots: Array<string[] | undefined> = [];

    let resolveStep2Started!: () => void;
    const step2Started = new Promise<void>((r) => {
      resolveStep2Started = r;
    });
    let releaseStep2!: () => void;
    const step2Gate = new Promise<void>((r) => {
      releaseStep2 = r;
    });

    let branchCalls = 0;

    const harness = createMockHarness(cwd, (model, ctx) => {
      const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      if (toolNames.has("fork")) {
        const msg = makeAssistantMsg(
          model,
          [
            {
              type: "toolCall",
              id: "fork-status",
              name: "fork",
              arguments: {
                current: {
                  id: "status-check",
                  skills: [],
                  messages: [1],
                  reason: "inspect repo status",
                  wake: false,
                },
              },
            },
          ],
          { stopReason: "toolUse" },
        );
        return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
      }

      branchCalls += 1;
      if (branchCalls === 1) {
        const msg = makeAssistantMsg(
          model,
          [
            { type: "thinking", thinking: "Inspecting HANDOFF.md to check repo state" },
            { type: "toolCall", id: "read-1", name: "read", arguments: { path: "HANDOFF.md" } },
          ],
          { stopReason: "toolUse" },
        );
        return makeFakeEventStream(
          [
            { type: "start", partial: msg },
            {
              type: "thinking_delta",
              contentIndex: 0,
              delta: "Inspecting HANDOFF.md to check repo state",
              partial: msg,
            },
            {
              type: "toolcall_end",
              contentIndex: 1,
              toolCall: {
                type: "toolCall",
                id: "read-1",
                name: "read",
                arguments: { path: "HANDOFF.md" },
              },
              partial: msg,
            },
            { type: "done", reason: "toolUse", message: msg },
          ],
          msg,
        );
      }

      // Step 2: stream thinking, pause so we can inspect live widget and transcript mid-run, then reply
      const msg = makeAssistantMsg(
        model,
        [
          { type: "thinking", thinking: "Summarizing HANDOFF findings for user" },
          { type: "text", text: "Status check complete." },
        ],
        { stopReason: "stop" },
      );
      return {
        async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
          yield { type: "start", partial: msg };
          yield {
            type: "thinking_delta",
            contentIndex: 0,
            delta: "Summarizing HANDOFF findings for user",
            partial: msg,
          };
          resolveStep2Started();
          await step2Gate;
          yield { type: "text_delta", contentIndex: 1, delta: "Status check complete.", partial: msg };
          yield { type: "done", reason: "stop", message: msg };
        },
        async result() {
          return msg;
        },
      };
    });

    const origSetWidget = harness.ctx.ui.setWidget;
    harness.ctx.ui.setWidget = ((key: string, content: any) => {
      if (key === "graft-live") {
        widgetSnapshots.push(Array.isArray(content) ? [...content] : undefined);
      }
      origSetWidget(key, content);
    }) as any;

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const inputPromise = harness.emit("input", {
      type: "input",
      text: "check workspace status",
      source: "interactive",
    }) as Promise<InputEventResult>;

    try {
      await step2Started;
      // Allow microtasks for widget updates to flush
      await new Promise((r) => setTimeout(r, 15));

      const midRunWidget = harness.widgets.get("graft-live");
      expect(midRunWidget).toBeDefined();
      const midRunText = (midRunWidget ?? []).join("\n");

      // Header must show active task Esc hint AND step progress (step 1 seen earlier, now step 2)
      expect(midRunWidget![0]).toContain("(Esc to cancel)");
      expect(midRunWidget![0]).toContain("status-check");
      expect(midRunWidget![0]).toContain("step 2");
      expect(
        widgetSnapshots.some(
          (w) => w && w[0].includes("status-check") && w[0].includes("step 1"),
        ),
      ).toBe(true);

      // Body must show streamed thinking and completed tool activity instead of frozen `thinking…`
      expect(midRunText).toContain("Summarizing HANDOFF findings for user");
      expect(midRunText).toContain("read HANDOFF.md");
      expect(midRunText).not.toContain("thinking…");

      // Fork and/or completed step 1 tool activity must be flushed mid-run (before turn ends)
      const midRunActivities = harness.sentMessages.filter((m) => m.customType === "graft-activity");
      expect(midRunActivities.length).toBeGreaterThan(0);
      expect(
        midRunActivities.some((m) =>
          JSON.stringify(m.details ?? m.content).includes("read HANDOFF.md"),
        ),
      ).toBe(true);
    } finally {
      releaseStep2();
    }

    const res = await inputPromise;
    expect(res).toEqual({ action: "handled" });
    expect(harness.widgets.get("graft-live")).toBeUndefined();
    expect(
      harness.sentMessages.some(
        (m) => m.customType === "graft-reply" && m.content === "Status check complete.",
      ),
    ).toBe(true);

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("cancels an in-flight foreground turn cleanly when Esc is pressed mid-run", async () => {
    const cwd = makeTempDir();

    let resolveStep2Started!: () => void;
    const step2Started = new Promise<void>((r) => {
      resolveStep2Started = r;
    });
    let releaseFallback!: () => void;
    const fallbackGate = new Promise<void>((r) => {
      releaseFallback = r;
    });
    let abortedBySignal = false;
    let branchCalls = 0;

    const harness = createMockHarness(cwd, (model, ctx, opts) => {
      const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      if (toolNames.has("fork")) {
        const msg = makeAssistantMsg(
          model,
          [
            {
              type: "toolCall",
              id: "fork-cancel-test",
              name: "fork",
              arguments: {
                current: {
                  id: "status-check",
                  skills: [],
                  messages: [1],
                  reason: "long check",
                  wake: false,
                },
              },
            },
          ],
          { stopReason: "toolUse" },
        );
        return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
      }

      branchCalls += 1;
      if (branchCalls === 1) {
        const msg = makeAssistantMsg(
          model,
          [{ type: "toolCall", id: "read-c1", name: "read", arguments: { path: "HANDOFF.md" } }],
          { stopReason: "toolUse" },
        );
        return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
      }

      const msg = makeAssistantMsg(model, [{ type: "text", text: "Should not finish" }]);
      const abortMsg = makeAssistantMsg(model, [], {
        stopReason: "aborted",
        errorMessage: "Aborted",
      });
      return {
        async *[Symbol.asyncIterator](): AsyncGenerator<AssistantMessageEvent> {
          yield { type: "start", partial: msg };
          resolveStep2Started();
          await new Promise<void>((resolve) => {
            if (opts?.signal?.aborted) {
              abortedBySignal = true;
              resolve();
              return;
            }
            const onAbort = () => {
              abortedBySignal = true;
              resolve();
            };
            opts?.signal?.addEventListener("abort", onAbort, { once: true });
            void fallbackGate.then(() => {
              opts?.signal?.removeEventListener("abort", onAbort);
              resolve();
            });
          });
          if (abortedBySignal || opts?.signal?.aborted) {
            yield { type: "error", reason: "aborted", error: abortMsg };
            return;
          }
          yield { type: "done", reason: "stop", message: msg };
        },
        async result() {
          return abortedBySignal ? abortMsg : msg;
        },
      };
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const inputPromise = harness.emit("input", {
      type: "input",
      text: "run long status check",
      source: "interactive",
    }) as Promise<InputEventResult>;

    try {
      await step2Started;
      await new Promise((r) => setTimeout(r, 15));

      const [listener] = [...harness.terminalListeners];
      expect(listener).toBeDefined();
      const consumed = listener("\x1b");
      expect(consumed).toEqual({ consume: true });
      expect(harness.notifications.some((n) => n.message.includes("Cancelling"))).toBe(true);

      // Must settle via Esc cancellation without needing fallbackGate
      const res = await Promise.race([
        inputPromise,
        new Promise<"timeout">((r) => setTimeout(() => r("timeout"), 1500)),
      ]);
      expect(res).toEqual({ action: "handled" });
      expect(abortedBySignal).toBe(true);
      expect(harness.widgets.get("graft-live")).toBeUndefined();
      expect(harness.statuses.get("graft")).toBe("graft: idle");
    } finally {
      releaseFallback();
      await inputPromise;
      await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
    }
  });

  it("preserves Pi's live system prompt & active tools, lists Pi skills in /graft status & /graft skills, and routes /skill:<name> through Graft", async () => {
    const cwd = makeTempDir();
    const skillDir = path.join(cwd, "mock-skills");
    const autoDir = path.join(skillDir, "orca-helper");
    const manualDir = path.join(skillDir, "manual-deploy");
    fs.mkdirSync(autoDir, { recursive: true });
    fs.mkdirSync(manualDir, { recursive: true });

    const autoSkillFile = path.join(autoDir, "SKILL.md");
    fs.writeFileSync(
      autoSkillFile,
      `---
name: orca-helper
description: Manage Orca worktrees and terminals.
allowed-tools: Bash Read
---

Use \`orca worktree ls\` to inspect active worktrees.
`,
    );

    const manualSkillFile = path.join(manualDir, "SKILL.md");
    fs.writeFileSync(
      manualSkillFile,
      `---
name: manual-deploy
description: Manual deployment runbook.
disable-model-invocation: true
---

Follow the signed release checklist step by step.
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
        {
          name: "manual-deploy",
          description: "Manual deployment runbook.",
          filePath: manualSkillFile,
          baseDir: manualDir,
          disableModelInvocation: true,
          sourceInfo: { path: manualSkillFile, source: "local", scope: "user", origin: "top-level" },
        },
      ],
      diagnostics: [],
    });

    const piSystemPrompt =
      "PI BASE SYSTEM PROMPT\n\n# Project Context\nAlways verify tests before finishing.\n\n<available_skills>orca-helper</available_skills>";
    const capturedContexts: Context[] = [];
    const harness = createMockHarness(
      cwd,
      (model, ctx) => {
        capturedContexts.push(ctx);
        const msg = makeAssistantMsg(model, [{ type: "text", text: "Handled inside Graft." }]);
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      },
      {},
      {
        systemPrompt: piSystemPrompt,
        activeTools: ["read", "bash"],
      },
    );

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    // /graft status includes active Pi tools and Pi skill counts (zero synthetic coding skills)
    const beforeStatus = harness.sentMessages.length;
    await harness.commands.get("graft")!.handler("status", harness.ctx);
    const statusText = String(harness.sentMessages[beforeStatus].content);
    expect(statusText).toContain("Tools:** read, bash");
    expect(statusText).toContain("1 Pi skill");
    expect(statusText).toContain("1 manual-only");
    expect(statusText).not.toContain("coding");

    // /graft skills lists Pi catalog and manual-only skills cleanly without Coding skills section
    const beforeSkills = harness.sentMessages.length;
    await harness.commands.get("graft")!.handler("skills", harness.ctx);
    const skillsText = String(harness.sentMessages[beforeSkills].content);
    expect(skillsText).toContain("`orca-helper` (bash, read)");
    expect(skillsText).toContain("`/skill:manual-deploy`");
    expect(skillsText).not.toContain("Coding skills");

    // /skill:orca-helper routes through Graft when enabled, preserving Pi's exact prompt and active tools
    const autoRes = (await harness.emit("input", {
      type: "input",
      text: "/skill:orca-helper list worktrees",
      source: "interactive",
    })) as InputEventResult;
    expect(autoRes).toEqual({ action: "handled" });
    expect(capturedContexts.length).toBeGreaterThanOrEqual(1);
    const firstCtx = capturedContexts[0];
    expect(firstCtx.systemPrompt!.startsWith(piSystemPrompt)).toBe(true);
    expect(firstCtx.systemPrompt).toContain("orca-helper");
    expect(firstCtx.systemPrompt).not.toContain("manual-deploy");
    const mainToolNames = (firstCtx.tools ?? []).map((t) => t.name);
    expect(mainToolNames).toEqual(expect.arrayContaining(["read", "bash", "fork", "stop", "search"]));
    expect(mainToolNames).not.toContain("edit");
    expect(mainToolNames).not.toContain("write");

    const firstUserMsg = firstCtx.messages.find((m) => m.role === "user");
    const firstUserText =
      typeof firstUserMsg?.content === "string"
        ? firstUserMsg.content
        : (firstUserMsg?.content ?? [])
            .filter((b): b is { type: "text"; text: string } => b.type === "text")
            .map((b) => b.text)
            .join("\n");
    expect(firstUserText).toContain("orca-helper");
    expect(firstUserText).toContain("list worktrees");

    // /skill:manual-deploy inlines manual-only instructions and routes through Graft
    const beforeManual = capturedContexts.length;
    const manualRes = (await harness.emit("input", {
      type: "input",
      text: "/skill:manual-deploy staging",
      source: "interactive",
    })) as InputEventResult;
    expect(manualRes).toEqual({ action: "handled" });
    const manualCtx = capturedContexts[beforeManual];
    const lastUserMsg = [...manualCtx.messages].reverse().find((m) => m.role === "user");
    const lastUserText =
      typeof lastUserMsg?.content === "string"
        ? lastUserMsg.content
        : (lastUserMsg?.content ?? [])
            .filter((b): b is { type: "text"; text: string } => b.type === "text")
            .map((b) => b.text)
            .join("\n");
    expect(lastUserText).toContain("Follow the signed release checklist step by step.");
    expect(lastUserText).toContain("staging");

    // Unknown /skill:does-not-exist passes through to Pi
    const unknownRes = (await harness.emit("input", {
      type: "input",
      text: "/skill:does-not-exist hello",
      source: "interactive",
    })) as InputEventResult;
    expect(unknownRes).toEqual({ action: "continue" });

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("allows calling Pi tools directly on main without forcing a fork and formats skills: [] branch widgets cleanly", async () => {
    const cwd = makeTempDir();
    const branchWidgetSnapshots: Array<string[] | undefined> = [];
    const piPrompt = "EXACT PI PROMPT WITH TOOLS";
    let mainStep = 0;

    const harness = createMockHarness(
      cwd,
      (model, ctx) => {
        const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
        expect(ctx.systemPrompt!.startsWith(piPrompt)).toBe(true);
        if (toolNames.has("fork")) {
          mainStep += 1;
          if (mainStep === 1) {
            // Call Pi's read tool directly on main without forking!
            const msg = makeAssistantMsg(
              model,
              [{ type: "toolCall", id: "main-read", name: "read", arguments: { path: "README.md" } }],
              { stopReason: "toolUse" },
            );
            return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
          }
          if (mainStep === 2) {
            // Fork a plain current branch with skills: []
            const msg = makeAssistantMsg(
              model,
              [
                {
                  type: "toolCall",
                  id: "fork-plain",
                  name: "fork",
                  arguments: {
                    current: {
                      id: "plain-check",
                      skills: [],
                      messages: [1],
                      reason: "run bash in isolated branch",
                      wake: false,
                    },
                  },
                },
              ],
              { stopReason: "toolUse" },
            );
            return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
          }
          const msg = makeAssistantMsg(model, []);
          return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
        }

        // Branch gets Pi's active tools directly
        expect(toolNames.has("read")).toBe(true);
        expect(toolNames.has("bash")).toBe(true);
        const msg = makeAssistantMsg(model, [{ type: "text", text: "Done on plain branch." }]);
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      },
      {},
      { systemPrompt: piPrompt, activeTools: ["read", "bash"] },
    );

    const origSetWidget = harness.ctx.ui.setWidget;
    harness.ctx.ui.setWidget = ((key: string, content: any) => {
      if (key === "graft-branches") {
        branchWidgetSnapshots.push(Array.isArray(content) ? [...content] : undefined);
      }
      origSetWidget(key, content);
    }) as any;

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });

    const res = (await harness.emit("input", {
      type: "input",
      text: "check readme then fork",
      source: "interactive",
    })) as InputEventResult;
    expect(res).toEqual({ action: "handled" });

    // Direct tool call on main recorded with `[main]` label
    const activities = harness.sentMessages
      .filter((m) => m.customType === "graft-activity")
      .map((m) => JSON.stringify(m.details ?? m.content))
      .join("\n");
    expect(activities).toContain("[main] read README.md -> ok");
    expect(activities).toContain("fork -> plain-check (current)");
    expect(activities).not.toContain("(current: )");

    // Branch widget formatted as `[current]` rather than `[current: -]`
    const branchWidgetLines = branchWidgetSnapshots
      .filter((w): w is string[] => Array.isArray(w))
      .flat()
      .join("\n");
    expect(branchWidgetLines).toContain("plain-check [current]");
    expect(branchWidgetLines).not.toContain("[current: -]");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });

  it("refuses a lone detached branch on main and starts it as current once main resends it", async () => {
    const cwd = makeTempDir();
    let mainStep = 0;
    const seenResults: string[] = [];
    const entry = { id: "solo", skills: [], messages: [1], reason: "do the one part" };

    const harness = createMockHarness(cwd, (model, ctx) => {
      const toolNames = new Set((ctx.tools ?? []).map((t) => t.name));
      if (toolNames.has("fork")) {
        mainStep += 1;
        for (const m of ctx.messages ?? []) {
          if ((m as any).role === "toolResult") {
            seenResults.push(JSON.stringify((m as any).content));
          }
        }
        const args: Record<string, any> | null = mainStep === 1 ? { detached: [entry] } : mainStep === 2 ? { current: { ...entry, wake: false } } : null;
        if (args !== null) {
          const msg = makeAssistantMsg(
            model,
            [{ type: "toolCall", id: `fork-${mainStep}`, name: "fork", arguments: args }],
            { stopReason: "toolUse" },
          );
          return makeFakeEventStream([{ type: "done", reason: "toolUse", message: msg }], msg);
        }
        const msg = makeAssistantMsg(model, []);
        return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
      }
      const msg = makeAssistantMsg(model, [{ type: "text", text: "Did the one part." }]);
      return makeFakeEventStream([{ type: "done", reason: "stop", message: msg }], msg);
    });

    graftExtension(harness.pi);
    await harness.emit("session_start", { type: "session_start", reason: "startup" });
    const res = (await harness.emit("input", {
      type: "input",
      text: "do one thing",
      source: "interactive",
    })) as InputEventResult;
    expect(res).toEqual({ action: "handled" });

    expect(seenResults.join("\n")).toContain(LONE_DETACHED);
    const activities = harness.sentMessages
      .filter((m) => m.customType === "graft-activity")
      .map((m) => JSON.stringify(m.details ?? m.content))
      .join("\n");
    expect(activities).toContain("fork -> solo (current)");
    expect(activities).not.toContain("fork -> solo (detached");

    await harness.emit("session_shutdown", { type: "session_shutdown", reason: "quit" });
  });
});
