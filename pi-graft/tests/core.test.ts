import { describe, expect, it } from "vitest";
import {
  COMPLETED,
  ContentTypeNotSupported,
  InvalidParams,
  ListTasksRequest,
  Message,
  Part,
  PushNotificationNotSupported,
  ROLE_AGENT,
  ROLE_USER,
  SendMessageRequest,
  StreamResponse,
  Task,
  TaskStatus,
  UnsupportedOperation,
  WORKING,
} from "../src/a2a.js";
import { effortFor, modelFor, settings, siteFor } from "../src/callsites.js";
import { sanitizeAttributes, withSpan, withSpanSync } from "../src/telemetry.js";
import {
  CallToolResult,
  GraftTool,
  byName,
  createToolContext,
  invokeTool,
} from "../src/tools.js";

describe("tools", () => {
  it("validates tool names, reserved names, schemas, and invokes 1-arg and 2-arg functions", () => {
    expect(
      () =>
        new GraftTool({
          name: "graft_fork",
          inputSchema: { type: "object" },
          fn: () => "x",
        }),
    ).toThrow(/graft's own/);

    // Bare third-party tool names (like "search" or "fork") are NOT reserved and never collide.
    const thirdPartySearch = new GraftTool({
      name: "search",
      description: "Third-party bare search tool",
      inputSchema: { type: "object" },
      fn: () => "external",
    });
    expect(thirdPartySearch.name).toBe("search");

    expect(
      () =>
        new GraftTool({
          name: "bad name!",
          inputSchema: { type: "object" },
          fn: () => "x",
        }),
    ).toThrow(/not an MCP tool name/);

    const t1 = new GraftTool({
      name: "echo",
      description: "Echo input",
      inputSchema: { type: "object", properties: { msg: { type: "string" } } },
      fn: (args) => String(args.msg),
    });
    const t2 = new GraftTool({
      name: "ctx_tool",
      inputSchema: { type: "object" },
      fn: (args, call) => `${call.branch}:${String(args.x)}`,
    });

    const map = byName([t1, t2]);
    expect(Object.keys(map)).toEqual(["echo", "ctx_tool"]);
    expect(() => byName([t1, t1])).toThrow(/two tools are named/);

    const ctx = createToolContext({ branch: "c1", branchName: "site", toolUseId: "tu1" });
    expect(invokeTool(t1.fn, { msg: "hi" }, ctx)).toBe("hi");
    expect(invokeTool(t2.fn, { x: 42 }, ctx)).toBe("c1:42");

    const r1 = CallToolResult.fromValue("hello")!;
    expect(r1.text()).toBe("hello");
    const r2 = CallToolResult.fromValue({ structuredContent: { ok: true }, isError: false })!;
    expect(r2.text()).toBe('{"ok":true}');
    expect(CallToolResult.fromValue({ unknownKey: 1 })).toBeNull();
  });
});

describe("callsites", () => {
  it("maps tags and message shapes to call sites and resolves env overrides", () => {
    expect(siteFor("original:compaction")).toBe("compaction");
    expect(
      siteFor("original", [{ role: "user", content: [{ type: "text", text: "hi" }] }]),
    ).toBe("branch_call");
    expect(
      siteFor("original", [
        { role: "user", content: [{ type: "tool_result", tool_use_id: "u1" }] },
      ]),
    ).toBe("original");
    expect(siteFor("branch:c1")).toBe("branch");
    expect(siteFor("parent")).toBe("subagent_parent");
    expect(siteFor("subagent")).toBe("subagent");
    expect(siteFor("unknown")).toBeNull();

    const prevOrig = process.env.GRAFT_EFFORT_ORIGINAL;
    const prevModel = process.env.GRAFT_MODEL_BRANCH;
    try {
      process.env.GRAFT_EFFORT_ORIGINAL = "high";
      process.env.GRAFT_MODEL_BRANCH = "claude-sonnet";
      expect(effortFor("branch_call")).toBe("high"); // falls back to original
      expect(modelFor("branch")).toBe("claude-sonnet");
      expect(settings("branch:c1")).toEqual({
        site: "branch",
        effort: process.env.GRAFT_REASONING_EFFORT || "low",
        model: "claude-sonnet",
      });
    } finally {
      if (prevOrig === undefined) delete process.env.GRAFT_EFFORT_ORIGINAL;
      else process.env.GRAFT_EFFORT_ORIGINAL = prevOrig;
      if (prevModel === undefined) delete process.env.GRAFT_MODEL_BRANCH;
      else process.env.GRAFT_MODEL_BRANCH = prevModel;
    }
  });
});

describe("a2a", () => {
  it("round-trips valid ProtoJSON objects and enforces bounds and reserved metadata", () => {
    const req = SendMessageRequest.fromDict({
      message: {
        messageId: "m1",
        role: ROLE_USER,
        parts: [{ text: "hello" }],
      },
      configuration: { historyLength: "10", returnImmediately: true },
    });
    expect(req.message.text).toBe("hello");
    expect(req.configuration.historyLength).toBe(10);
    expect(req.toDict()).toMatchObject({
      message: { messageId: "m1", role: ROLE_USER, parts: [{ text: "hello" }] },
      configuration: { historyLength: 10, returnImmediately: true },
    });

    expect(() =>
      SendMessageRequest.fromDict({
        message: { messageId: "m1", role: ROLE_AGENT, parts: [{ text: "hi" }] },
      }),
    ).toThrow(InvalidParams);

    expect(() =>
      SendMessageRequest.fromDict({
        message: {
          messageId: "m1",
          role: ROLE_USER,
          parts: [{ text: "hi" }],
          metadata: { graft: {} },
        },
      }),
    ).toThrow(InvalidParams);

    expect(() => Part.fromDict({ raw: "abc" })).toThrow(ContentTypeNotSupported);
    expect(() =>
      SendMessageRequest.fromDict({
        message: { messageId: "m1", role: ROLE_USER, parts: [{ text: "hi" }] },
        configuration: { taskPushNotificationConfig: {} },
      }),
    ).toThrow(PushNotificationNotSupported);
    expect(() => ListTasksRequest.fromDict({ statusTimestampAfter: "2026-01-01" })).toThrow(
      UnsupportedOperation,
    );

    const task = new Task({
      id: "t1",
      contextId: "c1",
      status: new TaskStatus({ state: WORKING }),
      history: [new Message({ messageId: "m1", role: ROLE_USER, parts: [new Part({ text: "hi" })] })],
    });
    const ev = StreamResponse.fromDict(new StreamResponse({ task }).toDict());
    expect(ev.task?.id).toBe("t1");
    expect(COMPLETED).toBe("TASK_STATE_COMPLETED");
  });
});

describe("telemetry", () => {
  it("sanitizes attributes strictly to bounded low-cardinality allowlist", async () => {
    const clean = sanitizeAttributes({
      "graft.timeline_kind": "detached",
      "graft.outcome": "ok",
      session_id: "sess-12345",
      branch_id: "c99",
      prompt: "secret user prompt",
      "graft.join_reason": "not-a-valid-enum",
    } as Record<string, unknown>);
    expect(clean).toEqual({
      "graft.timeline_kind": "detached",
      "graft.outcome": "ok",
    });

    expect(withSpanSync("graft.test.sync", { "graft.outcome": "ok" }, () => 123)).toBe(123);
    expect(await withSpan("graft.test.async", { "graft.tool_kind": "fork" }, async () => "ok")).toBe(
      "ok",
    );
  });
});
