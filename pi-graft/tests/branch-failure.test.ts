import { describe, expect, it } from "vitest";
import * as a2a from "../src/a2a.js";
import { GraftAgent, userMessage } from "../src/agent.js";
import { Store, type NeutralMessage, type Skill } from "../src/db.js";
import {
  FakeProvider,
  PiModelProvider,
  RETRY_DELAYS_MS,
  isTransientModelError,
  modelError,
} from "../src/providers.js";
import { GraftTool, type ToolDefinition } from "../src/tools.js";

function lastText(messages: readonly NeutralMessage[]): string {
  const last = messages[messages.length - 1];
  return (last?.content ?? [])
    .map((b) => (b.type === "text" ? b.text : b.type === "tool_result" ? String(b.content ?? "") : ""))
    .join("\n");
}

function firstUserRow(messages: readonly NeutralMessage[]): number {
  for (const m of messages) {
    for (const b of m.content) {
      const match = m.role === "user" && b.type === "text" ? /^\[#(\d+)\]/.exec(b.text) : null;
      if (match) return Number(match[1]);
    }
  }
  return 1;
}

const isMain = (tools: readonly ToolDefinition[]) => tools.some((t) => t.name === "fork");

const skills: Skill[] = [
  { name: "notes", description: "Read notes", instructions: "Use read_note(key).", tools: ["read_note"] },
];
const tools = [
  new GraftTool({
    name: "read_note",
    description: "Read a named note",
    inputSchema: { type: "object", properties: { key: { type: "string" } }, required: ["key"] },
    fn: (args) => `note ${String(args.key)}`,
  }),
];

const forkReader = (msgs: readonly NeutralMessage[]) => [
  {
    type: "tool_use" as const,
    id: "fork-1",
    name: "fork",
    input: {
      current: { id: "reader", skills: ["notes"], messages: [firstUserRow(msgs)], reason: "read notes", wake: true },
    },
  },
];

async function mergeTextAfter(branch: (step: number) => never | ReturnType<typeof forkReader>, maxSteps: number) {
  let mainStep = 0;
  let branchStep = 0;
  let merged = "";
  const provider = new FakeProvider((_sys, msgs, tlTools) => {
    if (isMain(tlTools)) {
      mainStep += 1;
      if (mainStep === 1) return forkReader(msgs);
      merged = lastText(msgs);
      return [{ type: "text", text: "Main reports back." }];
    }
    branchStep += 1;
    return branch(branchStep);
  });
  const store = new Store(":memory:");
  const agent = new GraftAgent(store, provider, { tools, config: { skills, maxSteps } });
  await agent.start();
  try {
    const resp = await agent.send(userMessage("read the notes"));
    expect(resp.task.status.state).toBe(a2a.COMPLETED);
    return { merged, branchStep };
  } finally {
    await agent.close();
    store.close();
  }
}

describe("a branch that fails says why in its merge result", () => {
  it("names a spent step budget", async () => {
    const { merged, branchStep } = await mergeTextAfter(
      (step) => [{ type: "tool_use", id: `rn-${step}`, name: "read_note", input: { key: `k${step}` } }] as never,
      3,
    );
    expect(branchStep).toBe(3);
    expect(merged).toContain("reader merged after it failed (it used all 3 model steps a turn may take");
  });

  it("quotes the error its run raised", async () => {
    const { merged } = await mergeTextAfter(() => {
      throw new Error("400 Bad Request: thinking signature invalid");
    }, 5);
    expect(merged).toContain("reader merged after it failed (its run raised:");
    expect(merged).toContain("thinking signature invalid");
  });
});

describe("transient model errors are retried", () => {
  it("retries only unstreamed rate limits, overloads, timeouts and network faults", () => {
    expect(isTransientModelError(modelError("429 Too Many Requests", false))).toBe(true);
    expect(isTransientModelError(modelError("503 Service Unavailable: overloaded", false))).toBe(true);
    expect(isTransientModelError(modelError("fetch failed", false))).toBe(true);
    expect(isTransientModelError(modelError("429 Too Many Requests", true))).toBe(false);
    expect(isTransientModelError(modelError("400 prompt is too long: context window exceeded", false))).toBe(false);
    expect(isTransientModelError(modelError("400 Bad Request: invalid schema", false))).toBe(false);
    expect(isTransientModelError(new Error("429 Too Many Requests"))).toBe(false);
    const abort = modelError("timeout", false);
    abort.name = "AbortError";
    expect(isTransientModelError(abort)).toBe(false);
  });

  it("calls the model again after a transient error and returns its answer", async () => {
    expect(RETRY_DELAYS_MS.length).toBe(3);
    let calls = 0;
    const model = { provider: "fake", id: "m", api: "fake", reasoning: false } as never;
    const registry = {
      find: () => model,
      getAvailable: () => [model],
      getAll: () => [model],
      streamSimple: () => {
        calls += 1;
        const failing = calls === 1;
        return (async function* () {
          if (failing) {
            yield { type: "error", reason: "error", error: { errorMessage: "529 overloaded" } };
            return;
          }
          yield { type: "text_delta", delta: "ok" };
          yield {
            type: "done",
            message: { role: "assistant", content: [{ type: "text", text: "ok" }], stopReason: "stop" },
          };
        })();
      },
    };
    const provider = new PiModelProvider({ modelRegistry: registry as never, model });
    const delays = [...RETRY_DELAYS_MS];
    (RETRY_DELAYS_MS as number[]).splice(0, delays.length, 1, 1, 1);
    try {
      const resp = await provider.call("sys", [{ role: "user", content: [{ type: "text", text: "hi" }] }], []);
      expect(calls).toBe(2);
      expect(resp.blocks).toEqual([{ type: "text", text: "ok" }]);
    } finally {
      (RETRY_DELAYS_MS as number[]).splice(0, 3, ...delays);
    }
  });
});
