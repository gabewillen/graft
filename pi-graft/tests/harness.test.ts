import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import * as a2a from "../src/a2a.js";
import { GraftAgent, userMessage } from "../src/agent.js";
import { Store, validate, type ContentBlock, type NeutralMessage, type Skill } from "../src/db.js";
import { NOT_RUN_BESIDE_BRANCH, SKIPPED_STEERED, type BranchLifecycleEvent } from "../src/harness.js";
import { FakeProvider } from "../src/providers.js";
import { GraftTool, type ToolDefinition } from "../src/tools.js";

const cleanupDirs: string[] = [];

function makeTempDb(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-graft-harness-"));
  cleanupDirs.push(dir);
  return path.join(dir, "sessions.db");
}

afterEach(() => {
  while (cleanupDirs.length > 0) {
    const dir = cleanupDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function lastMessageText(messages: readonly NeutralMessage[]): string {
  const last = messages[messages.length - 1];
  if (!last) return "";
  return last.content
    .map((b) => {
      if (b.type === "text") return b.text;
      if (b.type === "tool_result") return String(b.content ?? "");
      return "";
    })
    .join("\n");
}

function firstUserRowId(messages: readonly NeutralMessage[]): number {
  for (const m of messages) {
    if (m.role !== "user") continue;
    for (const b of m.content) {
      if (b.type === "text") {
        const match = /^\[#(\d+)\]/.exec(b.text);
        if (match) return Number(match[1]);
      }
    }
  }
  return 1;
}

function toolNames(tools: readonly ToolDefinition[]): Set<string> {
  return new Set(tools.map((t) => t.name));
}

function makeTestSkills(): { skills: Skill[]; tools: GraftTool[]; log: string[] } {
  const log: string[] = [];
  const tools = [
    new GraftTool({
      name: "read_note",
      description: "Read a named note",
      inputSchema: { type: "object", properties: { key: { type: "string" } }, required: ["key"] },
      fn: (args, call) => {
        log.push(`${call.branchName ?? call.branch}:read_note:${String(args.key)}`);
        return `SECRET_TOKEN_${String(args.key).toUpperCase()}_8492`;
      },
    }),
    new GraftTool({
      name: "slow_job",
      description: "Wait briefly and return a result",
      inputSchema: { type: "object", properties: { tag: { type: "string" }, ms: { type: "integer" } }, required: ["tag"] },
      fn: async (args, call) => {
        const ms = typeof args.ms === "number" ? args.ms : 40;
        log.push(`${call.branchName ?? call.branch}:slow_start:${String(args.tag)}`);
        await new Promise<void>((resolve, reject) => {
          const timer = setTimeout(resolve, ms);
          if (call.signal) {
            if (call.signal.aborted) {
              clearTimeout(timer);
              reject(new Error("Aborted"));
              return;
            }
            call.signal.addEventListener(
              "abort",
              () => {
                clearTimeout(timer);
                reject(new Error("Aborted"));
              },
              { once: true },
            );
          }
        });
        log.push(`${call.branchName ?? call.branch}:slow_done:${String(args.tag)}`);
        return `completed:${String(args.tag)}`;
      },
    }),
  ];
  const skills: Skill[] = [
    {
      name: "notes",
      description: "Read notes using read_note",
      instructions: "Use read_note(key) to inspect notes.",
      tools: ["read_note"],
    },
    {
      name: "worker",
      description: "Run slow jobs using slow_job",
      instructions: "Use slow_job(tag, ms) to run background jobs.",
      tools: ["slow_job"],
    },
  ];
  return { skills, tools, log };
}

describe("GraftAgent end-to-end harness", () => {
  it("handles a simple main reply without forking", async () => {
    const store = new Store(":memory:");
    const { skills, tools } = makeTestSkills();
    const deltas: string[] = [];
    const provider = new FakeProvider(async (_sys, _msgs, _tools) => [
      { type: "text", text: "Hello directly from main." },
    ]);

    const agent = new GraftAgent(store, provider, {
      tools,
      config: {
        skills,
        onTextDelta: (ev) => deltas.push(ev.delta),
      },
    });
    await agent.start();
    try {
      const resp = await agent.send(userMessage("hi there"));
      expect(resp.task.status.state).toBe(a2a.COMPLETED);
      const agentMsgs = resp.task.history.filter((m) => m.role === a2a.ROLE_AGENT);
      expect(agentMsgs).toHaveLength(1);
      expect(agentMsgs[0].text).toBe("Hello directly from main.");
      expect(deltas.join("")).toBe("Hello directly from main.");
      expect(agent.card().skills.map((s) => s.name)).toContain("notes");
    } finally {
      await agent.close();
      store.close();
    }
  });

  it("runs a current branch with tool execution, merges deterministically, and respects wake: true vs wake: false", async () => {
    // 1) wake: true
    {
      const store = new Store(":memory:");
      const { skills, tools, log } = makeTestSkills();
      let mainStep = 0;
      let branchStep = 0;
      const provider = new FakeProvider((_sys, msgs, tlTools) => {
        const names = toolNames(tlTools);
        if (names.has("graft_fork")) {
          mainStep += 1;
          if (mainStep === 1) {
            return [
              {
                type: "tool_use",
                id: "fork-1",
                name: "graft_fork",
                input: {
                  current: {
                    id: "reader",
                    skills: ["notes"],
                    messages: [firstUserRowId(msgs)],
                    reason: "read alpha",
                    wake: true,
                  },
                },
              },
            ];
          }
          // Wake run after current branch merged
          expect(lastMessageText(msgs)).toContain("reader merged");
          return [{ type: "text", text: "Main follow-up after merge." }];
        }
        // Inside current branch
        branchStep += 1;
        if (branchStep === 1) {
          return [{ type: "tool_use", id: "rn-1", name: "read_note", input: { key: "alpha" } }];
        }
        expect(lastMessageText(msgs)).toContain("SECRET_TOKEN_ALPHA_8492");
        return [{ type: "text", text: "Found alpha note." }];
      });

      const agent = new GraftAgent(store, provider, { tools, config: { skills } });
      await agent.start();
      try {
        const resp = await agent.send(userMessage("read alpha"));
        expect(resp.task.status.state).toBe(a2a.COMPLETED);
        expect(log).toEqual(["reader:read_note:alpha"]);
        const replies = resp.task.history
          .filter((m) => m.role === a2a.ROLE_AGENT)
          .map((m) => m.text);
        expect(replies).toEqual(["Found alpha note.", "Main follow-up after merge."]);
        expect(agent.host.wakes).toHaveLength(1);
      } finally {
        await agent.close();
        store.close();
      }
    }

    // 2) wake: false -> main does NOT wake after current branch replies cleanly
    {
      const store = new Store(":memory:");
      const { skills, tools } = makeTestSkills();
      let mainCalls = 0;
      let branchStep = 0;
      const provider = new FakeProvider((_sys, msgs, tlTools) => {
        const names = toolNames(tlTools);
        if (names.has("graft_fork")) {
          mainCalls += 1;
          return [
            {
              type: "tool_use",
              id: "fork-nw",
              name: "graft_fork",
              input: {
                current: {
                  id: "direct",
                  skills: ["notes"],
                  messages: [firstUserRowId(msgs)],
                  reason: "answer directly",
                  wake: false,
                },
              },
            },
          ];
        }
        branchStep += 1;
        if (branchStep === 1) {
          return [{ type: "tool_use", id: "rn-2", name: "read_note", input: { key: "beta" } }];
        }
        return [{ type: "text", text: "Direct answer from beta." }];
      });

      const agent = new GraftAgent(store, provider, { tools, config: { skills } });
      await agent.start();
      try {
        const resp = await agent.send(userMessage("read beta"));
        expect(resp.task.status.state).toBe(a2a.COMPLETED);
        expect(mainCalls).toBe(1);
        expect(agent.host.wakes).toHaveLength(0);
        const replies = resp.task.history
          .filter((m) => m.role === a2a.ROLE_AGENT)
          .map((m) => m.text);
        expect(replies).toEqual(["Direct answer from beta."]);
      } finally {
        await agent.close();
        store.close();
      }
    }
  });

  it("runs parallel detached branches -> INPUT_REQUIRED -> async join queue -> single main wake -> COMPLETED", async () => {
    const store = new Store(":memory:");
    const { skills, tools, log } = makeTestSkills();
    let mainStep = 0;
    const branchSteps = new Map<string, number>();

    const provider = new FakeProvider((sys, msgs, tlTools) => {
      const names = toolNames(tlTools);
      if (names.has("graft_fork")) {
        mainStep += 1;
        if (mainStep === 1) {
          const rid = firstUserRowId(msgs);
          return [
            {
              type: "tool_use",
              id: "fork-det",
              name: "graft_fork",
              input: {
                detached: [
                  { id: "job-a", skills: ["worker"], messages: [rid], reason: "run job A" },
                  { id: "job-b", skills: ["worker"], messages: [rid], reason: "run job B" },
                ],
              },
            },
          ];
        }
        if (mainStep === 2) {
          // Reply to user right after detached branches start
          return [{ type: "text", text: "Started job-a and job-b in the background." }];
        }
        // Wake run once detached branches merge
        return [{ type: "text", text: "Both background jobs finished!" }];
      }

      const idMatch = /This branch of yours has the id ([a-z0-9-]+)\./.exec(sys);
      const bid = idMatch ? idMatch[1] : "unknown";
      const step = (branchSteps.get(bid) ?? 0) + 1;
      branchSteps.set(bid, step);
      if (step === 1) {
        return [
          {
            type: "tool_use",
            id: `sj-${bid}`,
            name: "slow_job",
            input: { tag: bid, ms: bid === "job-a" ? 30 : 50 },
          },
        ];
      }
      return [{ type: "text", text: `Result of ${bid}: done.` }];
    });

    const agent = new GraftAgent(store, provider, { tools, config: { skills } });
    await agent.start();
    try {
      // Blocking send returns INPUT_REQUIRED once main finishes its initial reply while detached branches run
      const initial = await agent.send(userMessage("run both jobs"));
      expect(initial.task.status.state).toBe(a2a.INPUT_REQUIRED);

      // Subscribe until terminal COMPLETED
      const states: string[] = [];
      let finalMsg = "";
      for await (const ev of agent.subscribe({ id: initial.task.id })) {
        if (ev.statusUpdate) {
          states.push(ev.statusUpdate.status.state);
          if (ev.statusUpdate.status.message?.role === a2a.ROLE_AGENT) {
            finalMsg = ev.statusUpdate.status.message.text;
          }
        }
      }
      expect(states).toContain(a2a.COMPLETED);
      expect(finalMsg).toBe("Both background jobs finished!");
      // Both branches ran and merged
      expect(log).toContain("job-a:slow_done:job-a");
      expect(log).toContain("job-b:slow_done:job-b");
      const finalTask = agent.getTask({ id: initial.task.id });
      expect(finalTask.status.state).toBe(a2a.COMPLETED);
    } finally {
      await agent.close();
      store.close();
    }
  });

  it("executes stop(ids) before fork in the same response and marks other beside-fork tools NOT_RUN_BESIDE_BRANCH", async () => {
    const store = new Store(":memory:");
    const { skills, tools } = makeTestSkills();
    let mainStep = 0;
    const branchSteps = new Map<string, number>();

    const provider = new FakeProvider((sys, msgs, tlTools) => {
      const names = toolNames(tlTools);
      if (names.has("graft_fork")) {
        mainStep += 1;
        const rid = firstUserRowId(msgs);
        if (mainStep === 1) {
          return [
            {
              type: "tool_use",
              id: "fork-old",
              name: "graft_fork",
              input: {
                detached: [{ id: "old-job", skills: ["worker"], messages: [rid], reason: "slow old job" }],
              },
            },
          ];
        }
        if (mainStep === 2) {
          return [{ type: "text", text: "Old job running." }];
        }
        if (mainStep === 3) {
          // On user follow-up: stop old-job, call graft_search (should be NOT_RUN_BESIDE_BRANCH), AND fork replacement
          return [
            { type: "tool_use", id: "stop-1", name: "graft_stop", input: { ids: ["old-job"] } },
            { type: "tool_use", id: "search-beside", name: "graft_search", input: { query: "anything" } },
            {
              type: "tool_use",
              id: "fork-new",
              name: "graft_fork",
              input: {
                current: {
                  id: "replacement",
                  skills: ["notes"],
                  messages: [rid],
                  reason: "replacement task",
                  wake: false,
                },
              },
            },
          ];
        }
        return [{ type: "text", text: "Replaced old-job after cancellation." }];
      }

      const idMatch = /This branch of yours has the id ([a-z0-9-]+)\./.exec(sys);
      const bid = idMatch ? idMatch[1] : "unknown";
      const step = (branchSteps.get(bid) ?? 0) + 1;
      branchSteps.set(bid, step);
      if (bid === "old-job") {
        if (step === 1) {
          return [{ type: "tool_use", id: "sj-old", name: "slow_job", input: { tag: "old", ms: 5000 } }];
        }
        return [{ type: "text", text: "old finished" }];
      }
      // replacement current branch
      if (step === 1) {
        return [{ type: "tool_use", id: "rn-rep", name: "read_note", input: { key: "fresh" } }];
      }
      return [{ type: "text", text: "Replacement done." }];
    });

    const agent = new GraftAgent(store, provider, { tools, config: { skills } });
    await agent.start();
    try {
      const t1 = await agent.send(userMessage("start old job"));
      expect(t1.task.status.state).toBe(a2a.INPUT_REQUIRED);

      // Follow up on same open task to stop old-job and fork replacement
      const t2 = await agent.send(
        userMessage("actually replace it", { taskId: t1.task.id, contextId: agent.contextId }),
      );
      expect(t2.task.status.state).toBe(a2a.COMPLETED);

      // Verify search-beside was recorded with NOT_RUN_BESIDE_BRANCH and not_run: true
      const rootRows = store.view(agent.rootTimeline);
      const besideRow = rootRows.find(
        (r) => r.kind === "tool_result" && r.tool_name === "graft_search",
      );
      expect(besideRow).toBeDefined();
      const besideData = JSON.parse(besideRow!.content) as Record<string, unknown>;
      expect(besideData.not_run).toBe(true);
      expect(besideData.content).toBe(NOT_RUN_BESIDE_BRANCH.text);

      // Verify stop result confirmed old-job was stopped
      const stopRow = rootRows.find(
        (r) => r.kind === "tool_result" && r.tool_name === "graft_stop",
      );
      expect(stopRow).toBeDefined();
      const stopData = JSON.parse(stopRow!.content) as Record<string, unknown>;
      expect(String(stopData.content)).toContain("stopped -> old-job");
    } finally {
      await agent.close();
      store.close();
    }
  });

  it("recovers dropped tool_result details via FTS5 search and excludes already-visible rows", async () => {
    const store = new Store(":memory:");
    const { skills, tools } = makeTestSkills();
    let mainStep = 0;
    let branchStep = 0;
    let searchResultText = "";
    let visibleSearchResultText = "";

    const provider = new FakeProvider((_sys, msgs, tlTools) => {
      const names = toolNames(tlTools);
      if (names.has("graft_fork")) {
        mainStep += 1;
        if (mainStep === 1) {
          return [
            {
              type: "tool_use",
              id: "fork-s1",
              name: "graft_fork",
              input: {
                current: {
                  id: "inspector",
                  skills: ["notes"],
                  messages: [firstUserRowId(msgs)],
                  reason: "read secret",
                  wake: false,
                },
              },
            },
          ];
        }
        if (mainStep === 2) {
          // Turn 2: call graft_search for the token that only existed in the branch's tool_result (NOT in main's view)
          return [
            { type: "tool_use", id: "srch-1", name: "graft_search", input: { query: "SECRET_TOKEN_VAULT_8492" } },
            // Also search for a phrase that IS already visible in main's view (should be excluded!)
            { type: "tool_use", id: "srch-2", name: "graft_search", input: { query: "VISIBLE_ONLY_MARKER_XYZ" } },
          ];
        }
        // Inspect the two tool results we received
        const lastUser = msgs[msgs.length - 1];
        for (const b of lastUser.content) {
          if (b.type === "tool_result" && b.tool_use_id === "srch-1") {
            searchResultText = String(b.content);
          }
          if (b.type === "tool_result" && b.tool_use_id === "srch-2") {
            visibleSearchResultText = String(b.content);
          }
        }
        return [{ type: "text", text: "Recovered via search." }];
      }

      branchStep += 1;
      if (branchStep === 1) {
        return [{ type: "tool_use", id: "rn-v", name: "read_note", input: { key: "vault" } }];
      }
      // Branch reply deliberately omits the raw token so it stays only in the merged branch's dropped tool_result!
      return [{ type: "text", text: "Checked the vault note successfully." }];
    });

    const agent = new GraftAgent(store, provider, { tools, config: { skills } });
    await agent.start();
    try {
      await agent.send(userMessage("inspect vault with VISIBLE_ONLY_MARKER_XYZ"));
      const resp2 = await agent.send(userMessage("what was the exact vault token?"));
      expect(resp2.task.status.state).toBe(a2a.COMPLETED);
      expect(searchResultText).toContain("SECRET_TOKEN_VAULT_8492");
      expect(searchResultText).toContain("inspector");
      expect(searchResultText).toContain("tool:read_note");
      expect(visibleSearchResultText).toBe("No matching history found.");
    } finally {
      await agent.close();
      store.close();
    }
  });

  it("cancels an active task and running detached branches cleanly via cancelTask", async () => {
    const store = new Store(":memory:");
    const { skills, tools } = makeTestSkills();
    let mainStep = 0;

    const provider = new FakeProvider((_sys, msgs, tlTools) => {
      const names = toolNames(tlTools);
      if (names.has("graft_fork")) {
        mainStep += 1;
        if (mainStep === 1) {
          return [
            {
              type: "tool_use",
              id: "fork-c",
              name: "graft_fork",
              input: {
                detached: [
                  {
                    id: "long-job",
                    skills: ["worker"],
                    messages: [firstUserRowId(msgs)],
                    reason: "long running job",
                  },
                ],
              },
            },
          ];
        }
        return [{ type: "text", text: "Started long-job." }];
      }
      return [{ type: "tool_use", id: "sj-long", name: "slow_job", input: { tag: "long", ms: 10000 } }];
    });

    const agent = new GraftAgent(store, provider, { tools, config: { skills } });
    await agent.start();
    try {
      const resp = await agent.send(userMessage("run long job"));
      expect(resp.task.status.state).toBe(a2a.INPUT_REQUIRED);

      const canceled = await agent.cancelTask({ id: resp.task.id });
      expect(canceled.status.state).toBe(a2a.CANCELED);

      const fetched = agent.getTask({ id: resp.task.id });
      expect(fetched.status.state).toBe(a2a.CANCELED);
    } finally {
      await agent.close();
      store.close();
    }
  });

  it("compacts long working views in both turns and summary modes", async () => {
    // 1) turns mode
    {
      const store = new Store(":memory:");
      const { skills, tools } = makeTestSkills();
      const provider = new FakeProvider((_sys, msgs, tlTools) => {
        if (toolNames(tlTools).has("compact")) {
          // Parse row ids from the compaction index
          const text = lastMessageText(msgs);
          const match = /Row ids in order[^:]*:\s*([0-9,\s]+)/.exec(text);
          const rowIds = match
            ? match[1]
                .split(",")
                .map((s) => Number(s.trim()))
                .filter((n) => Number.isFinite(n))
            : [];
          return [
            {
              type: "tool_use",
              id: "cmp-1",
              name: "compact",
              input: {
                items: [
                  {
                    op: "compress",
                    role: "user",
                    text: "Condensed prior history.",
                    begin_row_id: rowIds[0],
                    end_row_id: rowIds[rowIds.length - 1],
                  },
                ],
              },
            },
          ];
        }
        return [{ type: "text", text: "A".repeat(200) }];
      });

      const agent = new GraftAgent(store, provider, {
        tools,
        config: { skills, compactTokens: 60, compactionMode: "turns" },
      });
      await agent.start();
      try {
        await agent.send(userMessage("U".repeat(200)));
        await agent.send(userMessage("Next question after long turn."));
        expect(agent.host.compactions).toContain(agent.rootTimeline);
        expect(agent.host.compactionLog).toHaveLength(1);
      } finally {
        await agent.close();
        store.close();
      }
    }

    // 2) summary mode
    {
      const store = new Store(":memory:");
      const { skills, tools } = makeTestSkills();
      const provider = new FakeProvider((_sys, _msgs, tlTools) => {
        if (tlTools.length === 0) {
          return [{ type: "text", text: "Summary of earlier turns." }];
        }
        return [{ type: "text", text: "B".repeat(200) }];
      });

      const agent = new GraftAgent(store, provider, {
        tools,
        config: { skills, compactTokens: 60, compactionMode: "summary" },
      });
      await agent.start();
      try {
        await agent.send(userMessage("V".repeat(200)));
        await agent.send(userMessage("Second question triggers summary compaction."));
        expect(agent.host.compactions).toContain(agent.rootTimeline);
        const view = store.workingView(agent.rootTimeline);
        expect(view[0].content).toContain("Summary of earlier turns.");
      } finally {
        await agent.close();
        store.close();
      }
    }
  });

  it("persists session history, tasks, and contextId across SQLite store reopen", async () => {
    const dbPath = makeTempDb();
    const { skills, tools } = makeTestSkills();

    let savedContextId = "";
    let savedTaskId = "";

    // Session 1
    {
      const store = new Store(dbPath);
      const provider = new FakeProvider((): ContentBlock[] => [
        { type: "text", text: "Remembered response from session 1." },
      ]);
      const agent = new GraftAgent(store, provider, {
        tools,
        config: { skills, sessionId: "persist-sess", cwd: "/tmp/workspace" },
      });
      await agent.start();
      savedContextId = agent.contextId;
      const resp = await agent.send(userMessage("remember pineapple"));
      savedTaskId = resp.task.id;
      await agent.close();
      store.close();
    }

    // Reopen same SQLite DB & session
    {
      const store = new Store(dbPath);
      let seenHistory = "";
      const provider = new FakeProvider((_sys, msgs): ContentBlock[] => {
        seenHistory = msgs
          .flatMap((m) => m.content.filter((b) => b.type === "text").map((b) => b.text))
          .join("\n");
        return [{ type: "text", text: "Yes, pineapple!" }];
      });
      const agent = new GraftAgent(store, provider, {
        tools,
        config: { skills, sessionId: "persist-sess", cwd: "/tmp/workspace" },
      });
      await agent.start();
      try {
        expect(agent.contextId).toBe(savedContextId);
        const oldTask = agent.getTask({ id: savedTaskId });
        expect(oldTask.status.state).toBe(a2a.COMPLETED);

        const resp2 = await agent.send(userMessage("what fruit did I mention?"));
        expect(resp2.task.status.state).toBe(a2a.COMPLETED);
        expect(seenHistory).toContain("remember pineapple");
        expect(seenHistory).toContain("Remembered response from session 1.");

        const listed = agent.listTasks();
        expect(listed.totalSize).toBe(2);
      } finally {
        await agent.close();
        store.close();
      }
    }
  });

  it("automatically links `search` to forked branches when alwaysGrantSearch is enabled", async () => {
    const store = new Store(":memory:");
    const { skills, tools } = makeTestSkills();
    let branchToolNames: Set<string> | null = null;

    const provider = new FakeProvider(async (_sys, msgs, offered): Promise<ContentBlock[]> => {
      const names = toolNames(offered);
      if (names.has("graft_fork")) {
        if (lastMessageText(msgs).includes("alpha merged")) {
          return [];
        }
        return [
          {
            type: "tool_use",
            id: "f-auto-search",
            name: "graft_fork",
            input: {
              current: {
                id: "alpha",
                skills: ["notes"],
                messages: [firstUserRowId(msgs)],
                reason: "check notes",
                wake: false,
              },
            },
          },
        ];
      }
      branchToolNames = names;
      return [{ type: "text", text: "Branch saw graft_search automatically." }];
    });

    const agent = new GraftAgent(store, provider, {
      tools,
      config: {
        skills,
        alwaysGrantSearch: true,
      },
    });
    await agent.start();
    try {
      const resp = await agent.send(userMessage("check notes"));
      expect(resp.task.status.state).toBe(a2a.COMPLETED);
      expect(branchToolNames).not.toBeNull();
      expect(branchToolNames!.has("graft_search")).toBe(true);
      expect(branchToolNames!.has("read_note")).toBe(true);
    } finally {
      await agent.close();
      store.close();
    }
  });

  it("supports per-timeline steering via Host.enqueueSteer, skips remaining tools, emits branch_steered, and cleans up steers on exit", async () => {
    const store = new Store(":memory:");
    const events: BranchLifecycleEvent[] = [];
    const ranTools: string[] = [];

    let resolveTool1Started!: () => void;
    const tool1Started = new Promise<void>((r) => {
      resolveTool1Started = r;
    });
    let releaseTool1!: () => void;
    const tool1Gate = new Promise<void>((r) => {
      releaseTool1 = r;
    });

    let activeBranchTl = "";
    const tools = [
      new GraftTool({
        name: "step_one",
        description: "First gated tool",
        inputSchema: { type: "object", properties: {} },
        fn: async (_args, call) => {
          activeBranchTl = call.branch;
          ranTools.push("step_one");
          resolveTool1Started();
          await tool1Gate;
          return "step_one_ok";
        },
      }),
      new GraftTool({
        name: "step_two",
        description: "Second tool that should be skipped on steer",
        inputSchema: { type: "object", properties: {} },
        fn: () => {
          ranTools.push("step_two");
          return "step_two_ran";
        },
      }),
    ];
    const skills: Skill[] = [
      {
        name: "ops",
        description: "Run step_one and step_two",
        instructions: "Call step_one and step_two.",
        tools: ["step_one", "step_two"],
      },
    ];

    let branchStep = 0;
    let sawSkippedSteered = false;
    let sawSteerText = false;
    const provider = new FakeProvider((_sys, msgs, offered): ContentBlock[] => {
      const names = toolNames(offered);
      if (names.has("graft_fork")) {
        return [
          {
            type: "tool_use",
            id: "f-steer",
            name: "graft_fork",
            input: {
              current: {
                id: "ops-cur",
                skills: ["ops"],
                messages: [firstUserRowId(msgs)],
                reason: "run ops",
                wake: false,
              },
            },
          },
        ];
      }
      branchStep += 1;
      if (branchStep === 1) {
        return [
          { type: "tool_use", id: "u-s1", name: "step_one", input: {} },
          { type: "tool_use", id: "u-s2", name: "step_two", input: {} },
        ];
      }
      const last = msgs[msgs.length - 1];
      for (const b of last.content) {
        if (b.type === "tool_result" && b.tool_use_id === "u-s2" && b.content === SKIPPED_STEERED.text && b.is_error) {
          sawSkippedSteered = true;
        }
        if (b.type === "text" && b.text === "skip step_two and summarize") {
          sawSteerText = true;
        }
      }
      return [{ type: "text", text: "Skipped step_two as steered." }];
    });

    const agent = new GraftAgent(store, provider, {
      tools,
      config: {
        skills,
        onBranchEvent: (ev) => events.push(ev),
      },
    });
    await agent.start();
    try {
      const sendPromise = agent.send(userMessage("run ops"));
      await tool1Started;

      agent.host.enqueueSteer(activeBranchTl, "skip step_two and summarize");
      expect(agent.host.hasPendingSteers(activeBranchTl)).toBe(true);
      releaseTool1();

      const resp = await sendPromise;
      expect(resp.task.status.state).toBe(a2a.COMPLETED);
      expect(ranTools).toEqual(["step_one"]);
      expect(sawSkippedSteered).toBe(true);
      expect(sawSteerText).toBe(true);
      expect(agent.host.hasPendingSteers(activeBranchTl)).toBe(false);
      expect(
        events.some(
          (e) =>
            e.type === "branch_steered" &&
            e.timeline === activeBranchTl &&
            e.branchName === "ops-cur" &&
            e.text === "skip step_two and summarize",
        ),
      ).toBe(true);
      expect(validate(store.workingView(agent.rootTimeline), agent.rootTimeline)).toEqual([]);
      const rootTexts = store
        .workingView(agent.rootTimeline)
        .filter((r) => r.kind === "text")
        .map((r) => `${r.role}:${r.content}`);
      expect(rootTexts).toContain("user:skip step_two and summarize");
      expect(rootTexts).toContain("assistant:Skipped step_two as steered.");
    } finally {
      await agent.close();
      store.close();
    }
  });
});
