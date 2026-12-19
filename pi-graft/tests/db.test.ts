import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  Store,
  WITHDRAWN_NOTE,
  ftsQuery,
  render,
  validate,
  type Graft,
  type RenderableRow,
} from "../src/db.js";
import { install } from "../src/skills.js";
import type { ToolDefinition } from "../src/tools.js";

function fakeToolDefs(): Record<string, ToolDefinition> {
  const names = [
    "site_write",
    "site_read",
    "slides_create",
    "slides_add_slide",
    "slides_read",
    "calendar_book",
    "calendar_list",
    "newsletter_draft",
    "social_post",
    "recipe_save",
  ];
  const defs: Record<string, ToolDefinition> = {};
  for (const name of names) {
    defs[name] = {
      name,
      description: `Fake ${name}`,
      inputSchema: { type: "object", properties: {}, required: [] },
    };
  }
  return defs;
}

function row(
  rid: number,
  role: "user" | "assistant",
  kind: "text" | "tool_use" | "tool_result" | "thinking",
  content: unknown,
  owner = "o",
  tool: string | null = null,
  extra: Partial<RenderableRow> = {},
): RenderableRow {
  return {
    row_id: rid,
    owner_timeline: owner,
    role,
    kind,
    tool_name: tool,
    content: typeof content === "string" ? content : JSON.stringify(content),
    ...extra,
  };
}

function use(rid: number, uid: string, owner = "o"): RenderableRow {
  return row(rid, "assistant", "tool_use", { id: uid, input: {} }, owner, "site_write");
}

function res(rid: number, uid: string, owner = "o"): RenderableRow {
  return row(rid, "user", "tool_result", { tool_use_id: uid, content: "ok" }, owner, "site_write");
}

describe("Store & SQLite schema", () => {
  let tmpDir: string;
  let store: Store;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-graft-db-"));
    store = new Store(path.join(tmpDir, "test.db"));
    install(store, fakeToolDefs());
    store.createTimeline("o", null, ["fork", "search"]);
  });

  afterEach(() => {
    store.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it("enforces append-only triggers on turns, context, and a2a_events", () => {
    const rid = store.addTurn("o", "user", "text", "hi");
    expect(() =>
      store.db.prepare("UPDATE turns SET content='x' WHERE row_id=?").run(rid),
    ).toThrow(/append-only/);
    expect(() => store.db.prepare("DELETE FROM turns").run()).toThrow(/append-only/);
    expect(() => store.db.prepare("DELETE FROM context").run()).toThrow(/append-only/);
    expect(() =>
      store.db.prepare("UPDATE context SET pos=99 WHERE row_id=?").run(rid),
    ).toThrow(/append-only/);

    store.appendEvents([[1, { task: { id: "t1", contextId: "ctx1", status: { state: "TASK_STATE_WORKING" } } }]]);
    expect(() =>
      store.db.prepare("UPDATE a2a_events SET body='{}' WHERE seq=1").run(),
    ).toThrow(/append-only/);
    expect(() => store.db.prepare("DELETE FROM a2a_events").run()).toThrow(/append-only/);
  });

  it("deduplicates pointers and stores turns once across branch & commitJoin", () => {
    const rid = store.addTurn("o", "user", "text", "hi");
    const graft: Graft = { child: "c1", seed: [rid], skills: ["website", "merge"], focus: true };
    store.commitBranch("o", [graft]);

    expect(store.append("c1", rid)).toBeNull();
    expect(store.view("c1").map((r) => r.row_id)).toEqual([rid]);
    const turnCount = store.db.prepare("SELECT count(*) AS c FROM turns").get() as { c: number };
    expect(turnCount.c).toBe(1);

    // Join that re-selects a row the source already holds does not duplicate it
    const tx = store.beginTx("o", "join", "c1");
    store.commitJoin("o", "c1", [rid], {
      merge: null,
      implicit: {
        use: { id: "m", input: {} },
        result: { tool_use_id: "m", content: "merged", is_error: false },
      },
      result: { tool_use_id: "m", content: "c1 merged.", is_error: false },
      note: null,
      trigger: null,
      tx,
      status: "committed",
      committedSql: null,
      scratch: null,
    });

    const oIds = store.view("o").map((r) => r.row_id);
    expect(oIds.filter((id) => id === rid).length).toBe(1);

    const c1View = store.view("c1");
    const implicitUse = c1View[c1View.length - 2];
    expect([implicitUse.kind, implicitUse.tool_name, implicitUse.harness]).toEqual([
      "tool_use",
      "graft_merge",
      1,
    ]);
    expect(oIds[oIds.length - 2]).toBe(implicitUse.row_id);

    const oView = store.view("o");
    const lastO = oView[oView.length - 1];
    expect(lastO.owner_timeline).toBe("o");
    expect(lastO.kind).toBe("tool_result");
    expect(lastO.harness).toBe(1);
    expect(store.joinOutcome("c1")).toBe("committed");
  });

  it("grants tools strictly through timeline_skills -> skill_tools", () => {
    const rid = store.addTurn("o", "user", "text", "hi");
    store.commitBranch("o", [
      { child: "c1", seed: [rid], skills: ["website", "merge"], focus: true },
    ]);
    expect(new Set(store.toolsFor("c1").map((t) => t.name))).toEqual(
      new Set(["site_write", "site_read", "graft_merge"]),
    );
    expect(store.toolsFor("o").map((t) => t.name)).not.toContain("site_write");
  });

  it("supports markWithdrawn and renders withdrawn rows with WITHDRAWN_NOTE and harness mark", () => {
    const r1 = store.addTurn("o", "user", "text", "cancel me");
    const r2 = store.addTurn("o", "user", "text", "keep me");
    store.markWithdrawn(["o"], [r1]);
    // marking twice is idempotent
    store.markWithdrawn(["o"], [r1]);

    const v = store.view("o");
    expect(v.find((r) => r.row_id === r1)?.withdrawn).toBe(1);
    expect(v.find((r) => r.row_id === r2)?.withdrawn).toBe(0);

    const msgs = render(v, true);
    expect(msgs).toHaveLength(1);
    expect(msgs[0].content[0]).toEqual({
      type: "text",
      text: `${WITHDRAWN_NOTE}cancel me`,
      harness: true,
    });
    expect(msgs[0].content[1]).toEqual({
      type: "text",
      text: `[#${r2}] keep me`,
    });
  });

  it("supports extractive workingView via markCompaction + addCompressedTurn", () => {
    const r1 = store.addTurn("o", "user", "text", "first");
    const r2 = store.addTurn("o", "assistant", "text", "reply 1");
    const r3 = store.addTurn("o", "user", "text", "second");
    const r4 = store.addTurn("o", "assistant", "text", "reply 2");

    const compRow = store.addCompressedTurn("o", "user", "summary of first", r1, r2);
    expect(store.compressionWindow(compRow)).toEqual([r1, r2]);
    expect(store.compressionWindow(r1)).toBeNull();

    store.markCompaction("o", [compRow, r3, r4]);
    const r5 = store.addTurn("o", "user", "text", "third");

    // Full view keeps every row; workingView shows compacted selection + trailing rows
    expect(store.view("o").map((r) => r.row_id)).toEqual([r1, r2, r3, r4, compRow, r5]);
    expect(store.workingView("o").map((r) => r.row_id)).toEqual([compRow, r3, r4, r5]);

    // Refuses rows not in context
    expect(() => store.markCompaction("o", [99999])).toThrow(/not in o's context/);
  });

  it("FTS5 search covers committed out-of-view history and merged dropped tool_results, excluding running/withdrawn/harness/search", () => {
    const r1 = store.addTurn(
      "o",
      "user",
      "text",
      "Escalation channel is #sev1-platform and region is us-east-2.",
    );
    const r2 = store.addTurn("o", "assistant", "text", "Noted #sev1-platform.");
    const rGone = store.addTurn("o", "user", "text", "Withdrawn secret ZEBRA-404.");
    const rHarness = store.addTurn(
      "o",
      "user",
      "text",
      "Harness internal marker HARNESS-999.",
      null,
      true,
    );
    const r3 = store.addTurn("o", "user", "text", "Latest turn.");
    const r4 = store.addTurn("o", "assistant", "text", "Latest reply.");

    // Withdraw rGone -> removed from FTS5 immediately
    store.markWithdrawn(["o"], [rGone]);
    expect(store.search("ZEBRA-404")).toEqual([]);
    // Harness rows never indexed or returned
    expect(store.search("HARNESS-999")).toEqual([]);
    expect(store.search("marker").map((h) => h.row_id)).not.toContain(rHarness);

    // Compact away r1 & r2 -> still searchable when excluding workingView
    store.markCompaction("o", [r3, r4]);
    const visible = new Set(store.workingView("o").map((r) => r.row_id));
    const hits = store.search("#sev1-platform us-east-2", { excludeRows: visible });
    expect(hits.some((h) => h.row_id === r1)).toBe(true);
    expect(store.search("Latest turn", { excludeRows: visible })).toEqual([]);

    // Branch running: its text and tool_result must NOT be searchable before commitJoin
    store.commitBranch("o", [
      { child: "c1", seed: [r3], skills: ["website", "detached"], focus: false, name: "bg-logs" },
    ]);
    store.addTurn("c1", "assistant", "tool_use", { id: "u1", input: {} }, "site_write");
    const trId = store.addTurn(
      "c1",
      "user",
      "tool_result",
      { tool_use_id: "u1", content: "RAW LOG DUMP code=ERR-8492 dep=upstream-auth-v3" },
      "site_write",
    );
    // Both legacy `search` and new `graft_search` tool_results on a branch must never be indexed
    store.addTurn("c1", "assistant", "tool_use", { id: "s1", input: { query: "x" } }, "search");
    store.addTurn(
      "c1",
      "user",
      "tool_result",
      { tool_use_id: "s1", content: "ECHOED-SEARCH-RESULT-999" },
      "search",
    );
    store.addTurn("c1", "assistant", "tool_use", { id: "s2", input: { query: "y" } }, "graft_search");
    store.addTurn(
      "c1",
      "user",
      "tool_result",
      { tool_use_id: "s2", content: "ECHOED-GRAFT-SEARCH-RESULT-998" },
      "graft_search",
    );
    // not_run tool_result must never be indexed
    store.addTurn(
      "c1",
      "user",
      "tool_result",
      { tool_use_id: "u2", content: "SKIPPED-NOT-RUN-888", not_run: true },
      "site_write",
    );
    const branchReply = store.addTurn("c1", "assistant", "text", "Summarized logs cleanly.");

    expect(store.search("ERR-8492")).toEqual([]);
    expect(store.search("Summarized logs")).toEqual([]);

    // Commit join (only branchReply is copied to main; trId is dropped from main's context)
    const tx = store.beginTx("o", "join", "c1");
    store.commitJoin("o", "c1", [branchReply], {
      merge: null,
      implicit: {
        use: { id: "m1", input: {} },
        result: { tool_use_id: "m1", content: "merged", is_error: false },
      },
      result: { tool_use_id: "m1", content: "bg-logs merged", is_error: false },
      note: null,
      trigger: null,
      tx,
      status: "committed",
      committedSql: null,
      scratch: null,
    });
    store.setStatus("c1", "joined");

    // Dropped tool_result IS searchable now
    const errHits = store.search("ERR-8492", { excludeRows: store.workingView("o").map((r) => r.row_id) });
    expect(errHits).toHaveLength(1);
    expect(errHits[0].row_id).toBe(trId);
    expect(errHits[0].branch_name).toBe("bg-logs");
    expect(errHits[0].tool_name).toBe("site_write");
    expect(errHits[0].snippet).toContain("ERR-8492");

    // Search echoes and not_run outputs were NOT indexed
    expect(store.search("ECHOED-SEARCH-RESULT-999")).toEqual([]);
    expect(store.search("ECHOED-GRAFT-SEARCH-RESULT-998")).toEqual([]);
    expect(store.search("SKIPPED-NOT-RUN-888")).toEqual([]);

    // Punctuation / unbalanced quotes never crash FTS5
    expect(Array.isArray(store.search('ERR-8492:foo/bar (baz) "unclosed'))).toBe(true);
    expect(ftsQuery("ERR-8492 us-east-2")).toBe('"ERR-8492" "us-east-2"');
  });

  it("isolates sessions and supports project vs session search scope", () => {
    store.registerSession("default", "o", "ctx-default", "/tmp", "First session");
    store.addTurn("o", "user", "text", "Alpha token PINEAPPLE-111");

    store.createTimeline("s2:o", null, ["fork", "search"], "active", null, "sess-2");
    store.registerSession("sess-2", "s2:o", "ctx-2", "/tmp", "Second session");
    store.addTurn("s2:o", "user", "text", "Beta token MANGO-222");

    expect(store.nextBranchIds(2, "sess-2")).toEqual(["sess-2:c1", "sess-2:c2"]);
    expect(store.root("sess-2")).toBe("s2:o");

    // Project scope finds across both sessions
    const projHits = store.search("PINEAPPLE-111", { sessionId: "sess-2", scope: "project" });
    expect(projHits).toHaveLength(1);
    expect(projHits[0].session_id).toBe("default");

    // Session scope restricts to sess-2
    expect(store.search("PINEAPPLE-111", { sessionId: "sess-2", scope: "session" })).toEqual([]);
    const sessHits = store.search("MANGO-222", { sessionId: "sess-2", scope: "session" });
    expect(sessHits).toHaveLength(1);
    expect(sessHits[0].session_id).toBe("sess-2");

    // Sessions listing includes both
    const list = store.sessions();
    expect(list.map((s) => s.session_id).sort()).toEqual(["default", "sess-2"]);
  });

  it("supports a2a_events log methods (idempotent append, replay, taskIndex, contextId)", () => {
    const pos = store.appendEvents([
      [1, { task: { id: "t1", contextId: "ctx-a", status: { state: "TASK_STATE_SUBMITTED" } } }],
      [2, { statusUpdate: { taskId: "t1", contextId: "ctx-a", status: { state: "TASK_STATE_WORKING" } } }],
      [3, { task: { id: "t2", contextId: "ctx-a", status: { state: "TASK_STATE_COMPLETED" } } }],
    ]);
    expect(pos).toBe(3);
    // Writing same seq again is ignored
    store.appendEvents([
      [2, { statusUpdate: { taskId: "t1", contextId: "ctx-a", status: { state: "TASK_STATE_FAILED" } } }],
    ]);
    expect(store.contextId()).toBe("ctx-a");
    expect(store.taskIds()).toEqual(["t1", "t2"]);
    expect(store.eventsAfter(1)).toHaveLength(2);
    expect(store.eventsAfter(0, "t1")).toHaveLength(2);
    expect(store.taskEvents("t1", 1)).toHaveLength(1);
    expect(store.taskIndex()).toEqual([
      ["t2", 3, "TASK_STATE_COMPLETED"],
      ["t1", 2, "TASK_STATE_WORKING"],
    ]);
  });

  it("dump produces readable timeline and transaction summary", () => {
    store.addTurn("o", "user", "text", "hello world");
    const out = store.dump();
    expect(out).toContain("== timeline o");
    expect(out).toContain("hello world");
  });
});

describe("render and validate", () => {
  it("merges consecutive same-role rows into one message", () => {
    const msgs = render([
      row(1, "user", "text", "a"),
      row(2, "user", "text", "b"),
      use(3, "u1"),
      res(4, "u1"),
    ]);
    expect(msgs.map((m) => m.role)).toEqual(["user", "assistant", "user"]);
    expect(msgs[0].content).toHaveLength(2);
  });

  it("prefixes non-harness user text rows with [#row_id] when tagIds=true", () => {
    const msgs = render(
      [
        row(7, "user", "text", "hello"),
        row(8, "user", "text", "harness note", "o", null, { harness: 1 }),
      ],
      true,
    );
    expect(msgs[0].content[0]).toEqual({ type: "text", text: "[#7] hello" });
    expect(msgs[0].content[1]).toEqual({ type: "text", text: "harness note", harness: true });
  });

  it("keeps assistant turns clean and prefix-stable when tagIds=true", () => {
    const rowsT1: RenderableRow[] = [row(1, "user", "text", "An hour, Roblox.")];
    const rowsT2: RenderableRow[] = [
      ...rowsT1,
      row(2, "assistant", "text", "I set the one-hour Roblox limit."),
      row(3, "user", "text", "Are you sure?"),
    ];
    const rowsT3: RenderableRow[] = [
      ...rowsT2,
      row(4, "assistant", "text", "Yes, checked."),
      row(5, "assistant", "text", "It is active now."),
      row(6, "user", "text", "Thanks!"),
    ];
    const m1 = render(rowsT1, true);
    const m2 = render(rowsT2, true);
    const m3 = render(rowsT3, true);

    // Prefix immutability across turns (KV-cache contract).
    expect(m2.slice(0, m1.length)).toEqual(m1);
    expect(m3.slice(0, m2.length)).toEqual(m2);

    // Assistant turns never carry [#id] prefixes.
    for (const m of m3) {
      if (m.role === "assistant") {
        for (const b of m.content) {
          if (b.type === "text") {
            expect(b.text).not.toContain("[#");
          }
        }
      }
    }

    // Preceding assistant text row ID(s) travel in a user-side harness block on the next user turn.
    expect(m2[1].content).toEqual([{ type: "text", text: "I set the one-hour Roblox limit." }]);
    expect(m2[2].content).toEqual([
      { type: "text", text: "(harness note: previous assistant message id: #2)", harness: true },
      { type: "text", text: "[#3] Are you sure?" },
    ]);
    expect(m3[4].content).toEqual([
      { type: "text", text: "(harness note: previous assistant message ids: #4, #5)", harness: true },
      { type: "text", text: "[#6] Thanks!" },
    ]);
  });

  it("accepts a valid view", () => {
    const rows = [
      row(1, "user", "text", "hi"),
      use(2, "u1"),
      res(3, "u1"),
      row(4, "user", "text", "next"),
    ];
    expect(validate(rows, "o")).toEqual([]);
  });

  it.each<[RenderableRow[], string]>([
    [[], "empty"],
    [[row(1, "user", "text", "x"), use(2, "u1"), row(3, "user", "text", "y")], "has no tool_result"],
    [[row(1, "user", "text", "x"), res(2, "zz")], "has no tool_use"],
    [
      [row(1, "user", "text", "x"), use(2, "u1"), row(3, "user", "text", "y"), res(4, "u1")],
      "must come before text",
    ],
    [[row(1, "user", "text", "x"), row(2, "assistant", "text", "y")], "end on a user turn"],
    [
      [
        row(1, "user", "text", "x"),
        row(2, "assistant", "thinking", { thinking: "", signature: "s" }, "c1"),
        row(3, "assistant", "text", "t"),
        row(4, "user", "text", "y"),
      ],
      "bound to its own conversation",
    ],
    [
      [
        row(1, "user", "text", "x"),
        row(2, "assistant", "thinking", { thinking: "", signature: "s" }),
        row(3, "user", "text", "y"),
      ],
      "no text or tool_use",
    ],
    [[row(1, "user", "text", "x"), row(1, "user", "text", "x")], "appears twice"],
  ])("detects view violation matching %s", (rows, needle) => {
    const violations = validate(rows, "o");
    expect(violations.some((msg) => msg.includes(needle))).toBe(true);
  });

  it("enforces trigger row must be last user text row", () => {
    const rows = [
      row(1, "user", "text", "trig"),
      row(2, "assistant", "text", "a"),
      row(3, "user", "text", "b"),
    ];
    expect(validate(rows, "o", 1).some((msg) => msg.includes("trigger row 1"))).toBe(true);
    expect(validate(rows, "o", 3)).toEqual([]);
  });
});
