import { describe, expect, it } from "vitest";
import {
  SUMMARY_HEADER,
  estimateTokens,
  extractRequest,
  indexText,
  needsCompaction,
  parseItems,
  partition,
  request,
  summaryTurn,
} from "../src/compaction.js";
import type { NeutralMessage, RenderableRow } from "../src/db.js";

describe("compaction", () => {
  it("estimates tokens across text, tool_use, and tool_result blocks", () => {
    const msgs: NeutralMessage[] = [
      { role: "user", content: [{ type: "text", text: "a".repeat(40) }] },
      {
        role: "assistant",
        content: [{ type: "tool_use", id: "u1", name: "read", input: { path: "foo.ts" } }],
      },
      {
        role: "user",
        content: [
          { type: "tool_result", tool_use_id: "u1", content: "b".repeat(20), is_error: false },
          { type: "text", text: "c".repeat(20) },
        ],
      },
    ];
    const expectedChars = 40 + "read".length + JSON.stringify({ path: "foo.ts" }).length + 20 + 20;
    expect(estimateTokens(msgs)).toBe(Math.floor(expectedChars / 4));
  });

  it("needsCompaction triggers only on fresh user text message exceeding threshold", () => {
    const userMsg: NeutralMessage[] = [
      { role: "user", content: [{ type: "text", text: "x".repeat(400) }] },
    ];
    expect(needsCompaction(userMsg, null)).toBe(false);
    expect(needsCompaction(userMsg, 100)).toBe(false); // 400 / 4 == 100 (not strictly >)
    expect(needsCompaction(userMsg, 99)).toBe(true);

    const toolOnlyMsg: NeutralMessage[] = [
      {
        role: "user",
        content: [{ type: "tool_result", tool_use_id: "u1", content: "x".repeat(400), is_error: false }],
      },
    ];
    expect(needsCompaction(toolOnlyMsg, 10)).toBe(false);

    const asstMsg: NeutralMessage[] = [
      { role: "assistant", content: [{ type: "text", text: "x".repeat(400) }] },
    ];
    expect(needsCompaction(asstMsg, 10)).toBe(false);
  });

  it("partitions prefix rows into kept pointers and compressed windows with provenance", () => {
    const prefix: RenderableRow[] = [
      { row_id: 2, owner_timeline: "o", role: "user", kind: "text", tool_name: null, content: "req 1" },
      { row_id: 5, owner_timeline: "o", role: "assistant", kind: "text", tool_name: null, content: "long reply" },
      { row_id: 9, owner_timeline: "o", role: "user", kind: "text", tool_name: null, content: "withdrawn msg", withdrawn: 1 },
      { row_id: 12, owner_timeline: "o", role: "assistant", kind: "text", tool_name: null, content: "final" },
    ];

    const idx = indexText(prefix);
    expect(idx).toContain("2, 5, 9, 12");
    expect(idx).toContain("withdrawn by the user");

    const [rows, problems] = partition(prefix, [
      { op: "compress", role: "user", text: "User asked req 1", begin_row_id: 2, end_row_id: 5 },
      { op: "keep", row_id: 9 },
      { op: "keep", row_id: 12 },
    ]);
    expect(problems).toEqual([]);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toMatchObject({
      row_id: null,
      role: "user",
      kind: "text",
      content: "User asked req 1",
      window: [2, 5],
    });
    expect(rows[1].row_id).toBe(9);
    expect(rows[2].row_id).toBe(12);
  });

  it("refuses gaps, overlaps, uncovered rows, and windows covering withdrawn rows", () => {
    const prefix: RenderableRow[] = [
      { row_id: 1, owner_timeline: "o", role: "user", kind: "text", tool_name: null, content: "a" },
      { row_id: 2, owner_timeline: "o", role: "user", kind: "text", tool_name: null, content: "w", withdrawn: 1 },
      { row_id: 3, owner_timeline: "o", role: "assistant", kind: "text", tool_name: null, content: "b" },
    ];

    // Window covering withdrawn row 2
    const [, pWithdrawn] = partition(prefix, [
      { op: "compress", role: "user", text: "all", begin_row_id: 1, end_row_id: 3 },
    ]);
    expect(pWithdrawn.some((p) => p.includes("withdrew"))).toBe(true);

    // Gap (skipping row 2)
    const [, pGap] = partition(prefix, [
      { op: "keep", row_id: 1 },
      { op: "keep", row_id: 3 },
    ]);
    expect(pGap.some((p) => p.includes("next uncovered row is 2"))).toBe(true);

    // Uncovered trailing row
    const [, pUncovered] = partition(prefix, [
      { op: "keep", row_id: 1 },
      { op: "keep", row_id: 2 },
    ]);
    expect(pUncovered.some((p) => p.includes("not covered"))).toBe(true);
  });

  it("builds extractRequest, parses compact tool_use, and supports summary compaction", () => {
    const prefixMsgs: NeutralMessage[] = [
      { role: "user", content: [{ type: "text", text: "hello" }] },
      { role: "assistant", content: [{ type: "text", text: "world" }] },
    ];
    const prefixRows: RenderableRow[] = [
      { row_id: 1, owner_timeline: "o", role: "user", kind: "text", tool_name: null, content: "hello" },
      { row_id: 2, owner_timeline: "o", role: "assistant", kind: "text", tool_name: null, content: "world" },
    ];

    const req = extractRequest(prefixMsgs, prefixRows, ["row 2 missing"], 600, 1200);
    expect(req).toHaveLength(3);
    expect(req[2].role).toBe("user");
    const reqText = (req[2].content[0] as { type: "text"; text: string }).text;
    expect(reqText).toContain("about 600 tokens");
    expect(reqText).toContain("row 2 missing");

    expect(
      parseItems([
        {
          type: "tool_use",
          id: "c1",
          name: "compact",
          input: { items: [{ op: "keep", row_id: 1 }] },
        },
      ]),
    ).toEqual([{ op: "keep", row_id: 1 }]);
    expect(parseItems([{ type: "text", text: "no tool" }])).toBeNull();

    // Summary compaction merges instruction into trailing user message if role is user
    const trailingUser: NeutralMessage[] = [
      { role: "user", content: [{ type: "text", text: "hi" }] },
    ];
    const sumReq = request(trailingUser);
    expect(sumReq).toHaveLength(1);
    expect(sumReq[0].content).toHaveLength(2);

    expect(summaryTurn([{ type: "text", text: "Key facts." }])).toBe(`${SUMMARY_HEADER}\nKey facts.`);
    expect(summaryTurn([])).toBe(`${SUMMARY_HEADER}\n(empty summary)`);
  });
});
