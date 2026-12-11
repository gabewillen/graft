/**
 * Compaction for Graft (turns/extractive and summary modes).
 *
 * Faithful port of `graft/compaction.py`.
 */

import type { ContentBlock, NeutralMessage, RenderableRow, TurnRole } from "./db.js";
import type { ToolDefinition } from "./tools.js";

// ------------------------------------------------------------------ shared
export function estimateTokens(messages: readonly NeutralMessage[]): number {
  let n = 0;
  for (const m of messages) {
    for (const b of m.content) {
      if (b.type === "text") {
        n += b.text.length;
      } else if (b.type === "tool_use") {
        n += b.name.length + JSON.stringify(b.input).length;
      } else if (b.type === "tool_result") {
        n += String(b.content ?? "").length;
      }
    }
  }
  return Math.floor(n / 4);
}

export function needsCompaction(
  messages: readonly NeutralMessage[],
  threshold: number | null | undefined,
): boolean {
  if (!threshold || messages.length === 0) {
    return false;
  }
  const last = messages[messages.length - 1];
  const freshUser = last.role === "user" && last.content.some((b) => b.type === "text");
  return freshUser && estimateTokens(messages) > threshold;
}

function withUserText(prefix: readonly NeutralMessage[], text: string): NeutralMessage[] {
  const out: NeutralMessage[] = prefix.map((m) => ({
    role: m.role,
    content: [...m.content],
  }));
  if (out.length > 0 && out[out.length - 1].role === "user") {
    out[out.length - 1].content.push({ type: "text", text });
  } else {
    out.push({ role: "user", content: [{ type: "text", text }] });
  }
  return out;
}

// ------------------------------------------------------------------ extractive (graft)
// The compacted view (items + fresh message) must fit this fraction of the trigger threshold, so a
// compaction actually frees room instead of re-triggering on the next turn.
export const BUDGET_FRACTION = 0.6;

export const COMPACT_TOOL: ToolDefinition = {
  name: "compact",
  description:
    "Compact your conversation into an ordered list of items covering every row of " +
    "the index exactly once: keep a row, or compress a contiguous window of rows " +
    "into one message.",
  inputSchema: {
    type: "object",
    properties: {
      items: {
        type: "array",
        items: {
          anyOf: [
            {
              type: "object",
              description: "Keep one row unchanged (a pointer).",
              properties: {
                op: { type: "string", enum: ["keep"] },
                row_id: { type: "integer" },
              },
              required: ["op", "row_id"],
              additionalProperties: false,
            },
            {
              type: "object",
              description: "Replace rows begin_row_id..end_row_id with one message.",
              properties: {
                op: { type: "string", enum: ["compress"] },
                role: { type: "string", enum: ["user", "assistant"] },
                text: { type: "string" },
                begin_row_id: { type: "integer" },
                end_row_id: { type: "integer" },
              },
              required: ["op", "role", "text", "begin_row_id", "end_row_id"],
              additionalProperties: false,
            },
          ],
        },
      },
    },
    required: ["items"],
  },
};

export const EXTRACT_INSTRUCTION =
  "Before you continue: your conversation is getting long. Compact it by calling the `compact` " +
  "tool once with an ordered list of `items` that covers every row of the index below exactly " +
  "once, in order:\n" +
  '- {"op": "keep", "row_id": id} keeps that row unchanged (a pointer; nothing is rewritten).\n' +
  '- {"op": "compress", "role": "user"|"assistant", "text": ..., "begin_row_id": a, ' +
  '"end_row_id": b} replaces the contiguous rows a..b (inclusive, in index order) with one condensed ' +
  "message. A user-role message must only restate what the user said in those rows.\n" +
  "A row marked withdrawn is a message the user withdrew: keep it (it may not be inside a window).\n" +
  "Keep short rows and exact details (names, numbers, dates, quotes) verbatim; compress long or " +
  "redundant rows (tool noise, superseded drafts, chit-chat). Keep every fact, requirement and " +
  "preference the user gave and the results of work you still need.\n" +
  "Windows and kept rows may not overlap or skip rows. A kept tool_use row needs its kept " +
  "tool_result row (or put both inside one window). The result is followed by the user's latest " +
  "message (kept automatically).";

export const WITHDRAWN_INDEX = " (withdrawn by the user: not a request; keep this row)";

/**
 * The index the compaction call partitions. A message the user withdrew carries its mark
 * here as in the rendered conversation, so it never reads as a live request.
 */
export function indexText(rows: readonly RenderableRow[], width = 160): string {
  const ids = rows.map((r) => String(r.row_id)).join(", ");
  const lines = [
    `Row ids in order (not consecutive numbers; use these exact ids): ${ids}`,
    "Index of your conversation before the latest message (row_id role kind: content):",
  ];
  for (const r of rows) {
    const body = r.content.replace(/\n/g, " ");
    const tool = r.tool_name ? ` ${r.tool_name}` : "";
    const mark = r.withdrawn ? WITHDRAWN_INDEX : "";
    lines.push(`row_id=${r.row_id} ${r.role} ${r.kind}${tool}${mark}: ${body.slice(0, width)}`);
  }
  return lines.join("\n");
}

export function extractRequest(
  prefixMsgs: readonly NeutralMessage[],
  prefixRows: readonly RenderableRow[],
  violations: readonly string[] | null,
  budget: number | null = null,
  current: number | null = null,
): NeutralMessage[] {
  let text = EXTRACT_INSTRUCTION;
  if (budget) {
    text +=
      `\nBudget: the conversation is about ${current} tokens; the compacted result must be at ` +
      `most about ${budget} tokens, so compress windows of older or verbose rows.`;
  }
  text += "\n\n" + indexText(prefixRows);
  if (violations && violations.length > 0) {
    text +=
      "\n\nYour previous compaction was refused:\n- " +
      violations.join("\n- ") +
      "\nCall compact once more with a valid list of items.";
  }
  return withUserText(prefixMsgs, text);
}

function asInt(x: unknown): number | null {
  if (typeof x === "number") {
    return Number.isInteger(x) ? x : null;
  }
  if (typeof x === "string" && /^-?\d+$/.test(x.trim())) {
    const n = Number.parseInt(x.trim(), 10);
    return Number.isSafeInteger(n) ? n : null;
  }
  return null;
}

/** The compact call's raw item list, or null if no compact call was made. */
export function parseItems(blocks: readonly ContentBlock[]): unknown[] | null {
  const use = blocks.find((b) => b.type === "tool_use" && b.name === "compact");
  if (!use || use.type !== "tool_use") {
    return null;
  }
  const items = use.input.items;
  return Array.isArray(items) ? items : [];
}

/**
 * Check that items partition `prefix` (in order, contiguous, no gaps or overlap) and build
 * the new rows: kept row objects, or virtual compressed rows (row_id null, with `window`).
 * A message the user withdrew is kept, never inside a window: a compressed row would restate
 * it without its mark. Returns `[rows, problems]`.
 */
export function partition(
  prefix: readonly RenderableRow[],
  items: readonly unknown[],
): [RenderableRow[], string[]] {
  const ids = prefix.map((r) => r.row_id as number);
  const at = new Map<number, number>();
  ids.forEach((rid, idx) => at.set(rid, idx));

  const out: RenderableRow[] = [];
  const problems: string[] = [];
  let cur = 0;

  for (let k = 0; k < items.length; k++) {
    const raw = items[k];
    if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
      problems.push(`item ${k} is not an object`);
      continue;
    }
    if (cur >= ids.length) {
      problems.push(`item ${k} is past the end of the index (every row is already covered)`);
      break;
    }
    const it = raw as Record<string, unknown>;
    const want = ids[cur];

    // The op field decides; extra fields on a keep are ignored. Items without op fall back to
    // the old shape ({keep: id} or a window) for robustness.
    let op = it.op;
    if (op === undefined || op === null) {
      const hasText = String(it.text ?? "").trim().length > 0;
      const hasBegin = asInt(it.begin_row_id) !== null;
      const noKeep = it.keep === undefined || it.keep === null || it.keep === 0;
      if (hasText && hasBegin && noKeep) {
        op = "compress";
      } else if (it.keep !== undefined && it.keep !== null) {
        op = "keep";
      } else {
        op = null;
      }
    }

    if (op !== "keep" && op !== "compress") {
      problems.push(`item ${k} needs op 'keep' or 'compress'`);
      break;
    }

    if (op === "keep") {
      const rawRid = Object.prototype.hasOwnProperty.call(it, "row_id") ? it.row_id : it.keep;
      const rid = asInt(rawRid);
      if (rid !== want) {
        problems.push(
          `item ${k} keeps row ${rawRid}, but the next uncovered row is ${want}: item ${k} ` +
            `must be {op: keep, row_id: ${want}} or a window with begin_row_id ${want} (items must cover ` +
            "the row ids in order without gaps or overlap; ids are not consecutive)",
        );
        break;
      }
      out.push(prefix[cur]);
      cur += 1;
      continue;
    }

    const role = it.role;
    const text = String(it.text ?? "").trim();
    const b = asInt(it.begin_row_id);
    const e = asInt(it.end_row_id);
    if ((role !== "user" && role !== "assistant") || !text || b === null || e === null) {
      problems.push(
        `item ${k} must be {op: keep, row_id} or {op: compress, role, text, begin_row_id, end_row_id}`,
      );
      break;
    }
    if (b !== want) {
      problems.push(
        `item ${k} window begins at row ${b}, but the next uncovered row is ${want}: item ${k} ` +
          `must be {op: keep, row_id: ${want}} or a window with begin_row_id ${want}`,
      );
      break;
    }
    const idxB = at.get(b);
    const idxE = at.get(e);
    if (idxE === undefined || idxB === undefined || idxE < idxB) {
      problems.push(`item ${k} window end row ${e} is not at or after row ${b} in the index`);
      break;
    }
    const withdrawn = prefix
      .slice(idxB, idxE + 1)
      .filter((r) => Boolean(r.withdrawn))
      .map((r) => r.row_id);
    if (withdrawn.length > 0) {
      problems.push(
        `item ${k} window ${b}..${e} covers rows [${withdrawn.join(", ")}], which the user withdrew: keep ` +
          "each of them ({op: keep}) and compress only the rows around them",
      );
      break;
    }
    out.push({
      row_id: null,
      owner_timeline: null,
      role: role as TurnRole,
      kind: "text",
      tool_name: null,
      content: text,
      window: [b, e],
    });
    cur = idxE + 1;
  }

  if (problems.length === 0 && cur < ids.length) {
    problems.push(
      `rows [${ids.slice(cur).join(", ")}] are not covered (every row must be kept or inside one window)`,
    );
  }
  return [out, problems];
}

// ------------------------------------------------------------------ summary (subagent baseline)
export const SUMMARY_HEADER =
  "(compaction summary of the earlier conversation, written by you for yourself; " +
  "the conversation continues after it)";

export const COMPACT_INSTRUCTION =
  "Before you continue: your conversation is getting long. Write a compaction summary of " +
  "everything above for your own continued work. Keep every specific fact, name, number, date, " +
  "requirement and preference the user gave, verbatim where possible, and what you have done so " +
  "far (including any tool work and its results) and what was still open. Output only the summary.";

/**
 * Summary compaction request: the conversation before the fresh user message, plus the
 * instruction as a user turn (merged into a trailing user message, so roles alternate).
 */
export function request(prefix: readonly NeutralMessage[]): NeutralMessage[] {
  return withUserText(prefix, COMPACT_INSTRUCTION);
}

export function summaryTurn(blocks: readonly ContentBlock[]): string {
  const text = blocks
    .filter((b): b is { type: "text"; text: string } => b.type === "text")
    .map((b) => b.text)
    .join("\n")
    .trim();
  return `${SUMMARY_HEADER}\n${text || "(empty summary)"}`;
}
