import { describe, expect, it } from "vitest";
import { branchEntries, mergeInputProblem } from "../src/harness.js";
import { COEXIST_BRANCH_INSTRUCTIONS, FORK_REASON_CHARS, REASON, REASON_CHARS } from "../src/skills.js";

describe("fork reason bound", () => {
  it("accepts a fork handoff past the merge bound and refuses one past its own", () => {
    // the live refusal: a 5059-character self-implement handoff
    const entry = (n: number) => ({ detached: [{ skills: ["self-implement"], messages: [1], reason: "x".repeat(n) }] });
    expect(branchEntries(entry(5059))[1]).toEqual([]);
    expect(branchEntries(entry(FORK_REASON_CHARS))[1]).toEqual([]);
    expect(branchEntries(entry(FORK_REASON_CHARS + 1))[1]).toEqual([
      `detached[0]: reason is ${FORK_REASON_CHARS + 1} characters long; give at most ${FORK_REASON_CHARS}`,
    ]);
    expect(REASON.maxLength).toBe(FORK_REASON_CHARS);
  });

  it("keeps merge's own bound", () => {
    expect(mergeInputProblem({ reason: "x".repeat(REASON_CHARS) })).toBeNull();
    expect(mergeInputProblem({ reason: "x".repeat(REASON_CHARS + 1) })).not.toBeNull();
  });

  it("tells main to route work to branches", () => {
    expect(COEXIST_BRANCH_INSTRUCTIONS).toContain("ROUTING RULE");
    expect(COEXIST_BRANCH_INSTRUCTIONS).not.toContain("straightforward work");
  });
});
