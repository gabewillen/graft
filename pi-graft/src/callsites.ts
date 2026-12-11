/**
 * Per-call-site reasoning effort and model.
 *
 * Faithful port of `graft/callsites.py`.
 *
 * Every model call has a usage tag; the tag (plus, for the original, the request shape) maps to a
 * call site. Each site's effort and model resolve most-specific first:
 *
 *   site            env (effort / model)                                         falls back to
 *   original        GRAFT_EFFORT_ORIGINAL / GRAFT_MODEL_ORIGINAL                 global
 *   branch_call     GRAFT_EFFORT_BRANCH_CALL / GRAFT_MODEL_BRANCH_CALL           original, then global
 *   branch          GRAFT_EFFORT_BRANCH / GRAFT_MODEL_BRANCH                     global
 *   compaction      GRAFT_EFFORT_COMPACTION / GRAFT_MODEL_COMPACTION             global
 *   subagent_parent GRAFT_EFFORT_SUBAGENT_PARENT / GRAFT_MODEL_SUBAGENT_PARENT   global
 *   subagent        GRAFT_EFFORT_SUBAGENT / GRAFT_MODEL_SUBAGENT                 global
 *
 * Global: effort GRAFT_REASONING_EFFORT (default "low"); model GRAFT_MODEL (provider default).
 */

import type { ContentBlock } from "./db.js";

export const SITES = [
  "original",
  "branch_call",
  "branch",
  "compaction",
  "subagent_parent",
  "subagent",
] as const;

export type CallSite = (typeof SITES)[number];

export const FALLBACK: Readonly<Partial<Record<CallSite, readonly CallSite[]>>> = {
  branch_call: ["branch_call", "original"],
};

export const DEFAULT_EFFORT = "low";

export interface NeutralMessageLike {
  role: string;
  content: ReadonlyArray<ContentBlock | { type: string; [key: string]: unknown }>;
}

export interface CallSiteSettings {
  site: CallSite | null;
  effort: string;
  model: string | null;
}

export function siteFor(tag: string, messages?: readonly NeutralMessageLike[] | null): CallSite | null {
  if (tag.endsWith(":compaction")) {
    return "compaction";
  }
  if (tag === "original") {
    const last = messages && messages.length > 0 ? messages[messages.length - 1] : null;
    const freshUser =
      Boolean(last) &&
      last!.role === "user" &&
      last!.content.length > 0 &&
      last!.content[last!.content.length - 1].type === "text";
    return freshUser ? "branch_call" : "original";
  }
  if (tag.startsWith("original:")) {
    return "original";
  }
  if (tag.startsWith("branch:")) {
    return "branch";
  }
  if (tag === "parent" || tag === "handoff") {
    return "subagent_parent";
  }
  if (tag === "subagent" || tag === "summary") {
    return "subagent";
  }
  return null;
}

function lookup(site: CallSite | null, what: "EFFORT" | "MODEL"): string | null {
  if (!site) {
    return null;
  }
  const chain = FALLBACK[site] ?? [site];
  for (const s of chain) {
    const v = process.env[`GRAFT_${what}_${s.toUpperCase()}`];
    if (v) {
      return v;
    }
  }
  return null;
}

export function effortFor(site: CallSite | null): string {
  return lookup(site, "EFFORT") || process.env.GRAFT_REASONING_EFFORT || DEFAULT_EFFORT;
}

/** A per-site model override, or null for the provider's default model. */
export function modelFor(site: CallSite | null): string | null {
  return lookup(site, "MODEL");
}

export function settings(tag: string, messages?: readonly NeutralMessageLike[] | null): CallSiteSettings {
  const site = siteFor(tag, messages);
  return { site, effort: effortFor(site), model: modelFor(site) };
}
