/**
 * Pi Coding Agent Extension for Graft (`pi -e ./pi-graft`).
 *
 * Composes natively with Pi's `AgentSession` lifecycle and ALL third-party Pi extensions
 * (`@kky42/pi-goal`, `pi-web-access`, MCP servers, slash commands, prompt templates, `/skill:...`,
 * and native Esc cancellation):
 *
 * - Registers `graft_fork`, `graft_stop`, and `graft_search` as real Pi tools (`pi.registerTool`).
 * - Injects Graft's `main` coordination instructions + progressive skill catalog into
 *   `before_agent_start`'s `systemPromptOptions.sections.graft` without modifying Pi's prompt.
 * - Keeps `main`'s append-only SQLite + FTS5 timeline (`rootTl`) in sync via `before_agent_start`
 *   and `message_end`, and projects Graft's deterministic pointer-joined working view via
 *   `pi.on("context")` (while preserving other extensions' injected custom messages).
 * - Syncs Pi's live `ExtensionToolContext.tools` (built-ins + extension tools + MCP tools) into
 *   Graft's `Host` and runs every `current` and `detached` branch on genuine `@stateforward/hsm.ts`
 *   state machines (`TIMELINE` and `BACKGROUND`) with `graft_search` always granted to branches.
 */

import type { AgentMessage, AgentToolResult } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, ToolCall } from "@earendil-works/pi-ai";
import {
  createBashTool,
  createEditTool,
  createFindTool,
  createGrepTool,
  createLsTool,
  createReadTool,
  createWriteTool,
  getAgentDir,
  getMarkdownTheme,
  type CustomMessage,
  type ExtensionAPI,
  type ExtensionCommandContext,
  type ExtensionContext,
  type ExtensionToolContext,
  type InputEventResult,
  type Theme,
  type ToolRenderResultOptions,
} from "@earendil-works/pi-coding-agent";
import { Markdown, Text, type Component } from "@earendil-works/pi-tui";
import { PiGraftBridge, type SpawnedBranchSummary } from "./bridge.js";
import {
  createPiCodingTools,
  formatBranches,
  formatDump,
  formatSearch,
  formatSessions,
  formatUsage,
  projectDbPath,
  type ToolActivityEvent,
} from "./coding.js";
import { Store, type Skill } from "./db.js";
import {
  Host,
  NOT_RUN_BESIDE_BRANCH,
  type BranchLifecycleEvent,
  type ForkContext,
  type TextDeltaEvent,
  type ThinkingDeltaEvent,
} from "./harness.js";
import { discoverPiSkills, type DiscoveredPiSkills } from "./pi-skills.js";
import { PiModelProvider, fromPiAssistantMessage } from "./providers.js";
import {
  BUILTIN,
  CANCEL_TOOL,
  CATALOG,
  MIN_BRANCH_SKILLS_TO_FORK,
  SEARCH_TOOL,
  coexistForkTool,
  loadSkills,
  syncSkills,
} from "./skills.js";
import {
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_SEARCH,
  GRAFT_TOOL_STOP,
  RESERVED,
  byName,
  type ToolDefinition,
} from "./tools.js";

/**
 * The model steps one turn of a timeline may take: none for main and a current branch (the user is
 * there to stop them, as with Pi's own agent), and none for a detached branch unless its fork entry
 * gives `steps`.
 */
export const STEP_LIMIT = Number.POSITIVE_INFINITY;

const GRAFT_REGISTERED_TOOLS = [GRAFT_TOOL_FORK, GRAFT_TOOL_STOP, GRAFT_TOOL_SEARCH] as const;
const GRAFT_OWN_TOOL_SET: ReadonlySet<string> = RESERVED;
const BUILTIN_SET: ReadonlySet<string> = new Set(BUILTIN);

const BASE_FORK_TOOL_DEF: ToolDefinition =
  CATALOG.find((s) => s.name === "fork")?.tools.find(
    (t): t is ToolDefinition => typeof t !== "string" && t.name === GRAFT_TOOL_FORK,
  ) ?? {
    name: GRAFT_TOOL_FORK,
    description: "Fork current or detached branches from main.",
    inputSchema: { type: "object", properties: {} },
  };

const COEXIST_FORK_DEF = coexistForkTool(BASE_FORK_TOOL_DEF);

export interface ActiveBranchInfo {
  timeline: string;
  name: string;
  mode: "current" | "detached";
  skills: string[];
  activeTool?: string;
}

export interface ForkToolDetails {
  branches: SpawnedBranchSummary[];
  currentBranchName?: string;
  currentReply?: string;
  joinReason?: string;
  isError?: boolean;
  progress?: string;
}

export function parseMinBranchSkills(raw: string | boolean | undefined): number | null {
  if (raw === undefined || raw === false || raw === "") {
    return MIN_BRANCH_SKILLS_TO_FORK;
  }
  if (raw === true) {
    return MIN_BRANCH_SKILLS_TO_FORK;
  }
  const s = raw.trim().toLowerCase();
  if (!s || s === "default") {
    return MIN_BRANCH_SKILLS_TO_FORK;
  }
  if (s === "none" || s === "off" || s === "0" || s === "false") {
    return null;
  }
  const n = Number.parseInt(s, 10);
  if (Number.isInteger(n) && n >= 1) {
    return n;
  }
  return MIN_BRANCH_SKILLS_TO_FORK;
}

function renderMarkdownOrText(content: string): Component {
  try {
    return new Markdown(content, 1, 0, getMarkdownTheme());
  } catch {
    return new Text(content, 1, 0);
  }
}

function contentToString(
  content: string | ReadonlyArray<{ type: string; text?: string }> | undefined | null,
): string {
  if (!content) {
    return "";
  }
  if (typeof content === "string") {
    return content;
  }
  return content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text!)
    .join("\n");
}

function stripGraftSection(prompt: string): string {
  if (!prompt) {
    return "";
  }
  return prompt.replace(/\n*<graft>[\s\S]*?<\/graft>\n*/g, "\n\n").trim();
}

function customMessageKey(msg: Pick<CustomMessage, "customType" | "content" | "timestamp">): string {
  return `${msg.customType}:${msg.timestamp ?? 0}:${contentToString(msg.content)}`;
}

function isInternalGraftCustomType(customType: string | undefined): boolean {
  return typeof customType === "string" && customType.startsWith("graft-");
}

function formatForkCallSummary(args: Record<string, unknown> | undefined): string {
  if (!args || typeof args !== "object") {
    return GRAFT_TOOL_FORK;
  }
  const parts: string[] = [];
  const cur = args.current as Record<string, unknown> | undefined;
  if (cur && typeof cur === "object") {
    const id = typeof cur.id === "string" && cur.id ? cur.id : "current";
    const skills = Array.isArray(cur.skills) && cur.skills.length > 0 ? ` [${cur.skills.join(", ")}]` : "";
    const reason =
      typeof cur.reason === "string" && cur.reason.trim()
        ? ` — ${cur.reason.replace(/\s+/g, " ").trim().slice(0, 72)}`
        : "";
    parts.push(`current:${id}${skills}${reason}`);
  }
  const det = args.detached;
  if (Array.isArray(det) && det.length > 0) {
    const labels = det.map((entry, idx) => {
      if (entry && typeof entry === "object") {
        const e = entry as Record<string, unknown>;
        const id = typeof e.id === "string" && e.id ? e.id : `detached[${idx}]`;
        const skills = Array.isArray(e.skills) && e.skills.length > 0 ? `[${e.skills.join(",")}]` : "";
        return `${id}${skills}`;
      }
      return `detached[${idx}]`;
    });
    parts.push(`detached: ${labels.join(", ")}`);
  }
  return parts.length > 0 ? `${GRAFT_TOOL_FORK} ${parts.join(" | ")}` : GRAFT_TOOL_FORK;
}

export default function graftExtension(pi: ExtensionAPI): void {
  // ------------------------------------------------------------------ CLI flags
  pi.registerFlag("no-graft", {
    type: "boolean",
    default: false,
    description: "Start Pi with Graft disabled (toggle later with /graft on)",
  });
  pi.registerFlag("graft-db", {
    type: "string",
    description: "Override Graft SQLite DB path (default: <cwd>/.graft/sessions.db)",
  });
  pi.registerFlag("graft-skills-dir", {
    type: "string",
    description: "Directory of additional SKILL.md skills to load into Graft",
  });
  pi.registerFlag("graft-min-branch-skills", {
    type: "string",
    description: "Minimum child skills required for a branch to gain fork ('2', 'none', etc.)",
  });

  // ------------------------------------------------------------------ Custom message renderer
  pi.registerMessageRenderer("graft-info", (message) => {
    const text = contentToString(message.content);
    return renderMarkdownOrText(text);
  });

  // ------------------------------------------------------------------ Session state
  let enabled = true;
  let store: Store | null = null;
  let provider: PiModelProvider | null = null;
  let host: Host | null = null;
  let bridge: PiGraftBridge | null = null;
  let currentCtx: ExtensionContext | null = null;
  let dbPath = "";
  let sessionId = "default";
  let baseSystemPrompt = "";

  let discoveredPiSkills: DiscoveredPiSkills = {
    catalogSkills: [],
    modelInvocable: [],
    manualOnly: new Map(),
    allByName: new Map(),
    skippedReserved: [],
  };
  let extraDirSkills: Skill[] = [];
  let activeWorkspaceTools: string[] = [];

  let currentBranchBusy = false;
  let liveText = "";
  let liveThinking = "";
  let liveStep = 0;
  let liveLabel = "branch";
  let activeForkUpdate: ((text: string) => void) | null = null;
  let recentTools: Array<{
    id: string;
    summary: string;
    status: "running" | "ok" | "err";
    durationMs?: number;
  }> = [];
  let liveSteers: string[] = [];
  const activeBranches = new Map<string, ActiveBranchInfo>();

  // Message sync & sibling-tool tracking
  const recordedMessages = new WeakSet<object>();
  const recordedCustomKeys = new Set<string>();
  let lastRecordedUserPrompt: string | null = null;
  let lastAssistantToolCalls: { ids: Set<string>; hasFork: boolean } | null = null;
  const blockedBesideForkIds = new Set<string>();

  // ------------------------------------------------------------------ Active tool toggle helper
  function syncActiveGraftTools(enable: boolean): void {
    if (typeof pi.getActiveTools !== "function" || typeof pi.setActiveTools !== "function") {
      return;
    }
    const current = pi.getActiveTools();
    if (enable) {
      const next = [...current];
      for (const name of GRAFT_REGISTERED_TOOLS) {
        if (!next.includes(name)) {
          next.push(name);
        }
      }
      pi.setActiveTools(next);
    } else {
      const next = current.filter((name) => !GRAFT_OWN_TOOL_SET.has(name));
      pi.setActiveTools(next);
    }
  }

  // ------------------------------------------------------------------ UI helpers
  function updateStatus(ctx?: ExtensionContext | null): void {
    const target = ctx ?? currentCtx;
    if (!target) {
      return;
    }
    if (!enabled) {
      target.ui.setStatus("graft", "graft: off");
      return;
    }
    const detachedCount = [...activeBranches.values()].filter((b) => b.mode === "detached").length;
    const currentBranch = [...activeBranches.values()].find((b) => b.mode === "current");
    if (currentBranchBusy) {
      const parts = [currentBranch ? `branch:${currentBranch.name}` : "running"];
      if (detachedCount > 0) {
        parts.push(`${detachedCount} detached`);
      }
      target.ui.setStatus("graft", `graft: ${parts.join(", ")}`);
    } else if (detachedCount > 0) {
      target.ui.setStatus("graft", `graft: ${detachedCount} detached`);
    } else {
      target.ui.setStatus("graft", "graft: idle");
    }
  }

  function updateBranchWidget(ctx?: ExtensionContext | null): void {
    const target = ctx ?? currentCtx;
    if (!target) {
      return;
    }
    const detached = [...activeBranches.values()].filter((b) => b.mode === "detached");
    if (!enabled || detached.length === 0) {
      target.ui.setWidget("graft-branches", undefined);
      return;
    }
    const lines: string[] = ["Graft detached branches:"];
    for (const b of detached) {
      const modeLabel = b.skills.length > 0 ? `${b.mode}: ${b.skills.join(",")}` : b.mode;
      const toolStr = b.activeTool ? ` — ${b.activeTool}` : "";
      lines.push(`  • ${b.name} [${modeLabel}]${toolStr}`);
    }
    target.ui.setWidget("graft-branches", lines, { placement: "aboveEditor" });
  }

  function formatThinkingExcerpt(raw: string): string[] {
    const nonEmpty = raw
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    if (nonEmpty.length === 0) {
      return [];
    }
    return nonEmpty.slice(-3).map((l) => {
      const clipped = l.length > 120 ? `${l.slice(0, 119)}…` : l;
      return `  ${clipped}`;
    });
  }

  function recordRecentTool(
    phase: "start" | "end",
    id: string,
    summary: string,
    isError?: boolean,
    durationMs?: number,
  ): void {
    if (phase === "start") {
      recentTools.push({ id, summary, status: "running" });
      if (recentTools.length > 5) {
        recentTools = recentTools.slice(-5);
      }
      return;
    }
    const status: "ok" | "err" = isError ? "err" : "ok";
    const existing =
      recentTools.find((t) => t.id === id) ??
      [...recentTools].reverse().find((t) => t.status === "running" && t.summary === summary);
    if (existing) {
      existing.status = status;
      existing.durationMs = durationMs;
    } else {
      recentTools.push({ id, summary, status, durationMs });
      if (recentTools.length > 5) {
        recentTools = recentTools.slice(-5);
      }
    }
  }

  function buildLiveLines(): string[] {
    const stepPart = liveStep > 0 ? ` · step ${liveStep}` : "";
    const header = `[graft:${liveLabel}${stepPart}] (Esc to cancel)`;
    const steerLines = liveSteers.map((s) => `  ↳ steer: ${s}`);
    if (liveText.trim()) {
      const tail = liveText.split("\n").slice(-16);
      return [header, ...tail, ...steerLines];
    }
    const lines: string[] = [header];
    const thinkingLines = formatThinkingExcerpt(liveThinking);
    if (thinkingLines.length > 0) {
      lines.push(...thinkingLines);
    } else {
      lines.push("  thinking…");
    }
    for (const t of recentTools) {
      if (t.status === "running") {
        lines.push(`  ▸ ${t.summary}`);
      } else {
        const mark = t.status === "err" ? "✗" : "✓";
        const dur = t.durationMs !== undefined ? ` (${t.durationMs}ms)` : "";
        lines.push(`  ${mark} ${t.summary}${dur}`);
      }
    }
    lines.push(...steerLines);
    return lines;
  }

  function pushLiveUpdate(): void {
    if (!enabled || (!currentBranchBusy && !liveText)) {
      return;
    }
    activeForkUpdate?.(buildLiveLines().join("\n"));
  }

  function recordLiveSteer(rawText: string): void {
    const clipped = rawText.replace(/\s+/g, " ").trim().slice(0, 100);
    if (!clipped) {
      return;
    }
    if (liveSteers[liveSteers.length - 1] !== clipped) {
      liveSteers.push(clipped);
      if (liveSteers.length > 3) {
        liveSteers = liveSteers.slice(-3);
      }
    }
    pushLiveUpdate();
  }

  function resetLiveState(): void {
    liveText = "";
    liveThinking = "";
    liveStep = 0;
    recentTools = [];
    liveSteers = [];
  }

  function postInfo(markdown: string): void {
    pi.sendMessage(
      {
        customType: "graft-info",
        content: markdown,
        display: true,
      },
      { triggerTurn: false },
    );
  }

  // ------------------------------------------------------------------ Observers
  function onToolEvent(ev: ToolActivityEvent): void {
    const branchInfo = activeBranches.get(ev.branch);
    const isDetached = branchInfo?.mode === "detached";
    if (ev.phase === "start") {
      if (branchInfo) {
        branchInfo.activeTool = ev.summary;
      }
      if (!isDetached && currentBranchBusy) {
        recordRecentTool("start", ev.toolUseId, ev.summary);
        pushLiveUpdate();
      }
      if (isDetached) {
        updateBranchWidget();
      }
    } else {
      if (branchInfo && branchInfo.activeTool === ev.summary) {
        branchInfo.activeTool = undefined;
      }
      if (!isDetached && currentBranchBusy) {
        recordRecentTool("end", ev.toolUseId, ev.summary, ev.isError, ev.durationMs);
        pushLiveUpdate();
      }
      if (isDetached) {
        updateBranchWidget();
      }
    }
  }

  function onTextDelta(ev: TextDeltaEvent): void {
    if (ev.kind === "background" || !currentBranchBusy) {
      return;
    }
    liveLabel = ev.branchName || ev.timeline;
    liveText += ev.delta;
    pushLiveUpdate();
  }

  function onThinkingDelta(ev: ThinkingDeltaEvent): void {
    if (ev.kind === "background" || !currentBranchBusy) {
      return;
    }
    liveLabel = ev.branchName || ev.timeline;
    liveThinking += ev.delta;
    pushLiveUpdate();
  }

  function onBranchEvent(ev: BranchLifecycleEvent): void {
    if (ev.type === "fork_committed" && ev.timeline) {
      const mode: "current" | "detached" = ev.focus ? "current" : "detached";
      const name = ev.branchName || ev.timeline;
      const skills = (ev.skills ?? []).filter((s) => s !== "search");
      activeBranches.set(ev.timeline, {
        timeline: ev.timeline,
        name,
        mode,
        skills,
      });
      updateBranchWidget();
      updateStatus();
    } else if (ev.type === "branch_joined" && ev.timeline) {
      activeBranches.delete(ev.timeline);
      updateBranchWidget();
      updateStatus();
    } else if (ev.type === "model_call_start" && ev.kind !== "background" && currentBranchBusy) {
      liveLabel = ev.branchName || ev.timeline || "branch";
      liveStep = typeof ev.step === "number" && ev.step > 0 ? ev.step : liveStep + 1;
      liveText = "";
      liveThinking = "";
      pushLiveUpdate();
    } else if (ev.type === "branch_steered" && ev.kind !== "background" && currentBranchBusy && ev.text) {
      recordLiveSteer(ev.text);
    } else if (ev.type === "tool_activity" && ev.timeline && ev.phase && ev.summary) {
      const branchInfo = activeBranches.get(ev.timeline);
      const isDetached = ev.kind === "background" || branchInfo?.mode === "detached";
      const toolId = `${ev.timeline}:${ev.tool ?? "tool"}:${ev.summary}`;
      if (ev.phase === "start") {
        if (branchInfo) {
          branchInfo.activeTool = ev.summary;
        }
        if (!isDetached && currentBranchBusy) {
          recordRecentTool("start", toolId, ev.summary);
          pushLiveUpdate();
        }
        if (isDetached) {
          updateBranchWidget();
        }
      } else {
        if (branchInfo && branchInfo.activeTool === ev.summary) {
          branchInfo.activeTool = undefined;
        }
        if (!isDetached && currentBranchBusy) {
          recordRecentTool("end", toolId, ev.summary, ev.isError, ev.durationMs);
          pushLiveUpdate();
        }
        if (isDetached) {
          updateBranchWidget();
        }
      }
    }
  }

  function observeFork(_ctx: ForkContext): null {
    return null;
  }

  // ------------------------------------------------------------------ Cleanup
  async function teardown(): Promise<void> {
    const prevBridge = bridge;
    const prevStore = store;
    bridge = null;
    host = null;
    store = null;
    provider = null;
    baseSystemPrompt = "";
    currentBranchBusy = false;
    activeForkUpdate = null;
    activeBranches.clear();
    recordedCustomKeys.clear();
    lastRecordedUserPrompt = null;
    lastAssistantToolCalls = null;
    blockedBesideForkIds.clear();
    discoveredPiSkills = {
      catalogSkills: [],
      modelInvocable: [],
      manualOnly: new Map(),
      allByName: new Map(),
      skippedReserved: [],
    };
    extraDirSkills = [];
    activeWorkspaceTools = [];
    resetLiveState();
    updateBranchWidget();
    currentCtx?.ui.setStatus("graft", undefined);

    if (prevBridge) {
      try {
        await prevBridge.close();
      } catch {
        // best-effort shutdown
      }
    }
    if (prevStore) {
      try {
        prevStore.close();
      } catch {
        // best-effort close
      }
    }
  }

  // ------------------------------------------------------------------ Registered Pi Tools
  pi.registerTool<Record<string, unknown>, ForkToolDetails>({
    name: GRAFT_TOOL_FORK,
    label: "Graft Fork",
    description: COEXIST_FORK_DEF.description,
    promptSnippet: "Fork current or parallel detached Graft branches from main",
    parameters: COEXIST_FORK_DEF.inputSchema,
    executionMode: "sequential",
    execute: async (
      toolCallId: string,
      params: Record<string, unknown>,
      signal: AbortSignal | undefined,
      onUpdate,
      ctx: ExtensionToolContext,
    ): Promise<AgentToolResult<ForkToolDetails>> => {
      currentCtx = ctx;
      if (!enabled || !bridge || !provider) {
        return {
          content: [{ type: "text", text: "Graft is currently disabled." }],
          details: { branches: [], isError: true },
          isError: true,
        };
      }
      if (ctx.model && provider.activeModel !== ctx.model) {
        provider.setModel(ctx.model);
      }
      if (ctx.thinkingLevel !== undefined) {
        provider.setThinkingLevel(ctx.thinkingLevel);
      }

      // Refresh base system prompt (with all other extensions' final sections, minus <graft>)
      // and live runtime tools (built-ins + extension tools like web_search + MCP tools).
      if (typeof ctx.getSystemPrompt === "function") {
        const livePrompt = stripGraftSection(ctx.getSystemPrompt());
        if (livePrompt) {
          baseSystemPrompt = livePrompt;
        }
      }
      if (Array.isArray(ctx.tools) && ctx.tools.length > 0) {
        activeWorkspaceTools = bridge.syncRuntimeTools(ctx.tools, ctx.cwd, onToolEvent);
      }

      const hasCurrent =
        params !== null &&
        typeof params === "object" &&
        params.current !== undefined &&
        params.current !== null;

      if (hasCurrent) {
        currentBranchBusy = true;
        liveLabel =
          typeof (params.current as Record<string, unknown>).id === "string"
            ? ((params.current as Record<string, unknown>).id as string)
            : "current";
        liveText = "";
        liveThinking = "";
        liveStep = 0;
        recentTools = [];
        liveSteers = [];
        activeForkUpdate = onUpdate
          ? (progressText: string) => {
              onUpdate({
                content: [{ type: "text", text: progressText }],
                details: { branches: [], progress: progressText },
              });
            }
          : null;
        pushLiveUpdate();
        updateStatus(ctx);
      }

      try {
        const res = await bridge.executePiFork(toolCallId, params, signal, (progress) => {
          onUpdate?.({
            content: [{ type: "text", text: progress }],
            details: { branches: [], progress },
          });
        });

        const details: ForkToolDetails = {
          branches: res.branches,
          currentBranchName: res.currentBranchName,
          currentReply: res.currentReply,
          joinReason: res.joinReason,
          isError: res.isError,
        };
        return {
          content: [{ type: "text", text: res.text }],
          details,
          isError: res.isError,
          ...(res.terminate ? { terminate: true } : {}),
        };
      } finally {
        currentBranchBusy = false;
        activeForkUpdate = null;
        resetLiveState();
        updateBranchWidget(ctx);
        updateStatus(ctx);
      }
    },
    renderCall: (args, theme: Theme) => {
      return new Text(theme.fg("accent", formatForkCallSummary(args)), 1, 0);
    },
    renderResult: (
      result: AgentToolResult<ForkToolDetails>,
      options: ToolRenderResultOptions,
      theme: Theme,
    ) => {
      const text = contentToString(result.content);
      if (options.isPartial) {
        return new Text(theme.fg("muted", text || "Running branch…"), 1, 0);
      }
      if (result.isError) {
        return new Text(theme.fg("error", text), 1, 0);
      }
      const details = result.details;
      if (details?.currentReply) {
        const header = details.currentBranchName
          ? `**Branch \`${details.currentBranchName}\` merged** (${details.joinReason ?? "done"}):\n\n`
          : "";
        return renderMarkdownOrText(`${header}${details.currentReply}`);
      }
      return new Text(theme.fg("muted", text), 1, 0);
    },
  });

  pi.registerTool<Record<string, unknown>, { isError?: boolean }>({
    name: GRAFT_TOOL_STOP,
    label: "Graft Stop",
    description: CANCEL_TOOL.description,
    promptSnippet: "Stop running detached Graft branches by id",
    parameters: CANCEL_TOOL.inputSchema,
    executionMode: "sequential",
    execute: async (
      toolCallId: string,
      params: Record<string, unknown>,
      _signal,
      _onUpdate,
      ctx: ExtensionToolContext,
    ) => {
      currentCtx = ctx;
      if (!enabled || !bridge) {
        return {
          content: [{ type: "text", text: "Graft is currently disabled." }],
          details: { isError: true },
          isError: true,
        };
      }
      const res = await bridge.executePiStop(toolCallId, params);
      updateBranchWidget(ctx);
      updateStatus(ctx);
      return {
        content: [{ type: "text", text: res.text }],
        details: { isError: res.isError },
        isError: res.isError,
      };
    },
  });

  pi.registerTool<Record<string, unknown>, { query?: string; isError?: boolean }>({
    name: GRAFT_TOOL_SEARCH,
    label: "Graft Search",
    description: SEARCH_TOOL.description,
    promptSnippet: "Full-text search over out-of-view committed Graft history and merged branch outputs",
    parameters: SEARCH_TOOL.inputSchema,
    executionMode: "parallel",
    execute: async (
      toolCallId: string,
      params: Record<string, unknown>,
      _signal,
      _onUpdate,
      ctx: ExtensionToolContext,
    ) => {
      currentCtx = ctx;
      if (!enabled || !bridge) {
        return {
          content: [{ type: "text", text: "Graft is currently disabled." }],
          details: { isError: true },
          isError: true,
        };
      }
      const res = bridge.executePiSearch(toolCallId, params);
      return {
        content: [{ type: "text", text: res.text }],
        details: {
          query: typeof params?.query === "string" ? params.query : undefined,
          isError: res.isError,
        },
        isError: res.isError,
      };
    },
  });

  // ------------------------------------------------------------------ Lifecycle events
  pi.on("session_start", async (_event, ctx) => {
    await teardown();
    currentCtx = ctx;

    const noGraft = pi.getFlag("no-graft");
    enabled = !Boolean(noGraft);

    const dbFlag = pi.getFlag("graft-db");
    const dbOverride = typeof dbFlag === "string" ? dbFlag : undefined;
    const skillsDirFlag = pi.getFlag("graft-skills-dir");
    const skillsDir =
      typeof skillsDirFlag === "string" && skillsDirFlag.trim() ? skillsDirFlag.trim() : null;
    const minSkills = parseMinBranchSkills(pi.getFlag("graft-min-branch-skills"));

    sessionId = ctx.sessionManager?.getSessionId?.() || "default";
    dbPath = projectDbPath(ctx.cwd, dbOverride);
    store = new Store(dbPath);
    provider = new PiModelProvider({
      modelRegistry: ctx.modelRegistry,
      model: ctx.model,
      thinkingLevel: ctx.thinkingLevel ?? pi.getThinkingLevel?.(),
      sessionId,
    });

    const rawActiveTools =
      typeof pi.getActiveTools === "function" ? pi.getActiveTools() : undefined;
    const initialWorkspaceToolNames = rawActiveTools?.filter((t) => !GRAFT_OWN_TOOL_SET.has(t));
    const initialTools = createPiCodingTools(
      ctx.cwd,
      {
        createReadTool,
        createGrepTool,
        createFindTool,
        createLsTool,
        createEditTool,
        createWriteTool,
        createBashTool,
      },
      onToolEvent,
      initialWorkspaceToolNames,
    );
    activeWorkspaceTools = initialTools.map((t) => t.name);

    const agentDir = getAgentDir();
    const isProjectTrusted =
      typeof ctx.isProjectTrusted === "function" ? ctx.isProjectTrusted() : true;
    const settings = typeof pi.getSettings === "function" ? pi.getSettings() : undefined;
    const commands = typeof pi.getCommands === "function" ? pi.getCommands() : [];

    discoveredPiSkills = discoverPiSkills({
      cwd: ctx.cwd,
      agentDir,
      isProjectTrusted,
      settings,
      commands,
      registeredTools: activeWorkspaceTools,
    });

    const seenSkillNames = new Set<string>(
      discoveredPiSkills.catalogSkills.map((s) => s.name),
    );
    extraDirSkills = skillsDir
      ? loadSkills(skillsDir).filter((s) => {
          if (seenSkillNames.has(s.name)) {
            return false;
          }
          seenSkillNames.add(s.name);
          return true;
        })
      : [];

    const skills: Skill[] = [...discoveredPiSkills.catalogSkills, ...extraDirSkills];
    const toolDefs: Record<string, ToolDefinition> = {};
    for (const [name, t] of Object.entries(byName(initialTools))) {
      toolDefs[name] = t.definition();
    }
    const syncedNames = syncSkills(store, toolDefs, skills);
    const catalogSkills = syncedNames.filter((n) => !BUILTIN_SET.has(n));

    baseSystemPrompt =
      typeof ctx.getSystemPrompt === "function" ? stripGraftSection(ctx.getSystemPrompt()) : "";

    host = new Host({
      store,
      provider,
      tools: initialTools,
      baseTools: activeWorkspaceTools,
      allowEmptySkills: true,
      alwaysGrantSearch: true,
      catalogSkills,
      maxSteps: STEP_LIMIT,
      persona: () => baseSystemPrompt,
      seeder: null,
      beforeFork: observeFork,
      minBranchSkillsToFork: minSkills,
      sessionId,
      cwd: ctx.cwd,
      onTextDelta,
      onThinkingDelta,
      onBranchEvent,
    });

    const existing = store.session(sessionId);
    const rootTimeline =
      existing?.root_timeline ?? (sessionId === "default" ? "o" : `${sessionId}:o`);
    const contextId = existing?.context_id ?? store.contextId(sessionId) ?? `pi:${sessionId}`;

    bridge = new PiGraftBridge({
      host,
      rootTimeline,
      contextId,
      onDetachedJoined: (info) => {
        if (!enabled) {
          return;
        }
        const stillPart =
          info.stillRunning.length > 0
            ? ` Still running: ${info.stillRunning.join(", ")}.`
            : "";
        pi.sendMessage(
          {
            customType: "graft-merge",
            content: `Detached branch ${info.branchName} merged (${info.reason}).${stillPart}`,
            display: false,
            details: info,
          },
          { triggerTurn: true, deliverAs: "followUp" },
        );
      },
    });
    await bridge.start();

    if (!enabled) {
      syncActiveGraftTools(false);
    }

    updateStatus(ctx);
  });

  // Strictly intercept steering input ONLY when a `current` branch is actively running so it
  // redirects that branch directly instead of queuing a duplicate steer on `main`. Idle prompts,
  // `followUp`, slash commands, extension inputs, and `main`-level steering pass straight through.
  pi.on("input", (event, ctx): InputEventResult => {
    currentCtx = ctx;
    if (!enabled || event.source === "extension" || event.streamingBehavior !== "steer") {
      return { action: "continue" };
    }
    if (!bridge?.hasActiveCurrentBranch()) {
      return { action: "continue" };
    }
    const text = event.text.trim();
    if (!text) {
      return { action: "continue" };
    }
    const target = bridge.steerCurrentBranch(text);
    if (!target) {
      return { action: "continue" };
    }
    recordLiveSteer(text);
    ctx.ui.notify(`Steered branch ${target.branchName}`, "info");
    return { action: "handled" };
  });

  pi.on("before_agent_start", (event, ctx) => {
    currentCtx = ctx;
    if (!enabled || !bridge || !provider) {
      return;
    }
    if (ctx.model && provider.activeModel !== ctx.model) {
      provider.setModel(ctx.model);
    }
    if (ctx.thinkingLevel !== undefined) {
      provider.setThinkingLevel(ctx.thinkingLevel);
    }

    const cleanPrompt = stripGraftSection(
      event.systemPrompt || (typeof ctx.getSystemPrompt === "function" ? ctx.getSystemPrompt() : ""),
    );
    if (cleanPrompt) {
      baseSystemPrompt = cleanPrompt;
    }

    bridge.ensureViewClosed(false);

    if (event.messageType === "user") {
      const text = (event.prompt ?? "").trim();
      if (text) {
        bridge.recordUserMessage(text);
        store?.setSessionTitle(sessionId, text);
        lastRecordedUserPrompt = text;
      }
    } else if (event.messageType === "custom") {
      recordedMessages.add(event.message);
      recordedCustomKeys.add(customMessageKey(event.message));
      if (!isInternalGraftCustomType(event.message.customType)) {
        const text = contentToString(event.message.content).trim();
        if (text) {
          bridge.recordUserMessage(text);
          store?.setSessionTitle(sessionId, text);
        }
      }
    }

    if (event.systemPromptOptions) {
      event.systemPromptOptions.sections ??= {};
      event.systemPromptOptions.sections.graft = bridge.graftMainSection();
    }
  });

  pi.on("context", (event, ctx) => {
    currentCtx = ctx;
    if (!enabled || !bridge || !store) {
      return;
    }
    if (store.workingView(bridge.rootTimeline).length === 0) {
      return;
    }

    const messages: AgentMessage[] = bridge.renderMainContext(
      ctx.model ?? provider?.activeModel,
    );

    // Preserve any trailing custom messages injected by other extensions (e.g. `pi-goal`
    // reminders returned from `before_agent_start`) that are not already represented in SQLite.
    const incoming = event.messages ?? [];
    let lastNonTrailingIdx = -1;
    for (let i = incoming.length - 1; i >= 0; i--) {
      const role = (incoming[i] as { role?: string })?.role;
      if (role === "assistant" || role === "toolResult") {
        lastNonTrailingIdx = i;
        break;
      }
    }
    for (let i = lastNonTrailingIdx + 1; i < incoming.length; i++) {
      const msg = incoming[i] as unknown as CustomMessage;
      if (msg?.role !== "custom") {
        continue;
      }
      if (isInternalGraftCustomType(msg.customType)) {
        continue;
      }
      if (recordedMessages.has(msg) || recordedCustomKeys.has(customMessageKey(msg))) {
        continue;
      }
      messages.push(msg as unknown as AgentMessage);
    }

    return { messages };
  });

  pi.on("message_end", (event, ctx) => {
    currentCtx = ctx;
    if (!enabled || !bridge) {
      return;
    }
    const msg = event.message as unknown as Record<string, unknown> | undefined;
    if (!msg || typeof msg !== "object") {
      return;
    }
    if (recordedMessages.has(msg)) {
      return;
    }
    recordedMessages.add(msg);

    const role = msg.role;
    if (role === "user") {
      const text = contentToString(msg.content as any).trim();
      if (lastRecordedUserPrompt !== null && text === lastRecordedUserPrompt) {
        lastRecordedUserPrompt = null;
        return;
      }
      if (text) {
        bridge.recordUserMessage(text);
        store?.setSessionTitle(sessionId, text);
      }
      return;
    }

    if (role === "assistant") {
      const assistantMsg = msg as unknown as AssistantMessage;
      const toolCalls = (assistantMsg.content ?? []).filter(
        (b): b is ToolCall => b.type === "toolCall",
      );
      lastAssistantToolCalls =
        toolCalls.length > 0
          ? {
              ids: new Set(toolCalls.map((tc) => tc.id)),
              hasFork: toolCalls.some((tc) => tc.name === GRAFT_TOOL_FORK),
            }
          : null;
      const blocks = fromPiAssistantMessage(assistantMsg);
      if (blocks.length > 0) {
        bridge.recordAssistantMessage(blocks);
      }
      return;
    }

    if (role === "toolResult") {
      const toolCallId = String(msg.toolCallId ?? "");
      const toolName = typeof msg.toolName === "string" ? msg.toolName : undefined;
      if (!toolCallId || bridge.isToolCallHandled(toolCallId)) {
        blockedBesideForkIds.delete(toolCallId);
        return;
      }
      const isBlockedBesideFork = blockedBesideForkIds.delete(toolCallId);
      const text = contentToString(msg.content as any);
      bridge.recordToolResult(
        { id: toolCallId, name: toolName },
        text,
        Boolean(msg.isError),
        isBlockedBesideFork ? "not_run" : "ran",
      );
    }
  });

  pi.on("tool_call", (event, ctx) => {
    currentCtx = ctx;
    if (!enabled || !bridge || event.parentToolCallId) {
      return;
    }
    if (event.toolName === GRAFT_TOOL_FORK || event.toolName === GRAFT_TOOL_STOP) {
      return;
    }

    let hasForkInTurn = false;
    if (lastAssistantToolCalls && lastAssistantToolCalls.ids.has(event.toolCallId)) {
      hasForkInTurn = lastAssistantToolCalls.hasFork;
    } else if (typeof ctx.sessionManager?.getBranch === "function") {
      const entries = ctx.sessionManager.getBranch();
      for (let i = entries.length - 1; i >= 0; i--) {
        const entry = entries[i];
        if (entry.type === "message") {
          const m = (entry as { message?: AssistantMessage }).message;
          if (m?.role === "assistant") {
            const calls = (m.content ?? []).filter((b): b is ToolCall => b.type === "toolCall");
            if (
              calls.some((c) => c.id === event.toolCallId) &&
              calls.some((c) => c.name === GRAFT_TOOL_FORK)
            ) {
              hasForkInTurn = true;
            }
            break;
          }
        }
      }
    }

    if (hasForkInTurn) {
      blockedBesideForkIds.add(event.toolCallId);
      return { block: true, reason: NOT_RUN_BESIDE_BRANCH.text };
    }
  });

  pi.on("agent_end", (_event, ctx) => {
    currentCtx = ctx;
    if (bridge) {
      bridge.ensureViewClosed(false);
    }
    lastRecordedUserPrompt = null;
    currentBranchBusy = false;
    activeForkUpdate = null;
    resetLiveState();
    updateBranchWidget(ctx);
    updateStatus(ctx);
  });

  pi.on("agent_settled", (event, ctx) => {
    currentCtx = ctx;
    if (bridge) {
      bridge.ensureViewClosed(!event.aborted);
    }
    lastRecordedUserPrompt = null;
    currentBranchBusy = false;
    activeForkUpdate = null;
    resetLiveState();
    updateBranchWidget(ctx);
    updateStatus(ctx);
  });

  pi.on("session_before_compact", () => {
    if (enabled) {
      return { cancel: true };
    }
  });

  pi.on("model_select", (event) => {
    provider?.setModel(event.model);
  });

  pi.on("thinking_level_select", (event) => {
    provider?.setThinkingLevel(event.level);
  });

  pi.on("session_shutdown", async () => {
    await teardown();
  });

  // ------------------------------------------------------------------ Skills summary formatting
  function formatLoadedSkillsMarkdown(): string {
    const lines: string[] = [];
    const oneLine = (s: string): string => {
      const collapsed = s.replace(/\s+/g, " ").trim().replace(/\|/g, "\\|");
      return collapsed.length > 120 ? `${collapsed.slice(0, 119)}…` : collapsed;
    };

    lines.push(`**Pi catalog skills (${discoveredPiSkills.modelInvocable.length}):**`);
    if (discoveredPiSkills.modelInvocable.length === 0) {
      lines.push("- *(none)*");
    } else {
      for (const r of discoveredPiSkills.modelInvocable) {
        const toolInfo = r.tools.length > 0 ? ` (${r.tools.join(", ")})` : "";
        lines.push(`- \`${r.name}\`${toolInfo}: ${oneLine(r.description)}`);
      }
    }

    if (discoveredPiSkills.manualOnly.size > 0) {
      lines.push("");
      lines.push(
        `**Manual-only Pi skills (\`/skill:<name>\`) (${discoveredPiSkills.manualOnly.size}):**`,
      );
      for (const r of discoveredPiSkills.manualOnly.values()) {
        lines.push(`- \`/skill:${r.name}\`: ${oneLine(r.description)}`);
      }
    }

    if (extraDirSkills.length > 0) {
      lines.push("");
      lines.push(`**Extra skills (\`--graft-skills-dir\`) (${extraDirSkills.length}):**`);
      for (const s of extraDirSkills) {
        const toolList = s.tools.map((t) => (typeof t === "string" ? t : t.name)).join(", ");
        const toolInfo = toolList ? ` (${toolList})` : "";
        lines.push(`- \`${s.name}\`${toolInfo}: ${oneLine(s.description)}`);
      }
    }

    return lines.join("\n");
  }

  function formatSkillsSummaryCount(): string {
    const piCount = discoveredPiSkills.modelInvocable.length;
    const manualCount = discoveredPiSkills.manualOnly.size;
    const extraCount = extraDirSkills.length;
    const parts = [`${piCount} Pi skill${piCount === 1 ? "" : "s"}`];
    if (manualCount > 0) {
      parts.push(`${manualCount} manual-only`);
    }
    if (extraCount > 0) {
      parts.push(`${extraCount} extra`);
    }
    return parts.join(", ");
  }

  // ------------------------------------------------------------------ Slash commands
  pi.registerCommand("graft", {
    description: "Control Graft mode: /graft [on | off | status | skills]",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      const sub = args.trim().toLowerCase();
      if (sub === "on") {
        enabled = true;
        syncActiveGraftTools(true);
        updateStatus(ctx);
        updateBranchWidget(ctx);
        ctx.ui.notify("Graft mode enabled.", "info");
        return;
      }
      if (sub === "off") {
        enabled = false;
        syncActiveGraftTools(false);
        resetLiveState();
        updateBranchWidget(ctx);
        updateStatus(ctx);
        ctx.ui.notify("Graft mode disabled (using vanilla Pi).", "info");
        return;
      }
      if (sub === "skills") {
        postInfo(formatLoadedSkillsMarkdown());
        return;
      }
      const liveNames = [...activeBranches.values()].map((b) => `${b.name} (${b.mode})`);
      const toolSummary = activeWorkspaceTools.length > 0 ? activeWorkspaceTools.join(", ") : "none";
      const lines = [
        `**Graft:** ${enabled ? "enabled" : "disabled"}`,
        `- **Session:** \`${sessionId}\``,
        `- **Store:** \`${dbPath || "(not started)"}\``,
        `- **Model:** \`${provider ? `${provider.name}:${provider.model}` : "none"}\``,
        `- **Workspace tools:** ${toolSummary}`,
        `- **Graft tools:** ${enabled ? GRAFT_REGISTERED_TOOLS.join(", ") : "inactive"}`,
        `- **Skills:** ${formatSkillsSummaryCount()}`,
        `- **Active branches:** ${liveNames.length > 0 ? liveNames.join(", ") : "none"}`,
      ];
      postInfo(lines.join("\n"));
    },
  });

  pi.registerCommand("branches", {
    description: "Show main and all forked Graft branches in this session",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      if (!store) {
        ctx.ui.notify("Graft store is not initialized.", "warning");
        return;
      }
      postInfo(formatBranches(store, sessionId));
    },
  });

  pi.registerCommand("search", {
    description: "Search committed Graft FTS5 history across sessions (/search <query>)",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      if (!store) {
        ctx.ui.notify("Graft store is not initialized.", "warning");
        return;
      }
      postInfo(formatSearch(store, args, sessionId));
    },
  });

  pi.registerCommand("usage", {
    description: "Show Graft branch token, prompt-cache, and per-role usage stats",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      postInfo(formatUsage(provider));
    },
  });

  pi.registerCommand("sessions", {
    description: "List all Graft sessions stored in this project's SQLite DB",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      if (!store) {
        ctx.ui.notify("Graft store is not initialized.", "warning");
        return;
      }
      postInfo(formatSessions(store, sessionId));
    },
  });

  pi.registerCommand("dump", {
    description: "Dump raw SQLite timelines and turns for this Graft session",
    handler: async (_args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      if (!store) {
        ctx.ui.notify("Graft store is not initialized.", "warning");
        return;
      }
      postInfo(formatDump(store, sessionId));
    },
  });

  pi.registerCommand("stop", {
    description: "Stop active Graft branches (/stop [branch-id...])",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      if (!bridge) {
        ctx.ui.notify("Graft bridge is not initialized.", "warning");
        return;
      }
      const names = args
        .trim()
        .split(/\s+/)
        .filter(Boolean);

      if (names.length === 0) {
        const count = await bridge.stopAllActive();
        if (!ctx.isIdle()) {
          ctx.abort();
        }
        if (count === 0) {
          ctx.ui.notify("No active Graft branches to stop.", "info");
        } else {
          ctx.ui.notify(`Stopped ${count} active Graft branch(es).`, "info");
        }
        return;
      }

      const { stopped, notes } = await bridge.stopNamedDetached(names);
      const parts: string[] = [];
      if (stopped.length > 0) {
        parts.push(`Stopping detached branch(es): ${stopped.map((s) => `\`${s}\``).join(", ")}.`);
      }
      if (notes.length > 0) {
        parts.push(...notes);
      }
      postInfo(parts.join("\n"));
    },
  });
}
