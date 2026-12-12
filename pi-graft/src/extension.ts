/**
 * Pi Coding Agent Extension for Graft (`pi -e ./pi-graft`).
 *
 * Co-exists with Pi without altering Pi's system prompt or active tools: intercepts user prompts
 * via `pi.on("input")` (`{ action: "handled" }`) and routes them through `GraftAgent` backed by
 * Pi's live `ctx.getSystemPrompt()`, Pi's active tools (`pi.getActiveTools()`), Pi's
 * `ModelRegistry.streamSimple` (`PiModelProvider`), Pi's discovered skills, and a project-local
 * SQLite store (`<cwd>/.graft/sessions.db`).
 */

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
  type ExtensionAPI,
  type ExtensionCommandContext,
  type ExtensionContext,
  type InputEventResult,
  type Theme,
} from "@earendil-works/pi-coding-agent";
import { Markdown, Text, type Component } from "@earendil-works/pi-tui";
import * as a2a from "./a2a.js";
import { GraftAgent, HarnessError, userMessage } from "./agent.js";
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
import type {
  BranchLifecycleEvent,
  ForkContext,
  TextDeltaEvent,
  ThinkingDeltaEvent,
} from "./harness.js";
import {
  discoverPiSkills,
  formatSkillInvocationPrompt,
  parseSkillInvocation,
  type DiscoveredPiSkills,
} from "./pi-skills.js";
import { PiModelProvider } from "./providers.js";
import { MIN_BRANCH_SKILLS_TO_FORK, loadSkills } from "./skills.js";

/**
 * The model steps one turn of a timeline may take: none for main and a current branch (the user is
 * there to stop them, as with Pi's own agent), and none for a detached branch unless its fork entry
 * gives `steps`.
 */
export const STEP_LIMIT = Number.POSITIVE_INFINITY;

export interface ActiveBranchInfo {
  timeline: string;
  name: string;
  mode: "current" | "detached";
  skills: string[];
  activeTool?: string;
}

export interface ActivityDetails {
  summary: string;
  lines: string[];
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

function contentToString(content: string | Array<{ type: string; text?: string }>): string {
  if (typeof content === "string") {
    return content;
  }
  return content
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text!)
    .join("\n");
}

export default function graftExtension(pi: ExtensionAPI): void {
  // ------------------------------------------------------------------ CLI flags
  pi.registerFlag("no-graft", {
    type: "boolean",
    default: false,
    description: "Start Pi with Graft takeover disabled (toggle later with /graft on)",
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

  // ------------------------------------------------------------------ Custom message renderers
  pi.registerMessageRenderer("graft-user", (message, _options, theme: Theme) => {
    const text = contentToString(message.content);
    return new Text(theme.fg("accent", "› ") + text, 1, 0);
  });

  pi.registerMessageRenderer("graft-reply", (message) => {
    const text = contentToString(message.content);
    return renderMarkdownOrText(text);
  });

  pi.registerMessageRenderer("graft-info", (message) => {
    const text = contentToString(message.content);
    return renderMarkdownOrText(text);
  });

  pi.registerMessageRenderer<ActivityDetails>("graft-activity", (message, options, theme: Theme) => {
    const details = message.details;
    const summary = details?.summary || contentToString(message.content);
    if (!options.expanded) {
      const hint = options.keyHint ? ` (${options.keyHint("expandTools", "expand")})` : "";
      return new Text(theme.fg("muted", `↳ ${summary}${hint}`), 1, 0);
    }
    const lines = details?.lines?.length ? details.lines : [summary];
    return new Text(lines.map((l) => theme.fg("muted", `  ${l}`)).join("\n"), 1, 0);
  });

  // ------------------------------------------------------------------ Session state
  let enabled = true;
  let store: Store | null = null;
  let provider: PiModelProvider | null = null;
  let agent: GraftAgent | null = null;
  let currentCtx: ExtensionContext | null = null;
  let dbPath = "";
  let sessionId = "default";
  let unsubTerminalInput: (() => void) | null = null;
  let discoveredPiSkills: DiscoveredPiSkills = {
    catalogSkills: [],
    modelInvocable: [],
    manualOnly: new Map(),
    allByName: new Map(),
    skippedReserved: [],
  };
  let extraDirSkills: Skill[] = [];
  let activeToolNames: string[] = [];

  let foregroundBusy = false;
  let activeTaskId: string | null = null;
  let openTaskId: string | null = null;
  let liveText = "";
  let liveThinking = "";
  let liveStep = 0;
  let liveLabel = "main";
  let recentTools: Array<{
    id: string;
    summary: string;
    status: "running" | "ok" | "err";
    durationMs?: number;
  }> = [];
  const activeBranches = new Map<string, ActiveBranchInfo>();
  const seenMessageIds = new Set<string>();
  const watchingTaskIds = new Set<string>();
  let activityBuffer: string[] = [];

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
    if (foregroundBusy) {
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
    if (!enabled || activeBranches.size === 0) {
      target.ui.setWidget("graft-branches", undefined);
      return;
    }
    const lines: string[] = ["Graft branches:"];
    for (const b of activeBranches.values()) {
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

  function updateLiveWidget(ctx?: ExtensionContext | null): void {
    const target = ctx ?? currentCtx;
    if (!target) {
      return;
    }
    if (!enabled || (!foregroundBusy && !liveText)) {
      target.ui.setWidget("graft-live", undefined);
      return;
    }
    const stepPart = liveStep > 0 ? ` · step ${liveStep}` : "";
    const header = `[graft:${liveLabel}${stepPart}]${activeTaskId ? " (Esc to cancel)" : ""}`;
    if (liveText.trim()) {
      const tail = liveText.split("\n").slice(-16);
      target.ui.setWidget("graft-live", [header, ...tail], { placement: "aboveEditor" });
      return;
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
    target.ui.setWidget("graft-live", lines, { placement: "aboveEditor" });
  }

  function clearLiveWidget(ctx?: ExtensionContext | null): void {
    liveText = "";
    liveThinking = "";
    liveStep = 0;
    recentTools = [];
    const target = ctx ?? currentCtx;
    target?.ui.setWidget("graft-live", undefined);
  }

  function flushActivity(): void {
    if (activityBuffer.length === 0) {
      return;
    }
    const lines = [...activityBuffer];
    activityBuffer = [];
    const summary =
      lines.length === 1
        ? lines[0]
        : `${lines[0]} (+${lines.length - 1} more branch/tool event${lines.length - 1 === 1 ? "" : "s"})`;
    pi.sendMessage<ActivityDetails>(
      {
        customType: "graft-activity",
        content: summary,
        display: true,
        details: { summary, lines },
      },
      { triggerTurn: false },
    );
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

  function postReply(text: string, taskId?: string): void {
    if (!text) {
      return;
    }
    flushActivity();
    pi.sendMessage(
      {
        customType: "graft-reply",
        content: text,
        display: true,
        details: taskId ? { taskId } : undefined,
      },
      { triggerTurn: false },
    );
  }

  // ------------------------------------------------------------------ Observers
  function onToolEvent(ev: ToolActivityEvent): void {
    const branchInfo = activeBranches.get(ev.branch);
    const isDetached = branchInfo?.mode === "detached";
    const label = ev.branchName || (ev.branch === agent?.rootTimeline ? "main" : ev.branch);
    if (ev.phase === "start") {
      if (branchInfo) {
        branchInfo.activeTool = ev.summary;
      }
      if (!isDetached) {
        recordRecentTool("start", ev.toolUseId, ev.summary);
        updateLiveWidget();
      }
      updateBranchWidget();
    } else {
      if (branchInfo && branchInfo.activeTool === ev.summary) {
        branchInfo.activeTool = undefined;
      }
      const statusMark = ev.isError ? "err" : "ok";
      const dur = ev.durationMs !== undefined ? ` (${ev.durationMs}ms)` : "";
      activityBuffer.push(`[${label}] ${ev.summary} -> ${statusMark}${dur}`);
      if (!isDetached) {
        recordRecentTool("end", ev.toolUseId, ev.summary, ev.isError, ev.durationMs);
        updateLiveWidget();
      }
      updateBranchWidget();
    }
  }

  function onTextDelta(ev: TextDeltaEvent): void {
    if (ev.kind === "background") {
      return;
    }
    liveLabel = ev.branchName || (ev.kind === "original" ? "main" : ev.timeline);
    liveText += ev.delta;
    updateLiveWidget();
  }

  function onThinkingDelta(ev: ThinkingDeltaEvent): void {
    if (ev.kind === "background") {
      return;
    }
    liveLabel = ev.branchName || (ev.kind === "original" ? "main" : ev.timeline);
    liveThinking += ev.delta;
    updateLiveWidget();
  }

  function onBranchEvent(ev: BranchLifecycleEvent): void {
    if (ev.type === "fork_committed" && ev.timeline) {
      const mode: "current" | "detached" = ev.focus ? "current" : "detached";
      const name = ev.branchName || ev.timeline;
      const skills = ev.skills ?? [];
      activeBranches.set(ev.timeline, {
        timeline: ev.timeline,
        name,
        mode,
        skills,
      });
      const modeDesc = skills.length > 0 ? `${mode}: ${skills.join(", ")}` : mode;
      activityBuffer.push(`fork -> ${name} (${modeDesc})`);
      flushActivity();
      updateBranchWidget();
      updateStatus();
    } else if (ev.type === "branch_joined" && ev.timeline) {
      const existing = activeBranches.get(ev.timeline);
      const name = ev.branchName || existing?.name || ev.timeline;
      activeBranches.delete(ev.timeline);
      activityBuffer.push(`merge <- ${name} (${ev.reason ?? "done"})`);
      flushActivity();
      updateBranchWidget();
      updateStatus();
    } else if (ev.type === "model_call_start" && ev.kind !== "background") {
      if (activityBuffer.length > 0) {
        flushActivity();
      }
      liveLabel = ev.branchName || (ev.kind === "original" ? "main" : ev.timeline || "main");
      liveStep = typeof ev.step === "number" && ev.step > 0 ? ev.step : liveStep + 1;
      liveText = "";
      liveThinking = "";
      updateLiveWidget();
    } else if (ev.type === "tool_activity" && ev.timeline && ev.phase && ev.summary) {
      const branchInfo = activeBranches.get(ev.timeline);
      const isDetached = ev.kind === "background" || branchInfo?.mode === "detached";
      const label = ev.branchName || (ev.kind === "original" ? "main" : ev.timeline);
      const toolId = `${ev.timeline}:${ev.tool ?? "tool"}:${ev.summary}`;
      if (ev.phase === "start") {
        if (branchInfo) {
          branchInfo.activeTool = ev.summary;
        }
        if (!isDetached) {
          recordRecentTool("start", toolId, ev.summary);
          updateLiveWidget();
        }
        updateBranchWidget();
      } else {
        if (branchInfo && branchInfo.activeTool === ev.summary) {
          branchInfo.activeTool = undefined;
        }
        const statusMark = ev.isError ? "err" : "ok";
        const dur = ev.durationMs !== undefined ? ` (${ev.durationMs}ms)` : "";
        activityBuffer.push(`[${label}] ${ev.summary} -> ${statusMark}${dur}`);
        if (!isDetached) {
          recordRecentTool("end", toolId, ev.summary, ev.isError, ev.durationMs);
          updateLiveWidget();
        }
        updateBranchWidget();
      }
    }
  }

  function observeFork(_ctx: ForkContext): null {
    return null;
  }

  // ------------------------------------------------------------------ Background task watcher
  function ensureBackgroundWatcher(taskId: string, ctx: ExtensionContext): void {
    if (!agent || watchingTaskIds.has(taskId)) {
      return;
    }
    const activeAgent = agent;
    watchingTaskIds.add(taskId);

    void (async () => {
      try {
        for await (const ev of activeAgent.subscribe({ id: taskId })) {
          if (ev.task) {
            for (const m of ev.task.history) {
              if (m.role === a2a.ROLE_AGENT && !seenMessageIds.has(m.messageId)) {
                seenMessageIds.add(m.messageId);
                if (m.text) {
                  postReply(m.text, taskId);
                }
              }
            }
            continue;
          }
          const upd = ev.statusUpdate;
          if (!upd) {
            continue;
          }
          const msg = upd.status.message;
          if (msg && msg.role === a2a.ROLE_AGENT && !seenMessageIds.has(msg.messageId)) {
            seenMessageIds.add(msg.messageId);
            if (!foregroundBusy) {
              clearLiveWidget(ctx);
            }
            if (msg.text) {
              postReply(msg.text, taskId);
            }
          }
          if (a2a.TERMINAL.has(upd.status.state)) {
            if (openTaskId === taskId) {
              openTaskId = null;
            }
            if (activeTaskId === taskId) {
              activeTaskId = null;
            }
            clearLiveWidget(ctx);
            flushActivity();
            updateBranchWidget(ctx);
            updateStatus(ctx);
            break;
          }
        }
      } catch (err) {
        if (err instanceof HarnessError) {
          postReply(err.message, taskId);
        }
        // UnsupportedOperation when agent closes or task already terminal is expected.
      } finally {
        watchingTaskIds.delete(taskId);
        if (openTaskId === taskId) {
          try {
            const t = activeAgent.getTask({ id: taskId });
            if (a2a.TERMINAL.has(t.status.state)) {
              openTaskId = null;
            }
          } catch {
            openTaskId = null;
          }
        }
        if (!foregroundBusy) {
          clearLiveWidget(ctx);
        }
        updateBranchWidget(ctx);
        updateStatus(ctx);
      }
    })();
  }

  // ------------------------------------------------------------------ Cleanup
  async function teardown(): Promise<void> {
    if (unsubTerminalInput) {
      unsubTerminalInput();
      unsubTerminalInput = null;
    }
    const prevAgent = agent;
    const prevStore = store;
    agent = null;
    store = null;
    provider = null;
    foregroundBusy = false;
    activeTaskId = null;
    openTaskId = null;
    activeBranches.clear();
    watchingTaskIds.clear();
    activityBuffer = [];
    discoveredPiSkills = {
      catalogSkills: [],
      modelInvocable: [],
      manualOnly: new Map(),
      allByName: new Map(),
      skippedReserved: [],
    };
    extraDirSkills = [];
    activeToolNames = [];
    clearLiveWidget();
    updateBranchWidget();
    currentCtx?.ui.setStatus("graft", undefined);

    if (prevAgent) {
      try {
        await prevAgent.close();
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

    const piActiveTools =
      typeof pi.getActiveTools === "function" ? pi.getActiveTools() : undefined;
    const tools = createPiCodingTools(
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
      piActiveTools,
    );
    activeToolNames = tools.map((t) => t.name);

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
      registeredTools: activeToolNames,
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

    const skills: Skill[] = [
      ...discoveredPiSkills.catalogSkills,
      ...extraDirSkills,
    ];

    agent = new GraftAgent(store, provider, {
      tools,
      config: {
        persona: () => {
          const liveCtx = currentCtx ?? ctx;
          return typeof liveCtx.getSystemPrompt === "function"
            ? liveCtx.getSystemPrompt()
            : "";
        },
        baseTools: activeToolNames,
        allowEmptySkills: true,
        skills,
        maxSteps: STEP_LIMIT,
        seeder: null,
        beforeFork: observeFork,
        minBranchSkillsToFork: minSkills,
        sessionId,
        cwd: ctx.cwd,
        onTextDelta,
        onThinkingDelta,
        onBranchEvent,
      },
    });
    await agent.start();

    if (ctx.hasUI && typeof ctx.ui.onTerminalInput === "function") {
      unsubTerminalInput = ctx.ui.onTerminalInput((data: string) => {
        if (data === "\x1b" && enabled && agent && (foregroundBusy || activeTaskId)) {
          const targetId = activeTaskId ?? openTaskId;
          if (targetId) {
            ctx.ui.notify("Cancelling active Graft task…", "warning");
            void agent.cancelTask({ id: targetId }).catch(() => {});
            return { consume: true };
          }
        }
        return undefined;
      });
    }

    updateStatus(ctx);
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

  // ------------------------------------------------------------------ Option B input interception
  pi.on("input", async (event, ctx): Promise<InputEventResult> => {
    currentCtx = ctx;
    if (!enabled || event.source === "extension") {
      return { action: "continue" };
    }
    const text = event.text.trim();
    if (!text) {
      return { action: "continue" };
    }
    let promptText = text;
    if (text.startsWith("/")) {
      const skillInv = parseSkillInvocation(text);
      if (!skillInv) {
        return { action: "continue" };
      }
      const record = discoveredPiSkills.allByName.get(skillInv.name);
      if (!record) {
        return { action: "continue" };
      }
      promptText = formatSkillInvocationPrompt(record, skillInv.args);
    }
    if (!agent || !provider) {
      ctx.ui.notify("Graft session is not initialized yet.", "warning");
      return { action: "continue" };
    }
    if (ctx.model && provider.activeModel !== ctx.model) {
      provider.setModel(ctx.model);
    }

    // Echo the user's message into Pi's chat transcript because returning "handled" suppresses Pi's own loop.
    pi.sendMessage(
      {
        customType: "graft-user",
        content: text,
        display: true,
      },
      { triggerTurn: false },
    );

    const followUpTaskId = openTaskId;
    foregroundBusy = true;
    activeTaskId = followUpTaskId;
    liveLabel = "main";
    liveText = "";
    liveThinking = "";
    liveStep = 0;
    recentTools = [];
    updateLiveWidget(ctx);
    updateStatus(ctx);

    try {
      let streamTaskId: string | null = followUpTaskId;
      for await (const ev of agent.stream(
        userMessage(promptText, {
          taskId: followUpTaskId ?? undefined,
          contextId: agent.contextId,
        }),
      )) {
        if (ev.task) {
          streamTaskId = ev.task.id;
          if (!a2a.TERMINAL.has(ev.task.status.state)) {
            activeTaskId = ev.task.id;
            updateLiveWidget(ctx);
          }
          for (const m of ev.task.history) {
            if (m.role === a2a.ROLE_AGENT && !seenMessageIds.has(m.messageId)) {
              seenMessageIds.add(m.messageId);
              if (m.text) {
                postReply(m.text, ev.task.id);
              }
            }
          }
          if (ev.task.status.state === a2a.INPUT_REQUIRED) {
            openTaskId = ev.task.id;
            activeTaskId = ev.task.id;
            ensureBackgroundWatcher(ev.task.id, ctx);
            break;
          }
          if (a2a.TERMINAL.has(ev.task.status.state)) {
            if (openTaskId === ev.task.id) {
              openTaskId = null;
            }
            if (activeTaskId === ev.task.id) {
              activeTaskId = null;
            }
            break;
          }
          continue;
        }

        const upd = ev.statusUpdate;
        if (!upd) {
          continue;
        }
        const tid = upd.taskId || streamTaskId;
        const msg = upd.status.message;
        if (msg && msg.role === a2a.ROLE_AGENT && !seenMessageIds.has(msg.messageId)) {
          seenMessageIds.add(msg.messageId);
          liveText = "";
          if (msg.text) {
            postReply(msg.text, tid ?? undefined);
          }
          updateLiveWidget(ctx);
        }

        if (upd.status.state === a2a.INPUT_REQUIRED && tid) {
          openTaskId = tid;
          activeTaskId = tid;
          ensureBackgroundWatcher(tid, ctx);
          break;
        }
        if (a2a.TERMINAL.has(upd.status.state)) {
          if (tid && openTaskId === tid) {
            openTaskId = null;
          }
          if (!tid || activeTaskId === tid) {
            activeTaskId = null;
          }
          break;
        }
      }
    } catch (err) {
      if (activeTaskId && activeTaskId !== openTaskId) {
        activeTaskId = null;
      }
      const message = err instanceof Error ? err.message : String(err);
      if (err instanceof HarnessError) {
        postReply(message);
      } else {
        ctx.ui.notify(`Graft error: ${message}`, "error");
        postInfo(`**Graft error:** ${message}`);
      }
    } finally {
      foregroundBusy = false;
      clearLiveWidget(ctx);
      flushActivity();
      updateBranchWidget(ctx);
      updateStatus(ctx);
    }

    return { action: "handled" };
  });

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
    description: "Control Graft takeover mode: /graft [on | off | status | skills]",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      const sub = args.trim().toLowerCase();
      if (sub === "on") {
        enabled = true;
        updateStatus(ctx);
        updateBranchWidget(ctx);
        ctx.ui.notify("Graft mode enabled.", "info");
        return;
      }
      if (sub === "off") {
        enabled = false;
        clearLiveWidget(ctx);
        updateBranchWidget(ctx);
        updateStatus(ctx);
        ctx.ui.notify("Graft mode disabled (using standard Pi agent loop).", "info");
        return;
      }
      if (sub === "skills") {
        postInfo(formatLoadedSkillsMarkdown());
        return;
      }
      const liveNames = [...activeBranches.values()].map((b) => `${b.name} (${b.mode})`);
      const toolSummary = activeToolNames.length > 0 ? activeToolNames.join(", ") : "none";
      const lines = [
        `**Graft:** ${enabled ? "enabled" : "disabled"}`,
        `- **Session:** \`${sessionId}\``,
        `- **Store:** \`${dbPath || "(not started)"}\``,
        `- **Model:** \`${provider ? `${provider.name}:${provider.model}` : "none"}\``,
        `- **Tools:** ${toolSummary}`,
        `- **Skills:** ${formatSkillsSummaryCount()}`,
        `- **Open task:** ${openTaskId ? `\`${openTaskId}\`` : "none"}`,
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
    description: "Show Graft token, prompt-cache, and per-role usage stats",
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
    description: "Cancel active Graft task or stop named detached branches (/stop [branch-id...])",
    handler: async (args: string, ctx: ExtensionCommandContext) => {
      currentCtx = ctx;
      if (!agent || !store) {
        ctx.ui.notify("Graft agent is not initialized.", "warning");
        return;
      }
      const names = args
        .trim()
        .split(/\s+/)
        .filter(Boolean);

      if (names.length === 0) {
        const targetId = activeTaskId ?? openTaskId;
        if (!targetId) {
          ctx.ui.notify("No active Graft task to stop.", "info");
          return;
        }
        try {
          await agent.cancelTask({ id: targetId });
          ctx.ui.notify(`Cancelled Graft task ${targetId}.`, "info");
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          ctx.ui.notify(`Could not cancel task: ${msg}`, "warning");
        }
        return;
      }

      const stopped: string[] = [];
      const notes: string[] = [];
      for (const name of names) {
        const tl = store.timelineNamed(name, sessionId);
        if (!tl) {
          notes.push(`\`${name}\`: no such branch`);
          continue;
        }
        const info = activeBranches.get(tl);
        if (!info || info.mode !== "detached") {
          notes.push(`\`${name}\`: not a running detached branch`);
          continue;
        }
        try {
          agent.host.machines.post(tl, "cancel");
          stopped.push(name);
        } catch (err) {
          notes.push(`\`${name}\`: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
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
