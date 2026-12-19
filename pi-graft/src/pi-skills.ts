/**
 * Pi skill discovery for `pi-graft`.
 *
 * Bridges Pi's skill discovery (`loadSkills` + `pi.getCommands()` for package/agents skills)
 * into Graft's skill catalog, while respecting Pi's project-trust boundary (`isProjectTrusted`)
 * and `disable-model-invocation`.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import {
  loadSkills as loadPiSkillsFromHost,
  type LoadSkillsOptions,
  type LoadSkillsResult,
  type Settings as PiSettings,
  type Skill as PiHostSkill,
  type SlashCommandInfo,
} from "@earendil-works/pi-coding-agent";
import type { Skill } from "./db.js";
import { BUILTIN } from "./skills.js";

export const DEFAULT_PI_REGISTERED_TOOLS: readonly string[] = [
  "read",
  "grep",
  "find",
  "ls",
  "edit",
  "write",
  "bash",
];

export const DEFAULT_RESERVED_SKILL_NAMES: ReadonlySet<string> = new Set<string>([
  ...BUILTIN,
  "search",
]);

export interface PiSkillRecord {
  name: string;
  description: string;
  filePath: string;
  baseDir: string;
  disableModelInvocation: boolean;
  tools: string[];
  /** Full instructions with `Skill file:` / `Skill directory:` header prepended. */
  instructions: string;
  /** Markdown body with YAML frontmatter stripped (no header). */
  body: string;
  /** Ready-to-install Graft `Skill` object. */
  skill: Skill;
  source?: string;
  scope?: string;
}

export interface DiscoverPiSkillsOptions {
  cwd: string;
  agentDir: string;
  isProjectTrusted?: boolean;
  settings?: PiSettings | null;
  commands?: readonly SlashCommandInfo[] | null;
  /** Additional skill paths (files or directories) to pass to Pi's `loadSkills`. */
  extraSkillPaths?: readonly string[];
  /** Tool names available for mapping `allowed-tools` (default: Pi's 7 coding tools). */
  registeredTools?: Iterable<string>;
  /** Skill names that cannot be overridden by discovered Pi skills. */
  reservedNames?: Iterable<string>;
  /** Dependency injection hook for Pi's `loadSkills` (defaults to host export). */
  loadPiSkills?: (options: LoadSkillsOptions) => LoadSkillsResult;
}

export interface DiscoveredPiSkills {
  /** Model-invocable Graft skills (`!disableModelInvocation`), ready to install/sync. */
  catalogSkills: Skill[];
  /** Model-invocable skill records in discovery order. */
  modelInvocable: PiSkillRecord[];
  /** Manual-only skills (`disableModelInvocation === true`), keyed by skill name. */
  manualOnly: Map<string, PiSkillRecord>;
  /** All discovered Pi skills (model-invocable + manual-only), keyed by skill name. */
  allByName: Map<string, PiSkillRecord>;
  /** Names skipped because they collided with reserved Graft built-in skill names. */
  skippedReserved: string[];
}

/**
 * Check whether `targetPath` is located at or inside `dirPath` (resolving symlinks when present).
 */
export function isPathInsideDir(targetPath: string, dirPath: string): boolean {
  const resolvedDir = path.resolve(dirPath);
  const resolvedTarget = path.resolve(targetPath);
  const rel = path.relative(resolvedDir, resolvedTarget);
  if (rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel))) {
    return true;
  }
  try {
    const realDir = fs.realpathSync(resolvedDir);
    const realTarget = fs.realpathSync(resolvedTarget);
    const realRel = path.relative(realDir, realTarget);
    return realRel === "" || (!realRel.startsWith("..") && !path.isAbsolute(realRel));
  } catch {
    return false;
  }
}

function stripBom(text: string): string {
  return text.startsWith("\uFEFF") ? text.slice(1) : text;
}

function unquoteYamlScalar(raw: string): string {
  const s = raw.trim();
  if (s.length >= 2 && ((s[0] === '"' && s[s.length - 1] === '"') || (s[0] === "'" && s[s.length - 1] === "'"))) {
    const inner = s.slice(1, -1);
    if (s[0] === '"') {
      return inner.replace(/\\"/g, '"').replace(/\\\\/g, "\\");
    }
    return inner.replace(/''/g, "'");
  }
  return s;
}

function splitInlineYamlArray(inner: string): string[] {
  const items: string[] = [];
  let cur = "";
  let quote: '"' | "'" | null = null;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (quote !== null) {
      if (ch === "\\" && quote === '"' && i + 1 < inner.length) {
        cur += ch + inner[i + 1];
        i += 1;
        continue;
      }
      if (ch === quote) {
        quote = null;
      }
      cur += ch;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
    } else if (ch === ",") {
      const trimmed = cur.trim();
      if (trimmed) {
        items.push(unquoteYamlScalar(trimmed));
      }
      cur = "";
    } else {
      cur += ch;
    }
  }
  const tail = cur.trim();
  if (tail) {
    items.push(unquoteYamlScalar(tail));
  }
  return items;
}

export interface ParsedSkillDocument {
  frontmatter: Record<string, unknown>;
  body: string;
}

/**
 * Resiliently parse and strip YAML frontmatter from a Pi `SKILL.md` document.
 * Never throws on complex YAML extensions; falls back cleanly to extracting top-level keys.
 */
export function parsePiSkillDocument(raw: string): ParsedSkillDocument {
  const normalized = stripBom(raw).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (!normalized.startsWith("---\n") && normalized !== "---") {
    return { frontmatter: {}, body: normalized.trim() };
  }
  const lines = normalized.split("\n");
  let end = -1;
  for (let i = 1; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (trimmed === "---" || trimmed === "...") {
      end = i;
      break;
    }
  }
  if (end === -1) {
    return { frontmatter: {}, body: normalized.trim() };
  }

  const fmLines = lines.slice(1, end);
  const body = lines.slice(end + 1).join("\n").trim();
  const frontmatter: Record<string, unknown> = {};

  let i = 0;
  while (i < fmLines.length) {
    const line = fmLines[i];
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#") || /^\s/.test(line)) {
      i += 1;
      continue;
    }
    const colonIdx = line.indexOf(":");
    if (colonIdx === -1) {
      i += 1;
      continue;
    }
    const key = line.slice(0, colonIdx).trim();
    const rawVal = line.slice(colonIdx + 1).trim();
    i += 1;

    if (rawVal === "|" || rawVal === ">" || rawVal === "|-" || rawVal === ">-") {
      const block: string[] = [];
      while (i < fmLines.length && (!fmLines[i].trim() || /^\s/.test(fmLines[i]))) {
        block.push(fmLines[i].trim());
        i += 1;
      }
      frontmatter[key] = block.join(rawVal.startsWith("|") ? "\n" : " ").trim();
    } else if (rawVal.startsWith("[") && rawVal.endsWith("]")) {
      frontmatter[key] = splitInlineYamlArray(rawVal.slice(1, -1));
    } else if (rawVal !== "") {
      const lower = rawVal.toLowerCase();
      if (lower === "true") {
        frontmatter[key] = true;
      } else if (lower === "false") {
        frontmatter[key] = false;
      } else {
        frontmatter[key] = unquoteYamlScalar(rawVal);
      }
    } else {
      const listItems: string[] = [];
      let sawList = false;
      while (i < fmLines.length) {
        const nxt = fmLines[i];
        const nxtTrim = nxt.trim();
        if (!nxtTrim || nxtTrim.startsWith("#")) {
          i += 1;
          continue;
        }
        if (!/^\s/.test(nxt)) {
          break;
        }
        if (nxtTrim.startsWith("- ")) {
          sawList = true;
          listItems.push(unquoteYamlScalar(nxtTrim.slice(2)));
        }
        i += 1;
      }
      if (sawList) {
        frontmatter[key] = listItems;
      }
    }
  }

  return { frontmatter, body };
}

/**
 * Parse `allowed-tools` frontmatter (space/comma-separated string or YAML array) and map any
 * matching names case-insensitively against `registeredTools`. Unrecognized names are ignored.
 */
export function parseAllowedTools(
  rawAllowedTools: unknown,
  registeredTools: Iterable<string> = DEFAULT_PI_REGISTERED_TOOLS,
): string[] {
  if (rawAllowedTools === undefined || rawAllowedTools === null) {
    return [];
  }
  const canonicalByLower = new Map<string, string>();
  for (const name of registeredTools) {
    canonicalByLower.set(name.toLowerCase(), name);
  }

  let rawTokens: string[];
  if (typeof rawAllowedTools === "string") {
    rawTokens = rawAllowedTools
      .split(/[\s,]+/)
      .map((t) => t.trim())
      .filter(Boolean);
  } else if (Array.isArray(rawAllowedTools)) {
    rawTokens = rawAllowedTools
      .filter((t): t is string => typeof t === "string")
      .flatMap((t) => t.split(/[\s,]+/))
      .map((t) => t.trim())
      .filter(Boolean);
  } else {
    return [];
  }

  const mapped: string[] = [];
  const seen = new Set<string>();
  for (const token of rawTokens) {
    // Support both plain names ("Bash") and scoped patterns ("Bash(git:*)")
    const base = token.includes("(") ? token.slice(0, token.indexOf("(")).trim() : token;
    const match = canonicalByLower.get(base.toLowerCase());
    if (match && !seen.has(match)) {
      seen.add(match);
      mapped.push(match);
    }
  }
  return mapped;
}

/**
 * Extract configured skill paths from Pi's effective settings (`settings.skills`).
 */
export function extractSettingsSkillPaths(settings?: PiSettings | null): string[] {
  const raw = settings?.skills;
  if (!raw) {
    return [];
  }
  let entries: unknown[];
  if (Array.isArray(raw)) {
    entries = raw;
  } else if (typeof raw === "object" && Array.isArray(raw.customDirectories)) {
    entries = raw.customDirectories;
  } else {
    return [];
  }
  return entries
    .filter((entry): entry is string => typeof entry === "string")
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0 && !entry.startsWith("-") && !entry.startsWith("!"));
}

function buildSkillRecord(
  meta: {
    name: string;
    description: string;
    filePath: string;
    baseDir: string;
    disableModelInvocation?: boolean;
    source?: string;
    scope?: string;
  },
  registeredTools: Iterable<string>,
): PiSkillRecord | null {
  let rawContent: string;
  try {
    rawContent = fs.readFileSync(meta.filePath, "utf8");
  } catch {
    return null;
  }
  const { frontmatter, body } = parsePiSkillDocument(rawContent);
  const name =
    meta.name.trim() ||
    (typeof frontmatter.name === "string" && frontmatter.name.trim()) ||
    path.basename(meta.baseDir);
  if (!name) {
    return null;
  }
  const description =
    meta.description.trim() ||
    (typeof frontmatter.description === "string" ? frontmatter.description.trim() : "") ||
    `Pi skill ${name}`;

  const disableModelInvocation =
    meta.disableModelInvocation === true || frontmatter["disable-model-invocation"] === true;

  const tools = parseAllowedTools(frontmatter["allowed-tools"], registeredTools);
  const header = `Skill file: ${meta.filePath}\nSkill directory: ${meta.baseDir}\n\n`;
  const instructions = `${header}${body}`;

  const skill: Skill = {
    name,
    description,
    instructions,
    tools,
    parent: null,
  };

  return {
    name,
    description,
    filePath: meta.filePath,
    baseDir: meta.baseDir,
    disableModelInvocation,
    tools,
    instructions,
    body,
    skill,
    source: meta.source,
    scope: meta.scope,
  };
}

/**
 * Discover all Pi skills from Pi's `loadSkills` and `pi.getCommands()`, returning Graft-ready
 * model-invocable skills plus a map of manual-only (`/skill:<name>`) skills.
 */
export function discoverPiSkills(options: DiscoverPiSkillsOptions): DiscoveredPiSkills {
  const isProjectTrusted = options.isProjectTrusted ?? true;
  const registeredTools = options.registeredTools ?? DEFAULT_PI_REGISTERED_TOOLS;
  const reserved = options.reservedNames
    ? new Set(options.reservedNames)
    : DEFAULT_RESERVED_SKILL_NAMES;
  const loadSkillsFn = options.loadPiSkills ?? loadPiSkillsFromHost;

  const skillPaths: string[] = [];
  const seenSkillPaths = new Set<string>();
  for (const p of [...extractSettingsSkillPaths(options.settings), ...(options.extraSkillPaths ?? [])]) {
    if (!seenSkillPaths.has(p)) {
      seenSkillPaths.add(p);
      skillPaths.push(p);
    }
  }

  const modelInvocable: PiSkillRecord[] = [];
  const manualOnly = new Map<string, PiSkillRecord>();
  const allByName = new Map<string, PiSkillRecord>();
  const skippedReserved: string[] = [];
  const skippedReservedSet = new Set<string>();

  const considerCandidate = (candidate: {
    name: string;
    description: string;
    filePath: string;
    baseDir: string;
    disableModelInvocation?: boolean;
    source?: string;
    scope?: string;
  }): void => {
    const name = candidate.name.trim();
    if (!name) {
      return;
    }
    if (!isProjectTrusted) {
      if (candidate.scope === "project" || isPathInsideDir(candidate.filePath, options.cwd)) {
        return;
      }
    }
    if (reserved.has(name)) {
      if (!skippedReservedSet.has(name)) {
        skippedReservedSet.add(name);
        skippedReserved.push(name);
      }
      return;
    }
    if (allByName.has(name)) {
      // First discovered wins (matches Pi's collision rule).
      return;
    }
    const record = buildSkillRecord(candidate, registeredTools);
    if (!record) {
      return;
    }
    allByName.set(record.name, record);
    if (record.disableModelInvocation) {
      manualOnly.set(record.name, record);
    } else {
      modelInvocable.push(record);
    }
  };

  // 1. Load via Pi's own loadSkills({ cwd, agentDir, skillPaths, includeDefaults: true })
  let hostSkills: PiHostSkill[] = [];
  try {
    const res = loadSkillsFn({
      cwd: options.cwd,
      agentDir: options.agentDir,
      skillPaths,
      includeDefaults: true,
    });
    hostSkills = res?.skills ?? [];
  } catch {
    hostSkills = [];
  }

  for (const s of hostSkills) {
    considerCandidate({
      name: s.name,
      description: s.description,
      filePath: s.filePath,
      baseDir: s.baseDir || path.dirname(s.filePath),
      disableModelInvocation: s.disableModelInvocation,
      source: s.sourceInfo?.source,
      scope: s.sourceInfo?.scope,
    });
  }

  // 2. Inspect pi.getCommands() for skill commands (catches package skills, ~/.agents/skills, etc.)
  for (const cmd of options.commands ?? []) {
    if (cmd.source !== "skill") {
      continue;
    }
    const filePath = cmd.sourceInfo?.path;
    if (!filePath || typeof filePath !== "string") {
      continue;
    }
    try {
      if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
        continue;
      }
    } catch {
      continue;
    }
    const skillName = cmd.name.startsWith("skill:") ? cmd.name.slice("skill:".length) : cmd.name;
    considerCandidate({
      name: skillName,
      description: cmd.description ?? "",
      filePath,
      baseDir: path.dirname(filePath),
      source: cmd.sourceInfo?.source,
      scope: cmd.sourceInfo?.scope,
    });
  }

  return {
    catalogSkills: modelInvocable.map((r) => r.skill),
    modelInvocable,
    manualOnly,
    allByName,
    skippedReserved,
  };
}

/**
 * Parse a `/skill:<name> [args]` slash invocation. Returns `null` if the input is not a skill command.
 */
export function parseSkillInvocation(text: string): { name: string; args: string } | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith("/skill:")) {
    return null;
  }
  const rest = trimmed.slice("/skill:".length);
  const wsMatch = /\s/.exec(rest);
  if (!wsMatch) {
    const name = rest.trim();
    return name ? { name, args: "" } : null;
  }
  const name = rest.slice(0, wsMatch.index).trim();
  const args = rest.slice(wsMatch.index + 1).trim();
  return name ? { name, args } : null;
}

/**
 * Format a `/skill:<name> [args]` invocation into the user prompt sent into Graft.
 * - For catalog skills (`!disableModelInvocation`), instructs Graft to fork using that skill.
 * - For manual-only skills (`disableModelInvocation === true`), inlines the full skill block
 *   directly alongside the user's arguments.
 */
export function formatSkillInvocationPrompt(record: PiSkillRecord, args: string): string {
  if (!record.disableModelInvocation) {
    const taskPart = args ? `\n\nRequest: ${args}` : "";
    return (
      `Use the \`${record.name}\` skill from your skill catalog to handle this request ` +
      `(call \`graft_fork\` with \`skills: ["${record.name}"]\`).${taskPart}`
    );
  }
  const skillBlock =
    `<skill name="${record.name}" location="${record.filePath}">\n` +
    `Skill file: ${record.filePath}\n` +
    `Skill directory: ${record.baseDir}\n\n` +
    `${record.body}\n` +
    `</skill>`;
  return args ? `${skillBlock}\n\n${args}` : skillBlock;
}
