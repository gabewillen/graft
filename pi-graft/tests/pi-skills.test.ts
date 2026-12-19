import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { LoadSkillsOptions, Skill as PiHostSkill, SlashCommandInfo } from "@earendil-works/pi-coding-agent";

// Mock peer dependency `@earendil-works/pi-coding-agent` (provided at runtime by Pi)
vi.mock("@earendil-works/pi-coding-agent", () => ({
  loadSkills: () => ({ skills: [], diagnostics: [] }),
}));

import { GraftAgent, userMessage } from "../src/agent.js";
import { createPiCodingTools } from "../src/coding.js";
import { Store, type Skill } from "../src/db.js";
import {
  DEFAULT_RESERVED_SKILL_NAMES,
  discoverPiSkills,
  formatSkillInvocationPrompt,
  parseAllowedTools,
  parsePiSkillDocument,
  parseSkillInvocation,
} from "../src/pi-skills.js";
import { FakeProvider } from "../src/providers.js";
import { install, syncSkills } from "../src/skills.js";
import { CallToolResult, GraftTool, type ToolDefinition } from "../src/tools.js";

const cleanupDirs: string[] = [];

function makeTempDir(prefix = "pi-graft-piskills-"): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  cleanupDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (cleanupDirs.length > 0) {
    const dir = cleanupDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

function writeSkillFile(dir: string, name: string, content: string): { baseDir: string; filePath: string } {
  const baseDir = path.join(dir, name);
  fs.mkdirSync(baseDir, { recursive: true });
  const filePath = path.join(baseDir, "SKILL.md");
  fs.writeFileSync(filePath, content, "utf8");
  return { baseDir, filePath };
}

function makeFakeGraftTool(name: string): GraftTool {
  return new GraftTool({
    name,
    description: `Tool ${name}`,
    inputSchema: { type: "object", properties: { path: { type: "string" } } },
    fn: async (args) =>
      new CallToolResult({ content: [{ type: "text", text: `${name}:${JSON.stringify(args)}` }] }),
  });
}

function makeToolDefs(names: readonly string[]): Record<string, ToolDefinition> {
  const defs: Record<string, ToolDefinition> = {};
  for (const name of names) {
    defs[name] = {
      name,
      description: `Tool ${name}`,
      inputSchema: { type: "object", properties: {} },
    };
  }
  return defs;
}

describe("discoverPiSkills and Pi co-existence", () => {
  it("strips YAML frontmatter, prepends Skill file/directory header, maps allowed-tools case-insensitively, and separates disableModelInvocation", () => {
    const root = makeTempDir();
    const globalDir = path.join(root, "global-skills");
    const cwd = path.join(root, "project");
    fs.mkdirSync(cwd, { recursive: true });

    const spaceTools = writeSkillFile(
      globalDir,
      "alpha-skill",
      `---
name: alpha-skill
description: "Alpha workflow skill."
allowed-tools: Bash Read UnknownTool Grep(src/*)
---

# Alpha Instructions

Read references/guide.md relative to this skill.
`,
    );

    const yamlArrayTools = writeSkillFile(
      globalDir,
      "beta-skill",
      `---
name: beta-skill
description: Beta array-tools skill.
allowed-tools: [EDIT, write, nonexistent]
---

Beta body content.
`,
    );

    const instructionsOnly = writeSkillFile(
      globalDir,
      "gamma-skill",
      `---
name: gamma-skill
description: Pure instruction skill.
---

Follow the gamma checklist carefully.
`,
    );

    const manualOnly = writeSkillFile(
      globalDir,
      "manual-skill",
      `---
name: manual-skill
description: Manual only skill.
disable-model-invocation: true
---

Run manual steps only when explicitly invoked.
`,
    );

    const capturedOpts: LoadSkillsOptions[] = [];
    const hostSkills: PiHostSkill[] = [
      {
        name: "alpha-skill",
        description: "Alpha workflow skill.",
        filePath: spaceTools.filePath,
        baseDir: spaceTools.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: spaceTools.filePath, source: "local", scope: "user", origin: "top-level" },
      },
      {
        name: "beta-skill",
        description: "Beta array-tools skill.",
        filePath: yamlArrayTools.filePath,
        baseDir: yamlArrayTools.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: yamlArrayTools.filePath, source: "local", scope: "user", origin: "top-level" },
      },
      {
        name: "gamma-skill",
        description: "Pure instruction skill.",
        filePath: instructionsOnly.filePath,
        baseDir: instructionsOnly.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: instructionsOnly.filePath, source: "local", scope: "user", origin: "top-level" },
      },
      {
        name: "manual-skill",
        description: "Manual only skill.",
        filePath: manualOnly.filePath,
        baseDir: manualOnly.baseDir,
        disableModelInvocation: true,
        sourceInfo: { path: manualOnly.filePath, source: "local", scope: "user", origin: "top-level" },
      },
    ];

    const result = discoverPiSkills({
      cwd,
      agentDir: path.join(root, "agent"),
      isProjectTrusted: true,
      settings: { skills: ["/custom/skills-dir"] },
      loadPiSkills: (opts) => {
        capturedOpts.push(opts);
        return { skills: hostSkills, diagnostics: [] };
      },
    });

    expect(capturedOpts).toHaveLength(1);
    expect(capturedOpts[0]).toMatchObject({
      cwd,
      agentDir: path.join(root, "agent"),
      skillPaths: ["/custom/skills-dir"],
      includeDefaults: true,
    });

    // Model-invocable catalog contains alpha, beta, gamma (NOT manual-skill)
    expect(result.catalogSkills.map((s) => s.name)).toEqual([
      "alpha-skill",
      "beta-skill",
      "gamma-skill",
    ]);
    expect(result.manualOnly.has("manual-skill")).toBe(true);
    expect(result.allByName.size).toBe(4);

    // Header prepended & frontmatter stripped
    const alpha = result.allByName.get("alpha-skill")!;
    expect(alpha.instructions).toBe(
      `Skill file: ${spaceTools.filePath}\nSkill directory: ${spaceTools.baseDir}\n\n# Alpha Instructions\n\nRead references/guide.md relative to this skill.`,
    );
    expect(alpha.instructions).not.toContain("allowed-tools:");
    expect(alpha.tools).toEqual(["bash", "read", "grep"]);

    const beta = result.allByName.get("beta-skill")!;
    expect(beta.tools).toEqual(["edit", "write"]);

    const gamma = result.allByName.get("gamma-skill")!;
    expect(gamma.tools).toEqual([]);
    expect(gamma.skill.tools).toEqual([]);

    // Invocation prompt formatting
    expect(parseSkillInvocation("/skill:alpha-skill do the thing")).toEqual({
      name: "alpha-skill",
      args: "do the thing",
    });
    expect(parseSkillInvocation("/graft status")).toBeNull();
    const autoPrompt = formatSkillInvocationPrompt(alpha, "inspect repo");
    expect(autoPrompt).toContain("`alpha-skill`");
    expect(autoPrompt).toContain("graft_fork");
    expect(autoPrompt).toContain("inspect repo");

    const manualPrompt = formatSkillInvocationPrompt(
      result.manualOnly.get("manual-skill")!,
      "prod",
    );
    expect(manualPrompt).toContain('<skill name="manual-skill"');
    expect(manualPrompt).toContain("Run manual steps only when explicitly invoked.");
    expect(manualPrompt).toContain("prod");
  });

  it("skips only Graft built-in reserved names, deduplicates first-discovered-wins, enforces isProjectTrusted, and loads package skills from getCommands()", () => {
    const root = makeTempDir();
    const globalDir = path.join(root, "global");
    const pkgDir = path.join(root, "packages");
    const cwd = path.join(root, "project");
    const projSkillsDir = path.join(cwd, ".pi", "skills");
    fs.mkdirSync(projSkillsDir, { recursive: true });

    expect([...DEFAULT_RESERVED_SKILL_NAMES].sort()).toEqual([
      "detached",
      "fork",
      "merge",
      "search",
    ]);

    const collidingBuiltin = writeSkillFile(
      globalDir,
      "fork",
      `---\nname: fork\ndescription: Should be skipped.\n---\nBody`,
    );
    const collidingSearch = writeSkillFile(
      globalDir,
      "search",
      `---\nname: search\ndescription: Should be skipped.\n---\nBody`,
    );
    const globalSkill = writeSkillFile(
      globalDir,
      "shared-skill",
      `---\nname: shared-skill\ndescription: Global winner.\n---\nGlobal body.`,
    );
    const duplicateSkill = writeSkillFile(
      pkgDir,
      "shared-skill",
      `---\nname: shared-skill\ndescription: Duplicate loser.\n---\nDuplicate body.`,
    );
    const projectLocalSkill = writeSkillFile(
      projSkillsDir,
      "repo-only",
      `---\nname: repo-only\ndescription: Project local skill.\n---\nProject body.`,
    );
    const pkgSkill = writeSkillFile(
      pkgDir,
      "pkg-tool-skill",
      `---\nname: pkg-tool-skill\ndescription: Bundled package skill.\nallowed-tools:\n  - Bash\n  - LS\n---\nPackage body.`,
    );
    const pkgManualSkill = writeSkillFile(
      pkgDir,
      "pkg-manual",
      `---\nname: pkg-manual\ndescription: Package manual skill.\ndisable-model-invocation: true\n---\nManual pkg body.`,
    );

    const commands: SlashCommandInfo[] = [
      {
        name: "skill:shared-skill",
        description: "Duplicate loser.",
        source: "skill",
        sourceInfo: { path: duplicateSkill.filePath, source: "npm:dup", scope: "user", origin: "package" },
      },
      {
        name: "skill:pkg-tool-skill",
        description: "Bundled package skill.",
        source: "skill",
        sourceInfo: { path: pkgSkill.filePath, source: "npm:my-pkg", scope: "user", origin: "package" },
      },
      {
        name: "skill:pkg-manual",
        description: "Package manual skill.",
        source: "skill",
        sourceInfo: { path: pkgManualSkill.filePath, source: "npm:my-pkg", scope: "user", origin: "package" },
      },
      {
        name: "skill:repo-only",
        description: "Project local skill.",
        source: "skill",
        sourceInfo: { path: projectLocalSkill.filePath, source: "local", scope: "project", origin: "top-level" },
      },
      {
        name: "graft",
        description: "Extension command (ignored)",
        source: "extension",
        sourceInfo: { path: "/ext/graft.ts", source: "local", scope: "user", origin: "top-level" },
      },
    ];

    const hostSkills: PiHostSkill[] = [
      {
        name: "fork",
        description: "Should be skipped.",
        filePath: collidingBuiltin.filePath,
        baseDir: collidingBuiltin.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: collidingBuiltin.filePath, source: "local", scope: "user", origin: "top-level" },
      },
      {
        name: "search",
        description: "Should be skipped.",
        filePath: collidingSearch.filePath,
        baseDir: collidingSearch.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: collidingSearch.filePath, source: "local", scope: "user", origin: "top-level" },
      },
      {
        name: "shared-skill",
        description: "Global winner.",
        filePath: globalSkill.filePath,
        baseDir: globalSkill.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: globalSkill.filePath, source: "local", scope: "user", origin: "top-level" },
      },
      {
        name: "repo-only",
        description: "Project local skill.",
        filePath: projectLocalSkill.filePath,
        baseDir: projectLocalSkill.baseDir,
        disableModelInvocation: false,
        sourceInfo: { path: projectLocalSkill.filePath, source: "local", scope: "project", origin: "top-level" },
      },
    ];

    // Untrusted project: filters out repo-only from BOTH loadSkills and getCommands
    const untrusted = discoverPiSkills({
      cwd,
      agentDir: path.join(root, "agent"),
      isProjectTrusted: false,
      commands,
      loadPiSkills: () => ({ skills: hostSkills, diagnostics: [] }),
    });

    expect(untrusted.skippedReserved).toEqual(["fork", "search"]);
    expect(untrusted.catalogSkills.map((s) => s.name)).toEqual(["shared-skill", "pkg-tool-skill"]);
    expect(untrusted.allByName.has("repo-only")).toBe(false);
    expect(untrusted.allByName.get("shared-skill")!.body).toBe("Global body.");
    expect(untrusted.allByName.get("pkg-tool-skill")!.tools).toEqual(["bash", "ls"]);
    expect(untrusted.manualOnly.has("pkg-manual")).toBe(true);

    // Trusted project: includes repo-only as well
    const trusted = discoverPiSkills({
      cwd,
      agentDir: path.join(root, "agent"),
      isProjectTrusted: true,
      commands,
      loadPiSkills: () => ({ skills: hostSkills, diagnostics: [] }),
    });
    expect(trusted.catalogSkills.map((s) => s.name)).toEqual([
      "shared-skill",
      "repo-only",
      "pkg-tool-skill",
    ]);
  });

  it("createPiCodingTools respects activeToolNames (--tools / --no-tools) and defaults to all 7 when omitted", () => {
    const makeFactory = (name: string) => () => ({
      name,
      label: name,
      description: `Pi ${name}`,
      parameters: { type: "object", properties: {} },
      execute: async () => ({ content: [{ type: "text" as const, text: name }], details: undefined }),
    });
    const factories = {
      createReadTool: makeFactory("read"),
      createGrepTool: makeFactory("grep"),
      createFindTool: makeFactory("find"),
      createLsTool: makeFactory("ls"),
      createEditTool: makeFactory("edit"),
      createWriteTool: makeFactory("write"),
      createBashTool: makeFactory("bash"),
    };

    expect(createPiCodingTools("/tmp", factories).map((t) => t.name)).toEqual([
      "read",
      "grep",
      "find",
      "ls",
      "edit",
      "write",
      "bash",
    ]);
    expect(
      createPiCodingTools("/tmp", factories, undefined, ["bash", "read", "unknown_ext", "read"]).map(
        (t) => t.name,
      ),
    ).toEqual(["bash", "read"]);
    expect(createPiCodingTools("/tmp", factories, undefined, []).map((t) => t.name)).toEqual([]);
  });

  it("parses frontmatter and allowed-tools edge cases cleanly", () => {
    const doc = parsePiSkillDocument(
      `---\nname: quoted\ndescription: "Line: with colon"\nallowed-tools:\n  - Read\n  - Bash(git:*)\n---\n\nBody text.`,
    );
    expect(doc.frontmatter.name).toBe("quoted");
    expect(doc.frontmatter.description).toBe("Line: with colon");
    expect(parseAllowedTools(doc.frontmatter["allowed-tools"])).toEqual(["read", "bash"]);
    expect(doc.body).toBe("Body text.");
  });
});

describe("Pi co-existence: baseTools, empty skills, Pi SKILL.md branches, and legacy DB hygiene", () => {
  it("preserves Pi's prompt verbatim, exposes baseTools on main & branches, supports skills: [] and real Pi skills, and hides/prunes stale legacy skills without breaking dump()", async () => {
    const root = makeTempDir("pi-graft-sync-");
    const dbPath = path.join(root, "sessions.db");
    const store = new Store(dbPath);

    try {
      const toolNames = ["read", "grep", "bash", "edit"] as const;
      const defs = makeToolDefs(toolNames);

      // 1. Simulate an older SQLite DB with legacy synthetic skills where one is still referenced by history
      const legacySkills: Skill[] = [
        {
          name: "legacy-referenced",
          description: "Old referenced skill.",
          instructions: "Old instructions.",
          tools: ["read"],
        },
        {
          name: "legacy-unreferenced",
          description: "Old unreferenced skill.",
          instructions: "Old unreferenced instructions.",
          tools: ["bash"],
        },
      ];
      install(store, defs, legacySkills);
      store.createTimeline("o", null, ["fork", "search"], "active", null, "sess-1");
      store.createTimeline(
        "c1",
        "o",
        ["merge", "legacy-referenced"],
        "merged",
        "old-branch",
        "sess-1",
      );

      const originalReferencedId = (
        store.db
          .prepare("SELECT skill_id FROM skills WHERE name='legacy-referenced'")
          .get() as { skill_id: number }
      ).skill_id;

      // 2. Sync ONLY real Pi skills (no legacy skills)
      const skillDir = path.join(root, "skills", "my-pi-skill");
      const skillFile = path.join(skillDir, "SKILL.md");
      const piSkill: Skill = {
        name: "my-pi-skill",
        description: "Domain workflow for custom checks.",
        instructions:
          `Skill file: ${skillFile}\nSkill directory: ${skillDir}\n\n` +
          "Always check references/checklist.md before reporting.",
        tools: [],
        parent: null,
      };

      syncSkills(store, defs, [piSkill]);

      // Unreferenced legacy skill was pruned; referenced legacy skill remains intact for FK & dump()
      expect(store.skillNames()).not.toContain("legacy-unreferenced");
      expect(store.skillNames()).toContain("legacy-referenced");
      const preservedRow = store.db
        .prepare("SELECT skill_id FROM skills WHERE name='legacy-referenced'")
        .get() as { skill_id: number };
      expect(preservedRow.skill_id).toBe(originalReferencedId);
      expect(store.skillsFor("c1").map((s) => s.name)).toEqual(["merge", "legacy-referenced"]);
      expect(store.dump("sess-1")).toContain("timeline c1 session=sess-1");
      expect(store.dump("sess-1")).toContain("skills=[merge,legacy-referenced]");

      // Idempotent re-sync updates my-pi-skill in place without changing skill_id
      const piSkillRowBefore = store.db
        .prepare("SELECT skill_id FROM skills WHERE name='my-pi-skill'")
        .get() as { skill_id: number };
      syncSkills(store, defs, [{ ...piSkill, description: "Refined workflow description." }]);
      const piSkillRowAfter = store.db
        .prepare("SELECT skill_id, description FROM skills WHERE name='my-pi-skill'")
        .get() as { skill_id: number; description: string };
      expect(piSkillRowAfter.skill_id).toBe(piSkillRowBefore.skill_id);
      expect(piSkillRowAfter.description).toBe("Refined workflow description.");

      // 3. Start GraftAgent in Pi co-existence mode with live persona callback + baseTools
      const piExactSystemPrompt =
        "You are Pi, a coding agent.\n\n# Project Context\nAlways keep diffs minimal.";
      const mainObserved: Array<{ system: string; tools: string[] }> = [];
      const branchObserved: Array<{ system: string; tools: string[] }> = [];
      let mainCalls = 0;

      const provider = new FakeProvider((system, messages, tools) => {
        const names = tools.map((t) => t.name);
        if (names.includes("graft_fork")) {
          mainCalls += 1;
          mainObserved.push({ system, tools: names });
          if (mainCalls === 1) {
            // Step 1 on main: call Pi's `read` tool directly on main without forcing a fork!
            return [
              {
                type: "tool_use",
                id: "main-read-1",
                name: "read",
                input: { path: "README.md" },
              },
            ];
          }
          if (mainCalls === 2) {
            // Step 2 on main: attempt to fork stale legacy skill -> must be refused!
            return [
              {
                type: "tool_use",
                id: "fork-legacy",
                name: "graft_fork",
                input: {
                  current: {
                    id: "bad-legacy",
                    skills: ["legacy-referenced"],
                    messages: [1],
                    reason: "try legacy",
                    wake: false,
                  },
                },
              },
            ];
          }
          if (mainCalls === 3) {
            // Confirm previous fork refusal was delivered
            const lastMsg = messages[messages.length - 1];
            const lastText = JSON.stringify(lastMsg);
            expect(lastText).toContain("unknown skill");
            expect(lastText).toContain("legacy-referenced");

            // Step 3 on main: fork BOTH a current branch with real Pi skill (tools: []) AND two plain detached branches with skills: [] / omitted
            return [
              {
                type: "tool_use",
                id: "fork-real",
                name: "graft_fork",
                input: {
                  current: {
                    id: "pi-skill-branch",
                    skills: ["my-pi-skill"],
                    messages: [1],
                    reason: "inspect using my-pi-skill",
                    wake: false,
                  },
                  detached: [
                    {
                      messages: [1],
                      reason: "plain detached 1 with omitted skills",
                    },
                    {
                      skills: [],
                      messages: [1],
                      reason: "plain detached 2 with empty skills",
                    },
                  ],
                },
              },
            ];
          }
          return [{ type: "text", text: "All branches merged." }];
        }

        // Branch call!
        branchObserved.push({ system, tools: names });
        return [{ type: "text", text: "Branch completed with active Pi tools." }];
      });

      const graftTools = toolNames.map(makeFakeGraftTool);
      const agent = new GraftAgent(store, provider, {
        tools: graftTools,
        config: {
          persona: () => piExactSystemPrompt,
          baseTools: toolNames,
          skills: [piSkill],
          sessionId: "sess-2",
        },
      });
      await agent.start();
      try {
        // AgentCard must NOT advertise stale legacy skill
        const cardSkillNames = agent.card().skills.map((s) => s.name);
        expect(cardSkillNames).toContain("my-pi-skill");
        expect(cardSkillNames).not.toContain("legacy-referenced");
        expect(cardSkillNames).not.toContain("legacy-unreferenced");

        const resp = await agent.send(userMessage("Run my custom check"));
        expect(resp.task?.status.state).toBe("TASK_STATE_COMPLETED");

        // Main received Pi's exact system prompt verbatim AND Pi's active tools directly
        expect(mainObserved.length).toBeGreaterThanOrEqual(3);
        expect(mainObserved[0].system.startsWith(piExactSystemPrompt)).toBe(true);
        expect(mainObserved[0].system).toContain("- my-pi-skill:");
        expect(mainObserved[0].system).not.toContain("legacy-referenced");
        expect(mainObserved[0].tools).toEqual(
          expect.arrayContaining([
            "read",
            "grep",
            "bash",
            "edit",
            "graft_fork",
            "graft_stop",
            "graft_search",
          ]),
        );

        // Branches (1 current with my-pi-skill + 2 plain detached with empty/omitted skills) ALL received Pi's exact prompt + active Pi tools!
        expect(branchObserved).toHaveLength(3);
        const skillBranch = branchObserved.find((b) => b.system.includes("## my-pi-skill"));
        expect(skillBranch).toBeDefined();
        expect(skillBranch!.system.startsWith(piExactSystemPrompt)).toBe(true);
        expect(skillBranch!.system).toContain(`Skill file: ${skillFile}`);
        expect(skillBranch!.system).toContain(`Skill directory: ${skillDir}`);
        expect(skillBranch!.system).toContain(
          "Always check references/checklist.md before reporting.",
        );
        expect(skillBranch!.tools).toEqual(
          expect.arrayContaining(["read", "grep", "bash", "edit", "graft_merge"]),
        );

        const plainBranches = branchObserved.filter((b) => !b.system.includes("## my-pi-skill"));
        expect(plainBranches).toHaveLength(2);
        for (const pb of plainBranches) {
          expect(pb.system.startsWith(piExactSystemPrompt)).toBe(true);
          expect(pb.tools).toEqual(
            expect.arrayContaining(["read", "grep", "bash", "edit", "graft_merge"]),
          );
        }

        // Dump succeeds cleanly across both historical and new sessions
        expect(store.dump()).toContain("timeline c1 session=sess-1");
        expect(store.dump("sess-2")).toContain("pi-skill-branch");
      } finally {
        await agent.close();
      }
    } finally {
      store.close();
    }
  });
});
