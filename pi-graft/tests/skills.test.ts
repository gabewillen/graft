import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { Store } from "../src/db.js";
import {
  BUILTIN,
  install,
  loadSkill,
  loadSkills,
  skillInstructions,
  skillListing,
  syncSkills,
  validateSkillTree,
  type Skill,
} from "../src/skills.js";
import type { ToolDefinition } from "../src/tools.js";

function toolDef(name: string): ToolDefinition {
  return {
    name,
    description: `Tool ${name}`,
    inputSchema: { type: "object", properties: {}, required: [] },
  };
}

describe("skills catalog, SKILL.md loader, and progressive disclosure", () => {
  let tmpDir: string;
  let store: Store;

  beforeEach(() => {
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-graft-skills-"));
    store = new Store(path.join(tmpDir, "skills.db"));
  });

  afterEach(() => {
    store.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it("installs custom skills with auto-included built-ins and search, and refuses unknown tools", () => {
    const custom: Skill[] = [
      {
        name: "code",
        description: "Edit and inspect code.",
        instructions: "Read before writing.",
        tools: ["read_file", "edit_file"],
      },
    ];

    expect(() => install(store, { read_file: toolDef("read_file") }, custom)).toThrow(
      /which the host did not give/,
    );
    // Atomic refusal: store has no skills yet
    expect(store.skillNames()).toEqual([]);

    install(
      store,
      { read_file: toolDef("read_file"), edit_file: toolDef("edit_file") },
      custom,
    );
    const names = store.skillNames();
    for (const b of BUILTIN) {
      expect(names).toContain(b);
    }
    expect(names).toContain("search");
    expect(names).toContain("code");
  });

  it("loads SKILL.md frontmatter, nested skills/, and flat metadata.parent skills", () => {
    const skillsDir = path.join(tmpDir, "catalog");
    fs.mkdirSync(path.join(skillsDir, "engineering", "skills", "frontend"), { recursive: true });
    fs.mkdirSync(path.join(skillsDir, "engineering", "skills", "backend"), { recursive: true });
    fs.mkdirSync(path.join(skillsDir, "infra"), { recursive: true });
    fs.mkdirSync(path.join(skillsDir, ".hidden"), { recursive: true });

    fs.writeFileSync(
      path.join(skillsDir, "engineering", "SKILL.md"),
      `---
name: engineering
description: Software engineering umbrella skill.
tools: [bash]
---

Engineering body instructions.
`,
    );
    fs.writeFileSync(
      path.join(skillsDir, "engineering", "skills", "frontend", "SKILL.md"),
      `---
name: frontend
description: UI work.
tools:
  - read_file
  - edit_file
---

Frontend instructions.
`,
    );
    fs.writeFileSync(
      path.join(skillsDir, "engineering", "skills", "backend", "SKILL.md"),
      `---
name: backend
description: |
  API and DB work.
metadata:
  parent: engineering
  tools: bash, read_file
---

Backend instructions.
`,
    );
    fs.writeFileSync(
      path.join(skillsDir, "infra", "SKILL.md"),
      `---
name: infra
description: Flat child referencing engineering.
metadata:
  parent: engineering
---

Infra instructions.
`,
    );

    const loaded = loadSkills(skillsDir);
    // Parents come before children, alphabetical within depth
    expect(loaded.map((s) => s.name)).toEqual(["engineering", "backend", "frontend", "infra"]);
    expect(loaded[0].parent).toBeNull();
    expect(loaded[1].parent).toBe("engineering");
    expect(loaded[1].tools).toEqual(["bash", "read_file"]);
    expect(loaded[2].tools).toEqual(["read_file", "edit_file"]);
    expect(loaded[3].parent).toBe("engineering");
    expect(loaded[3].instructions).toBe("Infra instructions.");

    install(
      store,
      {
        bash: toolDef("bash"),
        read_file: toolDef("read_file"),
        edit_file: toolDef("edit_file"),
      },
      loaded,
    );

    expect(store.topLevelSkills([...BUILTIN, "search"])).toEqual(["engineering"]);
    expect(store.childrenOf(["engineering"])).toEqual(["backend", "frontend", "infra"]);
    expect(store.parentOf("frontend")).toBe("engineering");

    // Progressive listing & instructions
    const listing = skillListing(store, ["engineering", "frontend"], "Available skills:");
    expect(listing).toContain("Available skills:");
    expect(listing).toContain("- engineering: Software engineering umbrella skill.");
    expect(listing).toContain("- frontend: UI work.");

    const instr = skillInstructions(store, ["frontend"]);
    expect(instr).toBe("## frontend\nFrontend instructions.");

    // loadSkill enforces timeline-linked skills only
    expect(loadSkill(store, new Set(["frontend"]), "frontend")).toEqual([
      "Frontend instructions.",
      false,
    ]);
    const [errMsg, isErr] = loadSkill(store, new Set(["frontend"]), "backend");
    expect(isErr).toBe(true);
    expect(errMsg).toContain("not linked to you");
  });

  it("fails closed on mismatched directory names, conflicting parents, unknown parents, and cycles", () => {
    const badDir = path.join(tmpDir, "bad");
    fs.mkdirSync(path.join(badDir, "alpha"), { recursive: true });
    fs.writeFileSync(
      path.join(badDir, "alpha", "SKILL.md"),
      `---
name: beta
description: mismatched name
---
body
`,
    );
    expect(() => loadSkills(badDir)).toThrow(/does not match directory name/);

    expect(() =>
      validateSkillTree([
        { name: "a", description: "a", instructions: "", tools: [], parent: "b" },
        { name: "b", description: "b", instructions: "", tools: [], parent: "a" },
      ]),
    ).toThrow(/cycle/);

    expect(() =>
      validateSkillTree([
        { name: "orphan", description: "o", instructions: "", tools: [], parent: "missing" },
      ]),
    ).toThrow(/unknown parent/);

    expect(() =>
      validateSkillTree([
        { name: "badchild", description: "x", instructions: "", tools: [], parent: "fork" },
      ]),
    ).toThrow(/built-in skill/);
  });

  it("upgrades existing SQLite DBs with legacy bare fork/stop/search/merge tool links via syncSkills", () => {
    // Simulate an older DB written before the `graft_` prefix cutover.
    store.addSkill({
      name: "fork",
      description: "Legacy fork skill",
      instructions: "Legacy fork instructions calling `fork` and `stop`.",
      tools: [
        { name: "fork", description: "Legacy fork", inputSchema: { type: "object", properties: {} } },
        { name: "stop", description: "Legacy stop", inputSchema: { type: "object", properties: {} } },
      ],
    });
    store.addSkill({
      name: "merge",
      description: "Legacy merge skill",
      instructions: "Legacy merge instructions calling `merge`.",
      tools: [
        { name: "merge", description: "Legacy merge", inputSchema: { type: "object", properties: {} } },
      ],
    });
    store.addSkill({
      name: "detached",
      description: "Legacy detached skill",
      instructions: "Legacy detached instructions calling `merge`.",
      tools: [
        { name: "merge", description: "Legacy merge", inputSchema: { type: "object", properties: {} } },
      ],
    });
    store.addSkill({
      name: "search",
      description: "Legacy search skill",
      instructions: "Legacy search instructions calling `search`.",
      tools: [
        { name: "search", description: "Legacy search", inputSchema: { type: "object", properties: {} } },
      ],
    });

    store.createTimeline("o", null, ["fork", "search"]);
    store.createTimeline("c1", "o", ["merge", "search"], "joined", "old-cur");
    store.createTimeline("c2", "o", ["detached"], "joined", "old-det");

    const skillIdsBefore = Object.fromEntries(
      (
        store.db
          .prepare("SELECT name, skill_id FROM skills")
          .all() as Array<{ name: string; skill_id: number }>
      ).map((r) => [r.name, r.skill_id]),
    );

    expect(new Set(store.toolsFor("o").map((t) => t.name))).toEqual(
      new Set(["fork", "stop", "search"]),
    );
    expect(new Set(store.toolsFor("c1").map((t) => t.name))).toEqual(
      new Set(["merge", "search"]),
    );

    // Opening the existing DB and running syncSkills upgrades built-ins in-place without FK errors.
    syncSkills(store, { read: toolDef("read") }, []);

    const skillIdsAfter = Object.fromEntries(
      (
        store.db
          .prepare("SELECT name, skill_id FROM skills")
          .all() as Array<{ name: string; skill_id: number }>
      ).map((r) => [r.name, r.skill_id]),
    );
    expect(skillIdsAfter).toEqual(skillIdsBefore);

    expect(new Set(store.toolsFor("o").map((t) => t.name))).toEqual(
      new Set(["graft_fork", "graft_stop", "graft_search"]),
    );
    expect(new Set(store.toolsFor("c1").map((t) => t.name))).toEqual(
      new Set(["graft_merge", "graft_search"]),
    );
    expect(new Set(store.toolsFor("c2").map((t) => t.name))).toEqual(
      new Set(["graft_merge"]),
    );

    const forkInstr = skillInstructions(store, ["fork"]);
    expect(forkInstr).toContain("`graft_fork`");
    expect(forkInstr).toContain("`graft_stop`");
    expect(skillInstructions(store, ["search"])).toContain("`graft_search`");
    expect(skillInstructions(store, ["merge"])).toContain("`graft_merge`");
  });
});
