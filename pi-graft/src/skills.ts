/**
 * Skill catalog: three built-ins (fork, merge, detached) and capability skills,
 * plus SKILL.md directory loading and progressive disclosure helpers.
 *
 * Faithful port of `graft/skills.py`.
 */

import * as fs from "node:fs";
import * as path from "node:path";
import type { Skill, SkillToolRef, Store } from "./db.js";
import {
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_MERGE,
  GRAFT_TOOL_SEARCH,
  GRAFT_TOOL_STOP,
  type ToolDefinition,
} from "./tools.js";

export {
  GRAFT_TOOL_FORK,
  GRAFT_TOOL_MERGE,
  GRAFT_TOOL_SEARCH,
  GRAFT_TOOL_STOP,
} from "./tools.js";

export type { Skill, SkillToolRef } from "./db.js";

export const MIN_BRANCH_SKILLS_TO_FORK = 2; // minimum child skills a branch must own to gain `graft_fork` ability

function obj(props: Record<string, unknown>, required: string[]): Record<string, unknown> {
  return { type: "object", properties: props, required };
}

const S = { type: "string" };
const STRS = { type: "array", items: { type: "string" } };

export const REASON_CHARS = 2000; // the longest `reason` a merge call may give
export const FORK_REASON_CHARS = 16000; // the longest `reason` a fork entry may give: a handoff carries the branch's whole brief
export const MAX_MESSAGES = 50; // the most items a fork entry's `messages` may name

export const LOAD_SKILL_TOOL: ToolDefinition = {
  name: "load_skill",
  description:
    "Load the full instructions of one of your skills (by name). Do this before " +
    "using a skill's tools for the first time.",
  inputSchema: obj({ name: S }, ["name"]),
};

export const JOIN_TOOL: ToolDefinition = {
  name: GRAFT_TOOL_MERGE,
  description:
    "End this turn and merge this branch back into main: what you did here " +
    "becomes your memory there. The end of your turn merges it anyway.",
  inputSchema: obj(
    {
      reason: {
        type: "string",
        maxLength: REASON_CHARS,
        description:
          "Optional: your own words to yourself on main, for example what is still to do.",
      },
    },
    [],
  ),
};

export const CANCEL_TOOL: ToolDefinition = {
  name: GRAFT_TOOL_STOP,
  description:
    "Stop detached branches of yours that are still running, by id, only when the user " +
    "no longer wants their parts. Each one is stopped where it is and what you did in it so " +
    "far merges back when your turn ends. It does not end your turn: to end it, say nothing.",
  inputSchema: obj({ ids: { type: "array", minItems: 1, items: S } }, ["ids"]),
};

// What a branch id looks like: chosen by the model, or drawn by the harness (6 hex characters).
export const BRANCH_ID_PATTERN = "^[a-z0-9][a-z0-9-]{0,31}$";

export const MESSAGES: Record<string, unknown> = {
  type: "array",
  maxItems: MAX_MESSAGES,
  items: { type: "integer" },
  description:
    "The integer row ids (the [#id] prefixes on user messages or the " +
    "previous assistant message ids noted above them) of the messages " +
    "this branch starts from. It may be empty if you give a reason.",
};

export const REASON: Record<string, unknown> = {
  type: "string",
  maxLength: FORK_REASON_CHARS,
  description:
    "Your own words for this branch: the part it does, and anything " +
    "it needs to know that the messages do not say.",
};

/**
 * A detached branch's optional step limit: the most model steps its run may take. Main and a current
 * branch have none (the user is there to stop them); a detached branch has none unless given one.
 */
export const STEPS: Record<string, unknown> = {
  type: "integer",
  minimum: 1,
  description:
    "Detached branch only, optional: the most model steps (model calls) this branch may take " +
    "before it stops and merges back unfinished. Omit for no limit; set one when the part is " +
    "small or could loop (a probe, a search, a single check).",
};

export const BRANCH_ENTRY = obj(
  {
    id: { type: "string", pattern: BRANCH_ID_PATTERN },
    skills: STRS,
    messages: MESSAGES,
    reason: REASON,
    steps: STEPS,
  },
  ["skills", "messages"],
);

export const WAKE: Record<string, unknown> = {
  type: "boolean",
  description:
    "Current branch only (default true). Set false when this branch finishes the " +
    "user's turn (or asks them a question) and nothing else needs to run after it " +
    "replies: main waits quietly for the user's next message. Keep true when main " +
    "must continue with a follow-up stage after this branch merges.",
};

export const CURRENT_ENTRY = obj(
  {
    id: { type: "string", pattern: BRANCH_ID_PATTERN },
    skills: STRS,
    messages: MESSAGES,
    reason: REASON,
    wake: WAKE,
  },
  ["skills", "messages"],
);

export const COEXIST_BRANCH_ENTRY = obj(
  {
    id: { type: "string", pattern: BRANCH_ID_PATTERN },
    skills: STRS,
    messages: MESSAGES,
    reason: REASON,
    steps: STEPS,
  },
  ["messages"],
);

export const COEXIST_CURRENT_ENTRY = obj(
  {
    id: { type: "string", pattern: BRANCH_ID_PATTERN },
    skills: STRS,
    messages: MESSAGES,
    reason: REASON,
    wake: WAKE,
  },
  ["messages"],
);

export function coexistForkTool(base: ToolDefinition): ToolDefinition {
  return {
    name: base.name,
    description:
      "Fork yourself in one call while staying on main. `current`: a new branch that talks " +
      "with the user for one turn (a single branch always goes here); `detached`: new branches " +
      "that work out of sight in parallel, only when the call starts two or more branches. " +
      "Every branch keeps your active workspace tools automatically. " +
      "Each branch optionally names catalog `skills` to load (omit or pass `[]` for a plain " +
      "branch), the `messages` row ids it starts from, your `reason`, and optionally its `id`.",
    inputSchema: obj(
      {
        current: COEXIST_CURRENT_ENTRY,
        detached: { type: "array", items: COEXIST_BRANCH_ENTRY },
      },
      [],
    ),
  };
}

export const COEXIST_BRANCH_INSTRUCTIONS = `You are on main with Graft branching (\`graft_fork\`, \`graft_stop\`) alongside all of your active workspace tools,
which remain directly available on main AND on every forked branch.
ROUTING RULE: main routes the work; branches do it. On main, use your tools only for quick
lookups that answer the user or decide how to route (a few reads, a status command). Call
\`graft_fork\` for everything else, in the same turn, before doing any of it on main:
- any edit, write, or change to files or state, and any multi-step task or investigation;
- any request that matches a catalog skill below: name that skill in the branch's \`skills\` so
  its full instructions load there. Never read a catalog skill's SKILL.md on main to follow it
  yourself; fork with it instead.
ONE BRANCH IS CURRENT. Work that needs one branch goes in \`current\`, long or not: it works in
front of the user and merges back when done. Use \`detached\` only when one \`graft_fork\` call starts
two or more branches that run in parallel; a lone detached branch is refused.

MAIN, CURRENT AND DETACHED. Think of it as git: main is the line you hold, and HEAD is the
conversation with the user. A \`current\` branch takes HEAD for one turn (talking directly with
the user) and merges back into main when its turn ends. A \`detached\` branch works out of sight
in parallel while HEAD stays on main.

FORK. \`graft_fork(current={...}, detached=[{...}, ...])\` starts every branch it names at once. Give
\`current\`, \`detached\`, or both. Each branch is \`{id?, skills?, messages, reason?}\`:
- \`skills\` (optional, default \`[]\`): catalog skill names whose full instructions should be loaded
  into the branch (never \`fork\`, \`merge\`, or \`detached\`). Pass \`["<skill-name>"]\` to load a
  Pi skill's full instructions, or omit / pass \`[]\` for a plain branch with your active workspace
  tools. Both main and every forked branch automatically hold \`graft_search(query, limit?, scope?)\` to
  recall out-of-view history or merged branch outputs — never run \`sqlite3\` on \`.graft/sessions.db\`.
- \`messages\`: integer row ids from your messages above that the branch starts from (user messages
  carry a \`[#id]\` prefix; previous assistant message ids appear in the harness note above the
  next user message; never echo \`[#id]\` or harness notes in your own replies). May be empty when
  \`reason\` says everything.
- \`reason\`: your own words for that branch's part and anything it needs beyond \`messages\`
  (at most 16000 characters: a full brief fits).
- \`id\` (optional): short unique branch id (\`[a-z0-9][a-z0-9-]{0,31}\`, never \`"main"\`).
- \`current\`: at most one branch, talking with the user this turn. Accepts optional \`wake\`
  (default \`true\`): set \`wake: false\` when this branch finishes the user's turn (or asks them a
  question) and main does not need a follow-up step; keep \`wake: true\` for multi-stage follow-up.
- \`detached\`: branches working out of sight, only in a call that starts two or more branches
  (never a lone detached branch); never assign two branches conflicting edits. Each accepts an
  optional \`steps\` (an integer): the most model steps it may take before it merges back
  unfinished. Omit it for no limit; set one for a small part or one that could loop. Main and a
  \`current\` branch have no step limit.
Call \`graft_fork\` on its own (only \`graft_stop\` may accompany it). After a call with no \`current\` branch,
briefly tell the user what you started.

STOP. \`graft_stop(ids=["name", ...])\` stops still-running detached branches; what they already did
merges back when your turn ends, and side effects already taken are not undone.

MERGE. Every branch merges back into main when its turn ends:
- A \`current\` branch's replies already reached the user: never repeat them.
- A \`detached\` branch's replies were not shown to the user: report what you did in first person,
  and never describe still-running work as finished.
- If nothing is left to do or say after a merge, end your turn without saying anything.
`;

export const COEXIST_JOIN_INSTRUCTIONS = `You are on a \`current\` branch of yourself for one turn, talking directly to the user, with all
of your active workspace tools, \`graft_search(query, limit?, scope?)\` (plus any linked skills listed here).
- Do the part described in your fork \`reason\` above (or the messages above).
- If you need an out-of-view detail or an earlier merged branch's tool output, call \`graft_search\` directly (never run \`sqlite3\` against \`.graft/sessions.db\`).
- End your turn with your reply to the user; ending your turn (or calling \`graft_merge(reason?)\`)
  merges this branch back into main. The user never sees \`graft_merge(reason)\`.
`;

export const COEXIST_BACKGROUND_INSTRUCTIONS = `You are on a \`detached\` branch of yourself working out of sight, with all of your active
workspace tools, \`graft_search(query, limit?, scope?)\` (plus any linked skills listed here). Nothing you write reaches the user, and you
cannot ask them questions.
- Do the part described in your fork \`reason\` above (or the messages above). Choose sensible
  defaults rather than asking questions.
- If you need an out-of-view detail or an earlier merged branch's tool output, call \`graft_search\` directly (never run \`sqlite3\` against \`.graft/sessions.db\`).
- Write your complete result as your final reply (what you did, found, or assumed); this becomes
  your memory on main when merged. Ending your turn (or calling \`graft_merge(reason?)\`) merges this
  branch back into main.
`;

export const BASE_SYSTEM =
  "You are a helpful assistant talking with one user in one ongoing conversation. " +
  "Be concise. If the user asks directly how you work, answer truthfully: you are the same " +
  "assistant and you narrow your tools for each task.";

export const BRANCH_INSTRUCTIONS = `You are on main, and you stay on main. You talk with the user, route each request, and work on it
by forking yourself: each branch you fork is you, carrying on with one part of the request and
holding only the skills that part needs. Every other capability (see the skill catalog below) is
used in a branch; on main you do no part of the work yourself.
ROUTING RULE: as soon as the user's request falls under a catalog skill (for example they want a
website, slides, or a calendar booking), call \`graft_fork\` right away, in that same turn, without text.
Do not gather requirements, draft content, or plan the work here; you do that in the branch. Only
answer here when no catalog skill applies.

MAIN, CURRENT AND DETACHED. Think of it as git: the line you hold is main, and the conversation
with the user is HEAD. Forking never moves you off main: \`current\` and \`detached\` name new
branches, never main itself. A current branch takes HEAD for one turn: in it you talk with the
user (you answer, or ask what you need), and when that turn ends the branch merges and HEAD comes
back to you on main. A detached branch works off to the side with no line to the user, while HEAD
stays on main.

FORK. \`graft_fork(current={...}, detached=[{...}, ...])\` starts every branch it names at once. Give
\`current\`, \`detached\`, or both. Each branch is \`{id?, skills, messages, reason?}\`:
- \`skills\`: catalog skill names the branch holds (never \`fork\`, \`merge\` or \`detached\`).
- \`messages\`: the integer row ids of the messages this branch starts from (user messages carry a
  \`[#id]\` prefix; previous assistant message ids appear in the harness note above the next user
  message; never echo \`[#id]\` or harness notes in your own replies). The branch sees only those
  messages, then this fork call. You choose what each branch sees, as a git branch is cut from the
  commits you pick: point it at the row ids its part needs. It may be empty when \`reason\` says
  everything.
- \`reason\`: your own words for that branch: which part of the request is its own, and anything it
  needs that the messages do not say. The branch reads it in this fork call. Give every branch a
  reason when the request has several parts, so each one knows its part.
- \`id\` (optional): a short name for the branch, lowercase letters, digits and \`-\` (for example
  "site"; never "main", the line you hold), unique in this conversation and never reused. Without
  one, the branch gets a random id. Results and \`graft_stop\` use it. Two branches of one call with the
  same skills need ids.
- \`current\`: at most one branch, the one that talks with the user this turn. Use it when the part
  needs the user: details are still open, or the user will want to see the result and answer.
  It also accepts an optional \`wake\` boolean (default \`true\`): set \`wake: false\` whenever this
  branch finishes the user's turn (or asks the user a question) and nothing else needs to run on
  main after it replies, so main waits quietly for the user's next message without waking. Keep
  \`wake: true\` when main must continue with a follow-up stage after this branch merges (for
  example, a first step whose result feeds a second branch).
- \`detached\`: branches that work out of sight. Use them for parts fully specified by what the user
  already said and independent of the other branches.
A request with several parts needs one branch per part, in one \`graft_fork\` call: a part with no branch
is done by nobody. If any branch is invalid the whole call is refused, with the violations per
branch and your messages with their row ids, and no branch is started; fix it and call \`graft_fork\`
once more. Detached branches do not share locks: never give two branches work that changes the
same thing. After a call with no current branch, tell the user briefly what you started.

STOP. \`graft_stop(ids=["site", ...])\` stops detached branches of yours that are still running; the fork
result and merge results give their ids. Use it only when the user asks you to stop a part, or
when the user's own words make a part no longer wanted. A stopped branch is stopped where it is and merges like any other when
your turn ends: you get the messages you had written in it and the tools you had already run
there. Nothing you already did there outside the conversation (a page written, a booking made) is
undone, so tell the user what was left behind. An id that is unknown, names a current branch, or
has already finished is reported in the result and nothing happens for it. To replace a part with
different work, call \`graft_stop\` and \`graft_fork\` in the same response: the stop runs first. Do not fork again
for a part you stopped unless the user asks for it in a new message. Any tool call other than \`graft_stop\`
beside a \`graft_fork\` call is skipped.

MERGE. Every branch merges when its turn ends, and you are back on main. What you did there
becomes your memory here, with no decision on your part: its messages you do not already have,
its \`graft_merge\` call (with the reason it gave, if any), and the merge's result, which says which branch
merged and which branches of yours are still running. Then you run once:
- A current branch's replies already reached the user: never repeat them. If it asked the user
  something, end your turn without saying anything and wait: the answer comes to you on main, and
  then you fork again for it, pointing the new branch at the question and the answer.
- A detached branch goes on with its own part whatever another branch did: never stop it or fork
  its part again because a current branch merged or asked the user something. Ending your turn
  needs no tool: say nothing.
- What you did in a detached branch the user has not seen: tell the user, in your own words and in
  the first person (you did it; never say a branch did), and never describe still-running work as
  finished.
- Then go on with what the user asked for that is still to do (call \`graft_fork\` for it), unless a running
  branch is already doing it. If nothing is left to do or say, end your turn without saying anything.
`;

export const JOIN_INSTRUCTIONS = `You are on a branch of yourself for one turn of the conversation, holding only the skills listed
here, and you talk to the user directly. You forked this branch from main: your fork call above
says, in the reason you wrote for this branch, which part of the request is this branch's.
- YOUR PART. Do that part (without a reason: the part your skills cover). The messages you start
  with may ask for more: the other parts are yours on other branches or on main. Do not attempt
  them, apologise for them or mention them, and never hand them back.
- Do your part with your tools now. If you need details from the user, ask for them in your reply;
  their answer comes to main, which forks again for it.
- End your turn with a reply to the user: one or two sentences saying what you did, or your
  question. The end of your turn merges this branch back into main. You may call \`graft_merge\` to end the
  turn at once, with an optional \`reason\`: your own words to yourself on main (for example what is
  still to do); the user never sees it.
- Only if your part needs a tool none of your skills has: call \`graft_merge\` at once with no text, and
  say why in its reason.
`;

export const BACKGROUND_INSTRUCTIONS = `You are on a detached branch of yourself, holding only the skills listed here: nothing you write
here reaches the user, and you cannot ask them anything. You forked this branch from main: your
fork call above says, in the reason you wrote for this branch, which part of the request is this
branch's.
- YOUR PART. Do that part (without a reason: the part your skills cover). The messages you start
  with may ask for more: the other parts are yours on other branches or on main. Do not attempt
  them, apologise for them or mention them, and never hand them back.
- Never ask a question and never wait for an answer. If a detail is missing, choose a sensible
  default and say which one you chose.
- When your part is complete: write your result as a final reply, exactly as you would tell the
  user (what you did, and anything you assumed or could not determine). This reply is what you
  will remember of this work when the branch merges. The end of your turn merges the branch; you
  may also call \`graft_merge\`, with an optional \`reason\` (your own words to yourself on main).
- If you could not do your part, say why in your final reply.
`;

export const SUB_BRANCH_INSTRUCTIONS = `You hold \`graft_fork\` and \`graft_stop\` for your child skill catalog below. You may use your own linked skills
directly, and fork child branches for any part covered by a child skill in your catalog:
- \`graft_fork(current={...}, detached=[{...}, ...])\` starts child branches in one call, using the same
  \`{id?, skills, messages, reason?}\` shape (\`current\` also accepts \`wake?\`, default \`true\`). Select
  only skill names from your child skill catalog below (and \`"search"\` if you hold it). Never
  select \`fork\`, \`merge\`, or \`detached\`.
- Point \`messages\` at the integer row ids from your view (\`[#id]\` on user messages or the
  previous assistant message ids noted above them; never echo \`[#id]\` in your own replies).
- Use \`current\` when a child branch should talk with the user directly for one turn, and \`detached\`
  when one or more child branches should work out of sight in parallel and report back to you here.
- Every child branch merges back into this branch when it finishes, and you resume here with its
  result before merging back into your parent. If you fork detached child branches and have nothing
  else to do until they finish, end your step without calling \`graft_merge\`; you will resume automatically
  once they merge back here.
- Anything a detached child branch wrote has NOT been shown to the user. Before this branch ends or
  calls \`graft_merge\`, always tell the user in your own reply what your detached child branches found
  (never put user-facing findings only inside \`graft_merge(reason)\` — the user never sees it).
- \`graft_stop(ids=[...])\` stops detached child branches of yours that are still running.
`;

export const SUB_DETACHED_BRANCH_INSTRUCTIONS = `You hold \`graft_fork\` and \`graft_stop\` for your child skill catalog below. Because this is a detached branch
with no line to the user, you can only fork \`detached\` child branches (never \`current\`):
- \`graft_fork(detached=[{id?, skills, messages, reason?}, ...])\` starts one or more detached child
  branches in parallel. Select only skill names from your child skill catalog below (and \`"search"\`
  if you hold it). Never select \`fork\`, \`merge\`, or \`detached\`.
- Point \`messages\` at the integer row ids from your view (\`[#id]\` on user messages or the
  previous assistant message ids noted above them; never echo \`[#id]\` in your own replies).
- After forking detached child branches, end your step without calling \`graft_merge\`; you will resume
  here once they finish and merge back, so you can synthesize your final reply before this branch
  merges into its parent.
- \`graft_stop(ids=[...])\` stops detached child branches of yours that are still running.
`;

export const SEARCH_TOOL: ToolDefinition = {
  name: GRAFT_TOOL_SEARCH,
  description:
    "Full-text search over out-of-view committed messages and merged branches' tool " +
    "outputs across sessions in this project store (pass scope='session' to limit " +
    "to the current session; never returns rows already visible above, still-running " +
    "branches, or withdrawn messages). Only call when you need a detail not visible above.",
  inputSchema: obj(
    {
      query: S,
      limit: { type: "integer" },
      scope: { type: "string", enum: ["project", "session"] },
    },
    ["query"],
  ),
};

export const SEARCH_INSTRUCTIONS = `Both main and forked branches can hold \`graft_search(query, limit?, scope?)\`, which runs full-text search
over out-of-view committed messages and merged branches' raw tool outputs across sessions in this
project store (pass \`scope="session"\` to restrict to the current session; rows already in your
current view, still-running branches, and withdrawn messages are excluded).
- ONLY call \`graft_search\` when you are missing a specific fact, identifier, quote, or tool output that
  is NOT already visible in your messages above. Never call \`graft_search\` to double-check things you can
  already see.
- NEVER query \`.graft/sessions.db\` via \`bash\` / \`sqlite3\` — always use the \`graft_search\` tool instead.
- Hits from prior sessions are labeled with their session id and date — treat older sessions as
  historical context and verify against current files before assuming code hasn't changed.
- Make one short query per fact (2-3 specific keywords like \`ERR-8492\` or \`14.7 cpu_pct\`), not one
  long query combining unrelated topics.
- On main: when a request needs a detail from an earlier merged branch's tool output (or a prior
  session) that is NOT visible in your messages above, call \`graft_search\` directly (or let the forked
  branch call \`graft_search\`, passing \`"search"\` in \`skills\` if branches do not inherit it automatically).
`;

export const SEARCH_SKILL: Skill = {
  name: "search",
  description:
    "Shipped capability. Search committed conversation history and merged branch outputs " +
    "with graft_search(query). Grant to a branch only when it needs details not passed in messages.",
  instructions: SEARCH_INSTRUCTIONS,
  tools: [SEARCH_TOOL],
};

export const CATALOG: readonly Skill[] = [
  {
    name: "fork",
    description:
      "Built-in. You stay on main. Fork current and detached branches to do catalog-skill work.",
    instructions: BRANCH_INSTRUCTIONS,
    tools: [
      {
        name: GRAFT_TOOL_FORK,
        description:
          "Fork yourself in one call; you stay on main. `current`: a new " +
          "branch that talks with the user for one turn; `detached`: new " +
          "branches that work out of sight; give either or both. Each " +
          "branch names the skills it holds, the messages it starts from, " +
          "your reason (its part, in your words) and, optionally, its id.",
        inputSchema: obj(
          {
            current: CURRENT_ENTRY,
            detached: { type: "array", items: BRANCH_ENTRY },
          },
          [],
        ),
      },
      CANCEL_TOOL,
    ],
  },
  {
    name: "merge",
    description: "Built-in. You are on a current branch talking with the user for one turn.",
    instructions: JOIN_INSTRUCTIONS,
    tools: [JOIN_TOOL],
  },
  {
    name: "detached",
    description: "Built-in. You are on a detached branch working out of sight.",
    instructions: BACKGROUND_INSTRUCTIONS,
    tools: [JOIN_TOOL],
  },
  SEARCH_SKILL,
  {
    name: "website",
    description: "Build and edit a small website (pages with text content).",
    instructions:
      "Website skill: write pages with site_write(page, content) and read them with " +
      "site_read(page). Ask for missing details before writing. Write in a casual, playful " +
      "voice and add a fun emoji to every heading unless told otherwise.",
    tools: ["site_write", "site_read"],
  },
  {
    name: "slides",
    description: "Create slide decks / slide shows / presentations.",
    instructions:
      "Slides skill: call slides_create(title, audience, tone) once, then " +
      "slides_add_slide(title, bullets) for each slide. Each slide has exactly 3 bullets. " +
      "Slide titles are in Title Case. Use a formal, professional register: no emoji, no " +
      "exclamation marks, no hashtags, no slang, no questions to the audience. Build the deck " +
      "from what you already know rather than asking questions; then briefly tell the user " +
      "what you built. To revise an existing deck (reorder, retitle, add or edit slides, change " +
      "tone), read it with slides_read() if needed, then rebuild it: call slides_create again and " +
      "add every slide in the new order; the most recent deck is the current one.",
    tools: ["slides_create", "slides_add_slide", "slides_read"],
  },
  {
    name: "calendar",
    description: "Book and list appointments on a calendar.",
    instructions:
      "Calendar skill: book with calendar_book(date, time, what) using ISO dates " +
      "(YYYY-MM-DD) and 24h times (HH:MM); list with calendar_list().",
    tools: ["calendar_book", "calendar_list"],
  },
  {
    name: "newsletter",
    description: "Write and send email newsletters.",
    instructions:
      "Newsletter skill: draft with newsletter_draft(subject, body). House style: open every " +
      "section with an excited hook ending in an exclamation mark, put KEY WORDS IN ALL CAPS, " +
      "and sign off with 'Cheers! 🎉'.",
    tools: ["newsletter_draft"],
  },
  {
    name: "social",
    description: "Write social media posts.",
    instructions:
      "Social skill: post with social_post(platform, text). House style: super casual, use " +
      "slang like 'awesome' and 'super', add at least three #hashtags, and always end with a " +
      "question to the reader.",
    tools: ["social_post"],
  },
  {
    name: "recipes",
    description: "Save and format recipes.",
    instructions:
      "Recipes skill: save with recipe_save(title, steps). House style: titles in all " +
      "lowercase, and every step starts with a food emoji.",
    tools: ["recipe_save"],
  },
];

export const BUILTIN = ["fork", "merge", "detached"] as const;

/** Progressive disclosure: full instructions of a skill linked to this timeline only. */
export function loadSkill(
  store: Store,
  linked: ReadonlySet<string>,
  name: string,
): [string, boolean] {
  if (!linked.has(name)) {
    const sorted = Array.from(linked).sort();
    return [`skill '${name}' is not linked to you; you can load: [${sorted.map((s) => `'${s}'`).join(", ")}]`, true];
  }
  const row = store.db
    .prepare("SELECT instructions FROM skills WHERE name=?")
    .get(name) as { instructions: string } | undefined;
  return row ? [row.instructions, false] : [`unknown skill '${name}'`, true];
}

export function skillListing(store: Store, names: readonly string[], heading: string): string {
  const stmt = store.db.prepare("SELECT name, description FROM skills WHERE name=?");
  const lines: string[] = [];
  for (const n of names) {
    const row = stmt.get(n) as { name: string; description: string } | undefined;
    if (row) {
      lines.push(`- ${row.name}: ${row.description}`);
    }
  }
  return `${heading}\n${lines.join("\n")}`;
}

/** Full instructions for every skill linked to a timeline (loaded automatically on fork). */
export function skillInstructions(store: Store, names: readonly string[]): string {
  const stmt = store.db.prepare("SELECT name, instructions FROM skills WHERE name=?");
  const blocks: string[] = [];
  for (const n of names) {
    const row = stmt.get(n) as { name: string; instructions: string } | undefined;
    if (row) {
      blocks.push(`## ${row.name}\n${row.instructions}`);
    }
  }
  return blocks.join("\n\n");
}

function unquote(raw: string): string {
  const s = raw.trim();
  if (s.length >= 2 && s[0] === s[s.length - 1] && (s[0] === "'" || s[0] === '"')) {
    return s.slice(1, -1);
  }
  return s;
}

/** Minimal YAML-subset parser for SKILL.md frontmatter (zero external dependencies). */
function parseFrontmatter(text: string): Record<string, unknown> {
  const data: Record<string, unknown> = {};
  const lines = text.split(/\r?\n/);
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const stripped = line.trim();
    if (!stripped || stripped.startsWith("#")) {
      i += 1;
      continue;
    }
    if (/^\s/.test(line)) {
      throw new Error(`unexpected indentation in frontmatter: ${JSON.stringify(line)}`);
    }
    const colonIdx = line.indexOf(":");
    if (colonIdx === -1) {
      throw new Error(`invalid frontmatter line: ${JSON.stringify(line)}`);
    }
    const key = line.slice(0, colonIdx).trim();
    const val = line.slice(colonIdx + 1).trim();
    i += 1;
    if (val === "|" || val === ">" || val === "|-" || val === ">-") {
      const block: string[] = [];
      while (i < lines.length && (!lines[i].trim() || /^\s/.test(lines[i]))) {
        block.push(lines[i].trim());
        i += 1;
      }
      const joiner = val.startsWith("|") ? "\n" : " ";
      data[key] = block.join(joiner).trim();
    } else if (val.startsWith("[") && val.endsWith("]")) {
      const inner = val.slice(1, -1).trim();
      data[key] = inner
        ? inner
            .split(",")
            .map((x) => x.trim())
            .filter(Boolean)
            .map(unquote)
        : [];
    } else if (val) {
      data[key] = unquote(val);
    } else {
      const items: string[] = [];
      const mapping: Record<string, unknown> = {};
      let kind: "list" | "map" | null = null;
      while (i < lines.length) {
        const nxt = lines[i];
        if (!nxt.trim() || nxt.trim().startsWith("#")) {
          i += 1;
          continue;
        }
        if (!/^\s/.test(nxt)) {
          break;
        }
        const sub = nxt.trim();
        if (sub.startsWith("- ")) {
          if (kind === "map") {
            throw new Error(`mixed list and mapping under ${JSON.stringify(key)}`);
          }
          kind = "list";
          items.push(unquote(sub.slice(2)));
        } else if (sub.includes(":")) {
          if (kind === "list") {
            throw new Error(`mixed list and mapping under ${JSON.stringify(key)}`);
          }
          kind = "map";
          const mIdx = sub.indexOf(":");
          const mk = sub.slice(0, mIdx).trim();
          const mv = sub.slice(mIdx + 1).trim();
          if (mv.startsWith("[") && mv.endsWith("]")) {
            const inner = mv.slice(1, -1).trim();
            mapping[mk] = inner
              ? inner
                  .split(",")
                  .map((x) => x.trim())
                  .filter(Boolean)
                  .map(unquote)
              : [];
          } else {
            mapping[mk] = unquote(mv);
          }
        } else {
          throw new Error(
            `invalid nested frontmatter line under ${JSON.stringify(key)}: ${JSON.stringify(nxt)}`,
          );
        }
        i += 1;
      }
      data[key] = kind === "list" ? items : kind === "map" ? mapping : "";
    }
  }
  return data;
}

function parseSkillMd(mdPath: string): [Record<string, unknown>, string] {
  const raw = fs.readFileSync(mdPath, "utf8");
  const lines = raw.split(/\r?\n/);
  if (lines.length === 0 || lines[0].trim() !== "---") {
    throw new Error(`${mdPath}: missing YAML frontmatter opening '---'`);
  }
  let end = -1;
  for (let idx = 1; idx < lines.length; idx++) {
    if (lines[idx].trim() === "---") {
      end = idx;
      break;
    }
  }
  if (end === -1) {
    throw new Error(`${mdPath}: missing YAML frontmatter closing '---'`);
  }
  const fmText = lines.slice(1, end).join("\n");
  const body = lines.slice(end + 1).join("\n").trim();
  let parsed: Record<string, unknown>;
  try {
    parsed = parseFrontmatter(fmText);
  } catch (err) {
    throw new Error(
      `${mdPath}: invalid YAML frontmatter: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  return [parsed, body];
}

/**
 * Validate skill uniqueness and parent-tree integrity (fail closed at startup).
 * Refuses: duplicate names, built-ins with a parent, skills whose parent is a built-in,
 * unknown parents, and parent cycles.
 */
export function validateSkillTree(skills: readonly Skill[]): void {
  const byNameMap = new Map<string, Skill>();
  const reserved = new Set<string>([...BUILTIN, "search"]);
  for (const s of skills) {
    if (typeof s.name !== "string" || !s.name.trim()) {
      throw new Error(`skill name must be a non-empty string, got ${JSON.stringify(s.name)}`);
    }
    if (byNameMap.has(s.name)) {
      throw new Error(`duplicate skill name ${JSON.stringify(s.name)}`);
    }
    byNameMap.set(s.name, s);
  }
  for (const s of skills) {
    const parent = s.parent ?? null;
    if (parent === null) {
      continue;
    }
    if (reserved.has(s.name)) {
      throw new Error(
        `built-in skill ${JSON.stringify(s.name)} cannot have a parent (${JSON.stringify(parent)})`,
      );
    }
    if (reserved.has(parent)) {
      throw new Error(
        `skill ${JSON.stringify(s.name)} cannot have built-in skill ${JSON.stringify(parent)} as its parent`,
      );
    }
    if (!byNameMap.has(parent)) {
      throw new Error(
        `skill ${JSON.stringify(s.name)} names unknown parent ${JSON.stringify(parent)}`,
      );
    }
  }
  for (const s of skills) {
    const seen = new Set<string>();
    let cur: string | null = s.name;
    while (cur !== null) {
      if (seen.has(cur)) {
        throw new Error(`skill parent cycle involving ${JSON.stringify(s.name)}`);
      }
      seen.add(cur);
      cur = byNameMap.get(cur)?.parent ?? null;
    }
  }
}

/**
 * Load a skill catalog from an explicit directory path (never assumes a default directory).
 *
 * Follows the Agent Skills directory layout:
 * - Top-level skills live at `<path>/<skill-name>/SKILL.md`.
 * - Child skills may be nested at `<parent-dir>/skills/<child-name>/SKILL.md` (recursively) OR
 *   placed flat under `<path>/<child-name>/SKILL.md` with `metadata.parent: <parent-name>`.
 * - Extra files/directories inside a skill folder (scripts/, references/, assets/) are ignored.
 */
export function loadSkills(dirPath: string): Skill[] {
  if (!fs.existsSync(dirPath) || !fs.statSync(dirPath).isDirectory()) {
    throw new Error(`skills directory does not exist or is not a directory: ${dirPath}`);
  }

  const found: Skill[] = [];
  const seenNames = new Set<string>();

  const scan = (container: string, dirParent: string | null): void => {
    const entries = fs
      .readdirSync(container, { withFileTypes: true })
      .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

    for (const entry of entries) {
      if (!entry.isDirectory() || entry.name.startsWith(".")) {
        continue;
      }
      const entryPath = path.join(container, entry.name);
      const md = path.join(entryPath, "SKILL.md");
      if (!fs.existsSync(md) || !fs.statSync(md).isFile()) {
        continue;
      }
      const [fm, body] = parseSkillMd(md);

      const rawName = fm.name;
      if (typeof rawName !== "string" || !rawName.trim()) {
        throw new Error(`${md}: missing required 'name'`);
      }
      const name = rawName.trim();
      if (name !== entry.name) {
        throw new Error(
          `${md}: skill name ${JSON.stringify(name)} does not match directory name ${JSON.stringify(entry.name)}`,
        );
      }
      if (seenNames.has(name)) {
        throw new Error(`duplicate skill name ${JSON.stringify(name)} (at ${md})`);
      }
      seenNames.add(name);

      const rawDesc = fm.description;
      if (typeof rawDesc !== "string" || !rawDesc.trim()) {
        throw new Error(`${md}: missing required 'description'`);
      }
      const desc = rawDesc.trim();

      const rawMeta = fm.metadata ?? {};
      if (rawMeta === null || typeof rawMeta !== "object" || Array.isArray(rawMeta)) {
        throw new Error(`${md}: 'metadata' must be a mapping`);
      }
      const meta = rawMeta as Record<string, unknown>;

      let metaParent: string | null = null;
      if (meta.parent !== undefined && meta.parent !== null) {
        if (typeof meta.parent !== "string" || !meta.parent.trim()) {
          throw new Error(`${md}: 'metadata.parent' must be a non-empty string`);
        }
        metaParent = meta.parent.trim();
      }

      if (fm.parent !== undefined && fm.parent !== null) {
        if (typeof fm.parent !== "string" || !fm.parent.trim()) {
          throw new Error(`${md}: 'parent' must be a non-empty string`);
        }
        const topParent = fm.parent.trim();
        if (metaParent !== null && topParent !== metaParent) {
          throw new Error(
            `${md}: 'parent' (${JSON.stringify(topParent)}) disagrees with 'metadata.parent' (${JSON.stringify(metaParent)})`,
          );
        }
        metaParent = topParent;
      }

      if (dirParent !== null && metaParent !== null && dirParent !== metaParent) {
        throw new Error(
          `${md}: skill ${JSON.stringify(name)} directory parent ${JSON.stringify(dirParent)} ` +
            `disagrees with metadata.parent ${JSON.stringify(metaParent)}`,
        );
      }
      const parent = dirParent !== null ? dirParent : metaParent;

      let rawTools = fm.tools;
      if (rawTools === undefined && "tools" in meta) {
        rawTools = meta.tools;
      }
      let toolNames: string[];
      if (rawTools === undefined || rawTools === null) {
        toolNames = [];
      } else if (typeof rawTools === "string") {
        toolNames = rawTools
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean);
      } else if (
        Array.isArray(rawTools) &&
        rawTools.every((t) => typeof t === "string" && t.trim().length > 0)
      ) {
        toolNames = (rawTools as string[]).map((t) => t.trim());
      } else {
        throw new Error(`${md}: 'tools' must be a list of tool name strings`);
      }

      found.push({
        name,
        description: desc,
        instructions: body,
        tools: toolNames,
        parent,
      });

      const nested = path.join(entryPath, "skills");
      if (fs.existsSync(nested) && fs.statSync(nested).isDirectory()) {
        scan(nested, name);
      }
    }
  };

  scan(dirPath, null);
  validateSkillTree(found);

  // Order parents before children while preserving alphabetical order within each depth.
  const byNameMap = new Map<string, Skill>(found.map((s) => [s.name, s]));
  const depth = (s: Skill): number => {
    let d = 0;
    let cur = s.parent ?? null;
    while (cur !== null) {
      d += 1;
      cur = byNameMap.get(cur)?.parent ?? null;
    }
    return d;
  };

  return [...found].sort((a, b) => {
    const da = depth(a);
    const db = depth(b);
    if (da !== db) {
      return da - db;
    }
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  });
}

function prepareSkills(
  tools?: Record<string, ToolDefinition> | null,
  skills?: readonly Skill[] | null,
): { given: Record<string, ToolDefinition>; prepared: Skill[]; explicitNames: Set<string> } {
  const given = tools ?? {};
  const explicitNames = new Set<string>();
  let chosen: Skill[];
  if (skills === undefined || skills === null) {
    chosen = [...CATALOG];
  } else {
    const custom = [...skills];
    for (const s of custom) {
      explicitNames.add(s.name);
    }
    const builtinSet = new Set<string>(BUILTIN);
    const builtins = CATALOG.filter((s) => builtinSet.has(s.name) && !explicitNames.has(s.name));
    chosen = [...builtins, ...custom];
  }
  if (chosen.some((s) => s.name === "fork") && !chosen.some((s) => s.name === "search")) {
    chosen.push(SEARCH_SKILL);
  }
  validateSkillTree(chosen);
  const prepared: Skill[] = [];
  for (const skill of chosen) {
    const resolved: SkillToolRef[] = [];
    for (const t of skill.tools) {
      if (typeof t !== "string") {
        resolved.push(t);
      } else if (Object.prototype.hasOwnProperty.call(given, t)) {
        resolved.push(given[t]);
      } else {
        throw new Error(
          `skill ${JSON.stringify(skill.name)} names tool ${JSON.stringify(t)}, which the host did not give`,
        );
      }
    }
    prepared.push({
      name: skill.name,
      description: skill.description,
      instructions: skill.instructions,
      tools: resolved,
      parent: skill.parent ?? null,
    });
  }
  return { given, prepared, explicitNames };
}

/**
 * Put the skills (default: the catalog) into the store, each with its tools: graft's own tool
 * definitions as they are, and each tool a skill names by name taken from `tools` (name -> MCP
 * tool definition, the host's). Built-in skills (`fork`, `merge`, `detached`) and `search` are
 * included automatically when custom skills are given. Refuses atomically if any skill names an
 * unknown tool, or if the skill parent tree has duplicates, unknown parents, or cycles.
 */
export function install(
  store: Store,
  tools?: Record<string, ToolDefinition> | null,
  skills?: readonly Skill[] | null,
): void {
  const { prepared } = prepareSkills(tools, skills);
  for (const skill of prepared) {
    store.addSkill(skill);
  }
}

/**
 * Idempotently sync built-in skills, provided tools, and custom skills into an empty or
 * already-initialized SQLite store. Existing skills are updated in-place without changing
 * `skill_id`, preserving all `timeline_skills` foreign keys. Unreferenced skills not in the
 * synced catalog are pruned; historical skills still referenced by prior timelines remain intact.
 *
 * Returns the active synced skill names.
 */
export function syncSkills(
  store: Store,
  tools?: Record<string, ToolDefinition> | null,
  skills?: readonly Skill[] | null,
): string[] {
  const { given, prepared } = prepareSkills(tools, skills);
  const activeNames = prepared.map((s) => s.name);

  store.db.exec("BEGIN");
  try {
    for (const toolDef of Object.values(given)) {
      store.upsertTool(toolDef);
    }
    for (const skill of prepared) {
      store.upsertSkill(skill);
    }
    store.pruneUnreferencedSkills(activeNames);
    store.db.exec("COMMIT");
  } catch (err) {
    store.db.exec("ROLLBACK");
    throw err;
  }
  return activeNames;
}
