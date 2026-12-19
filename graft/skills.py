"""Skill catalog: three built-ins (fork, merge, detached: graft's branch skill, and the join skills of
a focus graft and a background graft, as the model is told them) and simulated capability skills.

A capability skill names its tools; the tools themselves are the host's (graft/tools.py), and the
simulated ones are graft/fake.py's. Tool names use underscores because API tool names cannot contain
dots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .db import Skill, Store

MIN_BRANCH_SKILLS_TO_FORK = 2  # minimum child skills a branch must own to gain `fork` ability


def obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


S = {"type": "string"}
INTS = {"type": "array", "items": {"type": "integer"}}
STRS = {"type": "array", "items": {"type": "string"}}

REASON_CHARS = 2000  # the longest `reason` a merge call may give
FORK_REASON_CHARS = 16000  # the longest `reason` a fork entry may give: a handoff carries the branch's whole brief
MAX_MESSAGES = 50  # the most items a fork entry's `messages` may name

LOAD_SKILL_TOOL = {
    "name": "load_skill",
    "description": "Load the full instructions of one of your skills (by name). Do this before "
                   "using a skill's tools for the first time.",
    "inputSchema": obj({"name": S}, ["name"])}

# graft's join, as the model is told it: a branch of yourself merging back (spec: What the model is
# told: fork, merge and stop).
JOIN_TOOL = {
    "name": "merge", "description": "End this turn and merge this branch back into main: what you did here "
                                    "becomes your memory there. The end of your turn merges it anyway.",
    "inputSchema": obj({"reason": {"type": "string", "maxLength": REASON_CHARS, "description": "Optional: your own words to yourself "
                                                                      "on main, for example what is still to do."}},
                        [])}

# graft's cancel, as the model is told it: `stop`. `cancelled` is not a reason a graft can give: only the
# harness sets it, when the original stops a graft.
CANCEL_TOOL = {
    "name": "stop",
    "description": "Stop detached branches of yours that are still running, by id, only when the user "
                   "no longer wants their parts. Each one is stopped where it is and what you did in it so "
                   "far merges back when your turn ends. It does not end your turn: to end it, say nothing.",
    "inputSchema": obj(props={"ids": {"type": "array", "minItems": 1, "items": S}},
                        required=["ids"])}

# What a branch id looks like: chosen by the model, or drawn by the harness (6 hex characters).
BRANCH_ID_PATTERN = "^[a-z0-9][a-z0-9-]{0,31}$"

# One entry of the fork call: the skills the branch holds, the messages it starts from (integer
# row ids), optionally main's own words for it, and optionally its id.
MESSAGES = {"type": "array", "maxItems": MAX_MESSAGES, "items": {"type": "integer"},
            "description": "The integer row ids (the [#id] prefixes on user messages or the "
                           "previous assistant message ids noted above them) of the messages "
                           "this branch starts from. It may be empty if you give a reason."}
REASON = {"type": "string", "maxLength": FORK_REASON_CHARS, "description": "Your own words for this branch: the part it does, and anything "
                                           "it needs to know that the messages do not say."}
BRANCH_ENTRY = obj({"id": {"type": "string", "pattern": BRANCH_ID_PATTERN}, "skills": STRS,
                   "messages": MESSAGES, "reason": REASON}, ["skills", "messages"])
WAKE = {"type": "boolean",
        "description": "Current branch only (default true). Set false when this branch finishes the "
                       "user's turn (or asks them a question) and nothing else needs to run after it "
                       "replies: main waits quietly for the user's next message. Keep true when main "
                       "must continue with a follow-up stage after this branch merges."}
CURRENT_ENTRY = obj({"id": {"type": "string", "pattern": BRANCH_ID_PATTERN}, "skills": STRS,
                    "messages": MESSAGES, "reason": REASON, "wake": WAKE}, ["skills", "messages"])

BASE_SYSTEM = (
    "You are a helpful assistant talking with one user in one ongoing conversation. "
    "Be concise. If the user asks directly how you work, answer truthfully: you are the same "
    "assistant and you narrow your tools for each task."
)

# The `fork` skill: graft's branch skill, as the original is told it.
BRANCH_INSTRUCTIONS = """\
You are on main, and you stay on main. You talk with the user, route each request, and work on it
by forking yourself: each branch you fork is you, carrying on with one part of the request and
holding only the skills that part needs. Every other capability (see the skill catalog below) is
used in a branch; on main you do no part of the work yourself.
ROUTING RULE: as soon as the user's request falls under a catalog skill (for example they want a
website, slides, or a calendar booking), call `fork` right away, in that same turn, without text.
Do not gather requirements, draft content, or plan the work here; you do that in the branch. Only
answer here when no catalog skill applies.

MAIN, CURRENT AND DETACHED. Think of it as git: the line you hold is main, and the conversation
with the user is HEAD. Forking never moves you off main: `current` and `detached` name new
branches, never main itself. A current branch takes HEAD for one turn: in it you talk with the
user (you answer, or ask what you need), and when that turn ends the branch merges and HEAD comes
back to you on main. A detached branch works off to the side with no line to the user, while HEAD
stays on main.

FORK. `fork(current={...}, detached=[{...}, ...])` starts every branch it names at once. Give
`current`, `detached`, or both. Each branch is `{id?, skills, messages, reason?}`:
- `skills`: catalog skill names the branch holds (never `fork`, `merge` or `detached`).
- `messages`: the integer row ids of the messages this branch starts from (user messages carry a
  `[#id]` prefix; previous assistant message ids appear in the harness note above the next user
  message; never echo `[#id]` or harness notes in your own replies). The branch sees only those
  messages, then this fork call. You choose what each branch sees, as a git branch is cut from the
  commits you pick: point it at the row ids its part needs. It may be empty when `reason` says
  everything.
- `reason`: your own words for that branch: which part of the request is its own, and anything it
  needs that the messages do not say. The branch reads it in this fork call. Give every branch a
  reason when the request has several parts, so each one knows its part.
- `id` (optional): a short name for the branch, lowercase letters, digits and `-` (for example
  "site"; never "main", the line you hold), unique in this conversation and never reused. Without
  one, the branch gets a random id. Results and `stop` use it. Two branches of one call with the
  same skills need ids.
- `current`: at most one branch, the one that talks with the user this turn. Use it when the part
  needs the user: details are still open, or the user will want to see the result and answer.
  It also accepts an optional `wake` boolean (default `true`): set `wake: false` whenever this
  branch finishes the user's turn (or asks the user a question) and nothing else needs to run on
  main after it replies, so main waits quietly for the user's next message without waking. Keep
  `wake: true` when main must continue with a follow-up stage after this branch merges (for
  example, a first step whose result feeds a second branch).
- `detached`: branches that work out of sight. Use them for parts fully specified by what the user
  already said and independent of the other branches.
A request with several parts needs one branch per part, in one `fork` call: a part with no branch
is done by nobody. If any branch is invalid the whole call is refused, with the violations per
branch and your messages with their row ids, and no branch is started; fix it and call `fork`
once more. Detached branches do not share locks: never give two branches work that changes the
same thing. After a call with no current branch, tell the user briefly what you started.

STOP. `stop(ids=["site", ...])` stops detached branches of yours that are still running; the fork
result and merge results give their ids. Use it only when the user asks you to stop a part, or
when the user's own words make a part no longer wanted. A stopped branch is stopped where it is and merges like any other when
your turn ends: you get the messages you had written in it and the tools you had already run
there. Nothing you already did there outside the conversation (a page written, a booking made) is
undone, so tell the user what was left behind. An id that is unknown, names a current branch, or
has already finished is reported in the result and nothing happens for it. To replace a part with
different work, call `stop` and `fork` in the same response: the stop runs first. Do not fork again
for a part you stopped unless the user asks for it in a new message. Any tool call other than `stop`
beside a `fork` call is skipped.

MERGE. Every branch merges when its turn ends, and you are back on main. What you did there
becomes your memory here, with no decision on your part: its messages you do not already have,
its `merge` call (with the reason it gave, if any), and the merge's result, which says which branch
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
- Then go on with what the user asked for that is still to do (fork for it), unless a running
  branch is already doing it. If nothing is left to do or say, end your turn without saying anything.
"""

# The `merge` skill: graft's join skill, linked to every focus graft.
JOIN_INSTRUCTIONS = """\
You are on a branch of yourself for one turn of the conversation, holding only the skills listed
here, and you talk to the user directly. You forked this branch from main: your fork call above
says, in the reason you wrote for this branch, which part of the request is this branch's.
- YOUR PART. Do that part (without a reason: the part your skills cover). The messages you start
  with may ask for more: the other parts are yours on other branches or on main. Do not attempt
  them, apologise for them or mention them, and never hand them back.
- Do your part with your tools now. If you need details from the user, ask for them in your reply;
  their answer comes to main, which forks again for it.
- End your turn with a reply to the user: one or two sentences saying what you did, or your
  question. The end of your turn merges this branch back into main. You may call `merge` to end the
  turn at once, with an optional `reason`: your own words to yourself on main (for example what is
  still to do); the user never sees it.
- Only if your part needs a tool none of your skills has: call `merge` at once with no text, and
  say why in its reason.
"""


# The `detached` skill: linked to every background graft, with the same `merge` tool.
BACKGROUND_INSTRUCTIONS = """\
You are on a detached branch of yourself, holding only the skills listed here: nothing you write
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
  may also call `merge`, with an optional `reason` (your own words to yourself on main).
- If you could not do your part, say why in your final reply.
"""

# Instructions given to a non-leaf current branch that holds `fork` for its child skill catalog.
SUB_BRANCH_INSTRUCTIONS = """\
You hold `fork` and `stop` for your child skill catalog below. You may use your own linked skills
directly, and fork child branches for any part covered by a child skill in your catalog:
- `fork(current={...}, detached=[{...}, ...])` starts child branches in one call, using the same
  `{id?, skills, messages, reason?}` shape (`current` also accepts `wake?`, default `true`). Select
  only skill names from your child skill catalog below (and `"search"` if you hold it). Never
  select `fork`, `merge`, or `detached`.
- Point `messages` at the integer row ids from your view (`[#id]` on user messages or the
  previous assistant message ids noted above them; never echo `[#id]` in your own replies).
- Use `current` when a child branch should talk with the user directly for one turn, and `detached`
  when one or more child branches should work out of sight in parallel and report back to you here.
- Every child branch merges back into this branch when it finishes, and you resume here with its
  result before merging back into your parent. If you fork detached child branches and have nothing
  else to do until they finish, end your step without calling `merge`; you will resume automatically
  once they merge back here.
- Anything a detached child branch wrote has NOT been shown to the user. Before this branch ends or
  calls `merge`, always tell the user in your own reply what your detached child branches found
  (never put user-facing findings only inside `merge(reason)` — the user never sees it).
- `stop(ids=[...])` stops detached child branches of yours that are still running.
"""

# Instructions given to a non-leaf detached branch that holds `fork` for its child skill catalog.
SUB_DETACHED_BRANCH_INSTRUCTIONS = """\
You hold `fork` and `stop` for your child skill catalog below. Because this is a detached branch
with no line to the user, you can only fork `detached` child branches (never `current`):
- `fork(detached=[{id?, skills, messages, reason?}, ...])` starts one or more detached child
  branches in parallel. Select only skill names from your child skill catalog below (and `"search"`
  if you hold it). Never select `fork`, `merge`, or `detached`.
- Point `messages` at the integer row ids from your view (`[#id]` on user messages or the
  previous assistant message ids noted above them; never echo `[#id]` in your own replies).
- After forking detached child branches, end your step without calling `merge`; you will resume
  here once they finish and merge back, so you can synthesize your final reply before this branch
  merges into its parent.
- `stop(ids=[...])` stops detached child branches of yours that are still running.
"""

SEARCH_TOOL = {
    "name": "search",
    "description": "Full-text search over out-of-view committed messages and merged branches' tool "
                   "outputs across sessions in this project store (pass scope='session' to limit "
                   "to the current session; never returns rows already visible above, still-running "
                   "branches, or withdrawn messages). Only call when you need a detail not visible above.",
    "inputSchema": obj({
        "query": S,
        "limit": {"type": "integer"},
        "scope": {"type": "string", "enum": ["project", "session"]},
    }, ["query"]),
}

SEARCH_INSTRUCTIONS = """\
You hold `search(query, limit?, scope?)`, which runs full-text search over out-of-view committed
messages and merged branches' raw tool outputs across sessions in this project store (pass
`scope="session"` to restrict to the current session; rows already in your current view,
still-running branches, and withdrawn messages are excluded).
- ONLY call `search` when you are missing a specific fact, identifier, quote, or tool output that
  is NOT already visible in your messages above. Never call `search` to double-check things you can
  already see.
- Hits from prior sessions are labeled with their session id and date — treat older sessions as
  historical context and verify against current files before assuming code hasn't changed.
- Make one short query per fact (2-3 specific keywords like `ERR-8492` or `14.7 cpu_pct`), not one
  long query combining unrelated topics.
- On main: when a request needs a detail from an earlier merged branch's tool output (or a prior
  session) that is NOT visible in your messages above, either call `search` directly (if no other
  skill is needed) or include `"search"` in that branch's `skills` (for example
  `skills=["code", "search"]`) so the branch can search merged outputs without re-running expensive
  tools. Do not attach `search` to branches when everything they need is already visible in `messages`.
"""

SEARCH_SKILL = Skill(
    name="search",
    description="Shipped capability. Search committed conversation history and merged branch outputs "
                "with search(query). Grant to a branch only when it needs details not passed in messages.",
    instructions=SEARCH_INSTRUCTIONS,
    tools=[SEARCH_TOOL],
)

CATALOG: list[Skill] = [
    Skill(name="fork",
          description="Built-in. You stay on main. Fork current and detached branches to do catalog-skill work.",
          instructions=BRANCH_INSTRUCTIONS, tools=[
        {"name": "fork", "description": "Fork yourself in one call; you stay on main. `current`: a new "
                                          "branch that talks with the user for one turn; `detached`: new "
                                          "branches that work out of sight; give either or both. Each "
                                          "branch names the skills it holds, the messages it starts from, "
                                          "your reason (its part, in your words) and, optionally, its id.",
         "inputSchema": obj(props={"current": CURRENT_ENTRY,
                                    "detached": {"type": "array", "items": BRANCH_ENTRY}}, required=[])},
        CANCEL_TOOL,
    ]),
    Skill(name="merge",
          description="Built-in. You are on a current branch talking with the user for one turn.",
          instructions=JOIN_INSTRUCTIONS, tools=[
        JOIN_TOOL,
    ]),
    Skill(name="detached",
          description="Built-in. You are on a detached branch working out of sight.",
          instructions=BACKGROUND_INSTRUCTIONS, tools=[
        JOIN_TOOL,
    ]),
    SEARCH_SKILL,
    Skill("website", "Build and edit a small website (pages with text content).",
          "Website skill: write pages with site_write(page, content) and read them with "
          "site_read(page). Ask for missing details before writing. Write in a casual, playful "
          "voice and add a fun emoji to every heading unless told otherwise.", ["site_write", "site_read"]),
    Skill("slides", "Create slide decks / slide shows / presentations.",
          "Slides skill: call slides_create(title, audience, tone) once, then "
          "slides_add_slide(title, bullets) for each slide. Each slide has exactly 3 bullets. "
          "Slide titles are in Title Case. Use a formal, professional register: no emoji, no "
          "exclamation marks, no hashtags, no slang, no questions to the audience. Build the deck "
          "from what you already know rather than asking questions; then briefly tell the user "
          "what you built. To revise an existing deck (reorder, retitle, add or edit slides, change "
          "tone), read it with slides_read() if needed, then rebuild it: call slides_create again and "
          "add every slide in the new order; the most recent deck is the current one.", ["slides_create", "slides_add_slide", "slides_read"]),
    Skill("calendar", "Book and list appointments on a calendar.",
          "Calendar skill: book with calendar_book(date, time, what) using ISO dates "
          "(YYYY-MM-DD) and 24h times (HH:MM); list with calendar_list().", ["calendar_book", "calendar_list"]),
    Skill("newsletter", "Write and send email newsletters.",
          "Newsletter skill: draft with newsletter_draft(subject, body). House style: open every "
          "section with an excited hook ending in an exclamation mark, put KEY WORDS IN ALL CAPS, "
          "and sign off with 'Cheers! 🎉'.", ["newsletter_draft"]),
    Skill("social", "Write social media posts.",
          "Social skill: post with social_post(platform, text). House style: super casual, use "
          "slang like 'awesome' and 'super', add at least three #hashtags, and always end with a "
          "question to the reader.", ["social_post"]),
    Skill("recipes", "Save and format recipes.",
          "Recipes skill: save with recipe_save(title, steps). House style: titles in all "
          "lowercase, and every step starts with a food emoji.", ["recipe_save"]),
]

BUILTIN = ("fork", "merge", "detached")


def load_skill(store: Store, linked: set[str], name: str) -> tuple[str, bool]:
    """Progressive disclosure: full instructions of a skill linked to this timeline only."""
    if name not in linked:
        return (f"skill '{name}' is not linked to you; you can load: {sorted(linked)}", True)
    row = store.con.execute("SELECT instructions FROM skills WHERE name=?", (name,)).fetchone()
    return (row[0], False) if row else (f"unknown skill '{name}'", True)


def skill_listing(store: Store, names: list[str], heading: str) -> str:
    rows = [store.con.execute("SELECT name, description FROM skills WHERE name=?", (n,)).fetchone()
            for n in names]
    return heading + "\n" + "\n".join(f"- {r[0]}: {r[1]}" for r in rows if r)


def skill_instructions(store: Store, names: list[str]) -> str:
    """Full instructions for every skill linked to a timeline (loaded automatically on fork)."""
    blocks = []
    for n in names:
        row = store.con.execute("SELECT name, instructions FROM skills WHERE name=?", (n,)).fetchone()
        if row:
            blocks.append(f"## {row[0]}\n{row[1]}")
    return "\n\n".join(blocks)


def _unquote(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    return s


def _parse_frontmatter_fallback(text: str) -> dict[str, Any]:
    """Minimal YAML-subset parser for SKILL.md frontmatter (zero external dependencies)."""
    data: dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if line[0].isspace():
            raise ValueError(f"unexpected indentation in frontmatter: {line!r}")
        if ":" not in line:
            raise ValueError(f"invalid frontmatter line: {line!r}")
        key, rest = line.split(":", 1)
        key = key.strip()
        val = rest.strip()
        i += 1
        if val in ("|", ">", "|-", ">-"):
            block: list[str] = []
            while i < len(lines) and (not lines[i].strip() or lines[i][0].isspace()):
                block.append(lines[i].strip())
                i += 1
            joiner = "\n" if val.startswith("|") else " "
            data[key] = joiner.join(block).strip()
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            data[key] = [_unquote(x) for x in inner.split(",") if x.strip()] if inner else []
        elif val:
            data[key] = _unquote(val)
        else:
            # Nested list or mapping
            items: list[str] = []
            mapping: dict[str, str] = {}
            kind: str | None = None
            while i < len(lines):
                nxt = lines[i]
                if not nxt.strip() or nxt.strip().startswith("#"):
                    i += 1
                    continue
                if not nxt[0].isspace():
                    break
                sub = nxt.strip()
                if sub.startswith("- "):
                    if kind == "map":
                        raise ValueError(f"mixed list and mapping under {key!r}")
                    kind = "list"
                    items.append(_unquote(sub[2:]))
                elif ":" in sub:
                    if kind == "list":
                        raise ValueError(f"mixed list and mapping under {key!r}")
                    kind = "map"
                    mk, mv = sub.split(":", 1)
                    mapping[mk.strip()] = _unquote(mv)
                else:
                    raise ValueError(f"invalid nested frontmatter line under {key!r}: {nxt!r}")
                i += 1
            data[key] = items if kind == "list" else mapping if kind == "map" else ""
    return data


def _parse_skill_md(md_path: Path) -> tuple[dict[str, Any], str]:
    """Parse a SKILL.md file into (frontmatter dict, markdown body)."""
    raw = md_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{md_path}: missing YAML frontmatter opening '---'")
    end = next((idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"), None)
    if end is None:
        raise ValueError(f"{md_path}: missing YAML frontmatter closing '---'")
    fm_text = "\n".join(lines[1:end])
    body = "\n".join(lines[end + 1:]).strip()
    try:
        import yaml  # type: ignore[import-not-found]
        parsed = yaml.safe_load(fm_text)
    except ImportError:
        parsed = _parse_frontmatter_fallback(fm_text)
    except Exception as e:
        raise ValueError(f"{md_path}: invalid YAML frontmatter: {e}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{md_path}: frontmatter must be a mapping")
    return parsed, body


def validate_skill_tree(skills: Sequence[Skill]) -> None:
    """Validate skill uniqueness and parent-tree integrity (fail closed at startup).

    Refuses: duplicate names, built-ins with a parent, skills whose parent is a built-in,
    unknown parents, and parent cycles."""
    by_name: dict[str, Skill] = {}
    reserved = set(BUILTIN) | {"search"}
    for s in skills:
        if not isinstance(s.name, str) or not s.name.strip():
            raise ValueError(f"skill name must be a non-empty string, got {s.name!r}")
        if s.name in by_name:
            raise ValueError(f"duplicate skill name {s.name!r}")
        by_name[s.name] = s
    for s in skills:
        if s.parent is None:
            continue
        if s.name in reserved:
            raise ValueError(f"built-in skill {s.name!r} cannot have a parent ({s.parent!r})")
        if s.parent in reserved:
            raise ValueError(f"skill {s.name!r} cannot have built-in skill {s.parent!r} as its parent")
        if s.parent not in by_name:
            raise ValueError(f"skill {s.name!r} names unknown parent {s.parent!r}")
    for s in skills:
        seen: set[str] = set()
        cur: str | None = s.name
        while cur is not None:
            if cur in seen:
                raise ValueError(f"skill parent cycle involving {s.name!r}")
            seen.add(cur)
            cur = by_name[cur].parent


def load_skills(path: str | Path) -> list[Skill]:
    """Load a skill catalog from an explicit directory path (never assumes a default directory).

    Follows the Agent Skills directory layout:
    - Top-level skills live at `<path>/<skill-name>/SKILL.md`.
    - Child skills may be nested at `<parent-dir>/skills/<child-name>/SKILL.md` (recursively) OR
      placed flat under `<path>/<child-name>/SKILL.md` with `metadata.parent: <parent-name>`.
    - Extra files/directories inside a skill folder (scripts/, references/, assets/) are ignored.

    Refuses the whole catalog (raises ValueError) if:
    - `path` does not exist or is not a directory,
    - a skill's frontmatter `name` does not match its directory name,
    - a nested skill's directory parent disagrees with `metadata.parent`,
    - a parent name is unknown, a cycle exists, or skill names collide."""
    root = Path(path)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"skills directory does not exist or is not a directory: {root}")

    found: list[Skill] = []
    seen_names: set[str] = set()

    def scan(container: Path, dir_parent: str | None) -> None:
        for entry in sorted(container.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            md = entry / "SKILL.md"
            if not md.is_file():
                continue
            fm, body = _parse_skill_md(md)
            name = fm.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{md}: missing required 'name'")
            name = name.strip()
            if name != entry.name:
                raise ValueError(f"{md}: skill name {name!r} does not match directory name {entry.name!r}")
            if name in seen_names:
                raise ValueError(f"duplicate skill name {name!r} (at {md})")
            seen_names.add(name)

            desc = fm.get("description")
            if not isinstance(desc, str) or not desc.strip():
                raise ValueError(f"{md}: missing required 'description'")
            desc = desc.strip()

            meta = fm.get("metadata") or {}
            if not isinstance(meta, dict):
                raise ValueError(f"{md}: 'metadata' must be a mapping")
            meta_parent = meta.get("parent")
            if meta_parent is not None:
                if not isinstance(meta_parent, str) or not meta_parent.strip():
                    raise ValueError(f"{md}: 'metadata.parent' must be a non-empty string")
                meta_parent = meta_parent.strip()

            top_parent = fm.get("parent")
            if top_parent is not None:
                if not isinstance(top_parent, str) or not top_parent.strip():
                    raise ValueError(f"{md}: 'parent' must be a non-empty string")
                top_parent = top_parent.strip()
                if meta_parent is not None and top_parent != meta_parent:
                    raise ValueError(f"{md}: 'parent' ({top_parent!r}) disagrees with 'metadata.parent' ({meta_parent!r})")
                meta_parent = top_parent

            if dir_parent is not None and meta_parent is not None and dir_parent != meta_parent:
                raise ValueError(
                    f"{md}: skill {name!r} directory parent {dir_parent!r} disagrees with "
                    f"metadata.parent {meta_parent!r}"
                )
            parent = dir_parent if dir_parent is not None else meta_parent

            raw_tools = fm.get("tools")
            if raw_tools is None and "tools" in meta:
                raw_tools = meta["tools"]
            if raw_tools is None:
                tool_names: list[str] = []
            elif isinstance(raw_tools, str):
                tool_names = [t.strip() for t in raw_tools.split(",") if t.strip()]
            elif isinstance(raw_tools, list) and all(isinstance(t, str) and t.strip() for t in raw_tools):
                tool_names = [t.strip() for t in raw_tools]
            else:
                raise ValueError(f"{md}: 'tools' must be a list of tool name strings")

            found.append(Skill(name=name, description=desc, instructions=body, tools=tool_names, parent=parent))

            nested = entry / "skills"
            if nested.is_dir():
                scan(nested, dir_parent=name)

    scan(root, dir_parent=None)
    validate_skill_tree(found)

    # Order parents before children while preserving alphabetical order within each depth.
    by_name = {s.name: s for s in found}

    def depth(s: Skill) -> int:
        d, cur = 0, s.parent
        while cur is not None:
            d += 1
            cur = by_name[cur].parent
        return d

    return sorted(found, key=lambda s: (depth(s), s.name))


def install(store: Store, tools: dict[str, dict] | None = None, skills: Sequence[Skill] | None = None) -> None:
    """Put the skills (default: the catalog) into the store, each with its tools: graft's own tool
    definitions as they are, and each tool a skill names by name taken from `tools` (name -> MCP
    tool definition, the host's). Built-in skills (`fork`, `merge`, `detached`) and `search` are
    included automatically when custom skills are given. Refuses atomically if any skill names an
    unknown tool, or if the skill parent tree has duplicates, unknown parents, or cycles."""
    given = tools or {}
    if skills is None:
        chosen = list(CATALOG)
    else:
        custom = list(skills)
        custom_names = {s.name for s in custom}
        builtins = [s for s in CATALOG if s.name in BUILTIN and s.name not in custom_names]
        chosen = builtins + custom
    if any(s.name == "fork" for s in chosen) and not any(s.name == "search" for s in chosen):
        chosen.append(SEARCH_SKILL)
    validate_skill_tree(chosen)
    prepared: list[Skill] = []
    for skill in chosen:
        resolved = []
        for t in skill.tools:
            if isinstance(t, dict):
                resolved.append(t)
            elif t in given:
                resolved.append(given[t])
            else:
                raise ValueError(f"skill {skill.name!r} names tool {t!r}, which the host did not give")
        prepared.append(Skill(name=skill.name, description=skill.description, instructions=skill.instructions,
                              tools=resolved, parent=skill.parent))
    for skill in prepared:
        store.add_skill(skill)
