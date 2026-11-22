"""Tests for shared per-project SQLite stores, multi-session isolation, cross-session FTS5 search,
session resume, ACP `session/load`, and legacy single-session DB migration."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3

from graft.acp import ACPServer
from graft.agent import GraftAgent, GraftConfig
from graft.coding import CODING_SKILLS, CodingWorkspace, format_branches, format_search, format_sessions
from graft.db import Store
from graft.fake import _last_block, _row_ids, _text, _use, woken
from graft.providers import FakeProvider
from graft.sim import say


class _FakeIO:
    def __init__(self):
        self.buf = io.StringIO()
        self.messages: list[dict] = []

    def write(self, s: str) -> int:
        self.buf.write(s)
        for line in s.splitlines():
            if line.strip():
                self.messages.append(json.loads(line))
        return len(s)

    def flush(self) -> None:
        pass


def test_shared_project_db_multi_session_isolation_and_cross_session_search(tmp_path):
    """Two sessions in one project DB can reuse branch names, isolate A2A logs, and search
    each other's committed history (while respecting scope='session')."""
    (tmp_path / "incident.log").write_text("2026-11-19 ERR-9182 pool exhausted on shard-7\n", encoding="utf-8")
    db_path = str(tmp_path / ".graft" / "project.db")
    (tmp_path / ".graft").mkdir()

    # --- Session 1: forks `investigate`, reads incident.log (containing ERR-9182), merges
    def policy_s1(system, messages, tool_defs):
        names = {t["name"] for t in tool_defs}
        last = _last_block(messages)
        if "You are on main" in system:
            if woken(messages):
                return []
            return _use(tool="fork", current={
                "id": "investigate", "skills": ["explore"], "messages": _row_ids(messages)[-1:], "wake": False,
            })
        if "Read" in names:
            if last["type"] == "tool_result" and last.get("tool_use_id") == "rd-1":
                return _text("Found a database pool issue in incident.log.")
            return [{"type": "tool_use", "id": "rd-1", "name": "Read", "input": {"file_path": "incident.log"}}]
        return _text("ok")

    # --- Session 2: fresh session in same DB; forks SAME branch name `investigate`, uses search
    search_results: dict[str, str] = {}

    def policy_s2(system, messages, tool_defs):
        last = _last_block(messages)
        if "You are on main" in system:
            if last["type"] == "tool_result" and last.get("tool_use_id") == "sr-proj":
                search_results["project"] = str(last["content"])
                return [{"type": "tool_use", "id": "sr-sess", "name": "search",
                         "input": {"query": "ERR-9182", "scope": "session"}}]
            if last["type"] == "tool_result" and last.get("tool_use_id") == "sr-sess":
                search_results["session"] = str(last["content"])
                return _use(tool="fork", current={
                    "id": "investigate", "skills": ["explore"], "messages": _row_ids(messages)[-1:], "wake": False,
                })
            if woken(messages):
                return []
            return [{"type": "tool_use", "id": "sr-proj", "name": "search",
                     "input": {"query": "ERR-9182"}}]
        return _text("Confirmed from prior session.")

    async def go():
        store1 = Store(db_path)
        ws1 = CodingWorkspace(tmp_path)
        a1 = GraftAgent(
            store1, FakeProvider(policy_s1), tools=ws1.tools(),
            config=GraftConfig(skills=CODING_SKILLS, seeder=None, session_id="sess-alpha", cwd=str(tmp_path)),
        )
        async with a1:
            await say(a1, "Check incident.log")
            t1 = a1.list_tasks().tasks
            assert len(t1) == 1

        store2 = Store(db_path)
        ws2 = CodingWorkspace(tmp_path)
        a2 = GraftAgent(
            store2, FakeProvider(policy_s2), tools=ws2.tools(),
            config=GraftConfig(skills=CODING_SKILLS, seeder=None, session_id="sess-beta", cwd=str(tmp_path)),
        )
        async with a2:
            await say(a2, "Did we see ERR-9182 before?")
            t2 = a2.list_tasks().tasks
            assert len(t2) == 1
            assert t2[0].id != t1[0].id  # A2A event logs isolated per session

        # Verify project-wide search found sess-alpha's merged Read output with session tag & date
        assert "ERR-9182" in search_results["project"]
        assert "session:sess-alpha" in search_results["project"]
        assert "investigate" in search_results["project"]
        assert "tool:Read" in search_results["project"]

        # Verify scope="session" excluded sess-alpha
        assert search_results["session"] == "No matching history found."

        # Both sessions exist in project DB and both have a branch named `investigate`
        s = Store(db_path)
        sess_ids = {r["session_id"] for r in s.sessions()}
        assert sess_ids == {"sess-alpha", "sess-beta"}
        assert "investigate" in s.names(session_id="sess-alpha")
        assert "investigate" in s.names(session_id="sess-beta")
        assert "sess-alpha" in format_sessions(s, current_session_id="sess-beta")
        assert "*(current)*" in format_sessions(s, current_session_id="sess-beta")
        assert "investigate" in format_branches(s, session_id="sess-alpha")
        assert "session:sess-alpha" in format_search(s, "ERR-9182", session_id="sess-beta")

    asyncio.run(go())


def test_unmerged_branch_invisible_across_sessions(tmp_path):
    """An active, unmerged branch in session A must never leak into session B's project search."""
    db_path = str(tmp_path / "project.db")
    store = Store(db_path)
    from graft.skills import install
    install(store, skills=[])
    store.create_timeline("sess-a:o", source=None, skills=["fork", "search"], session_id="sess-a")
    store.register_session("sess-a", "sess-a:o", "ctx-a")
    store.create_timeline("sess-b:o", source=None, skills=["fork", "search"], session_id="sess-b")
    store.register_session("sess-b", "sess-b:o", "ctx-b")

    # Create an active (unmerged) branch in sess-a with a unique token
    store.create_timeline("sess-a:c1", source="sess-a:o", skills=["merge"], status="active",
                          name="wip", session_id="sess-a")
    store.add_turn("sess-a:c1", "assistant", "text", "SECRET-UNMERGED-77 draft scratch")

    assert store.search("SECRET-UNMERGED-77", session_id="sess-b", scope="project") == []


def test_session_resume_preserves_context_and_continues(tmp_path):
    """Reopening GraftAgent with the same session_id resumes root working_view and context_id."""
    db_path = str(tmp_path / "project.db")
    seen_prompts: list[str] = []

    def policy(system, messages, tool_defs):
        texts = [b["text"] for m in messages if m["role"] == "user"
                 for b in m["content"] if b["type"] == "text"]
        seen_prompts.append(" | ".join(texts))
        return _text(f"ack {len(texts)}")

    async def go():
        s1 = Store(db_path)
        a1 = GraftAgent(s1, FakeProvider(policy), config=GraftConfig(skills=[], seeder=None, session_id="sess-keep"))
        async with a1:
            await say(a1, "Turn one alpha")
            ctx1 = a1.context_id

        s2 = Store(db_path)
        a2 = GraftAgent(s2, FakeProvider(policy), config=GraftConfig(skills=[], seeder=None, session_id="sess-keep"))
        assert a2.context_id == ctx1
        async with a2:
            await say(a2, "Turn two beta")
            tasks = a2.list_tasks().tasks
            assert len(tasks) == 2

        # On Turn 2, the resumed agent saw Turn 1's message in its rendered context
        assert "Turn one alpha" in seen_prompts[-1]
        assert "Turn two beta" in seen_prompts[-1]

    asyncio.run(go())


def test_acp_shared_project_db_and_session_load(tmp_path):
    """ACPServer stores all sessions in <cwd>/.graft/project.db, supports /sessions + cross-session
    /search, and implements session/load replay cleanly."""
    (tmp_path / "notes.txt").write_text("deploy-token-K992 lives in vault\n", encoding="utf-8")

    def make_policy():
        def policy(system, messages, tool_defs):
            names = {t["name"] for t in tool_defs}
            last = _last_block(messages)
            if "You are on main" in system:
                if woken(messages):
                    return []
                last_txt = last.get("text", "") if last else ""
                if "notes.txt" in last_txt:
                    return _use(tool="fork", current={
                        "id": "read-notes", "skills": ["explore"], "messages": _row_ids(messages)[-1:], "wake": False,
                    })
                return _text("Resumed reply ok.")
            if "Read" in names:
                if last["type"] == "tool_result" and last.get("tool_use_id") == "rn-1":
                    return _text("Checked notes.txt.")
                return [{"type": "tool_use", "id": "rn-1", "name": "Read", "input": {"file_path": "notes.txt"}}]
            return _text("ok")
        return policy

    async def go():
        out1 = _FakeIO()
        srv1 = ACPServer(stdout=out1, provider_factory=lambda: FakeProvider(make_policy()))
        await srv1.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}))
        init_res = next(m["result"] for m in out1.messages if m.get("id") == 1)
        assert init_res["agentCapabilities"]["loadSession"] is True

        # Session 1 reads notes.txt in a branch and merges
        await srv1.handle_line(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path)}}))
        sid1 = next(m["result"]["sessionId"] for m in out1.messages if m.get("id") == 2)
        assert (tmp_path / ".graft" / "project.db").is_file()

        await srv1.handle_line(json.dumps({
            "jsonrpc": "2.0", "id": 3, "method": "session/prompt",
            "params": {"sessionId": sid1, "prompt": [{"type": "text", "text": "Read notes.txt please"}]},
        }))
        await asyncio.gather(*list(srv1._tasks))

        # Session 2 in same project DB sees Session 1 via /sessions and /search
        await srv1.handle_line(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "session/new", "params": {"cwd": str(tmp_path)}}))
        sid2 = next(m["result"]["sessionId"] for m in out1.messages if m.get("id") == 4)

        out1.messages.clear()
        await srv1.handle_line(json.dumps({
            "jsonrpc": "2.0", "id": 5, "method": "session/prompt",
            "params": {"sessionId": sid2, "prompt": [{"type": "text", "text": "/sessions"}]},
        }))
        await asyncio.gather(*list(srv1._tasks))
        sess_chunks = "".join(
            m["params"]["update"]["content"]["text"]
            for m in out1.messages
            if m.get("method") == "session/update" and m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
        )
        assert sid1 in sess_chunks and sid2 in sess_chunks

        out1.messages.clear()
        await srv1.handle_line(json.dumps({
            "jsonrpc": "2.0", "id": 6, "method": "session/prompt",
            "params": {"sessionId": sid2, "prompt": [{"type": "text", "text": "/search K992"}]},
        }))
        await asyncio.gather(*list(srv1._tasks))
        srch_chunks = "".join(
            m["params"]["update"]["content"]["text"]
            for m in out1.messages
            if m.get("method") == "session/update" and m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
        )
        assert "deploy-token-K992" in srch_chunks and f"session:{sid1}" in srch_chunks
        await srv1.close()

        # Fresh ACPServer process loads Session 1 via session/load -> replays history + continues
        out2 = _FakeIO()
        srv2 = ACPServer(stdout=out2, provider_factory=lambda: FakeProvider(make_policy()))
        await srv2.handle_line(json.dumps({
            "jsonrpc": "2.0", "id": 10, "method": "session/load",
            "params": {"sessionId": sid1, "cwd": str(tmp_path), "mcpServers": []},
        }))
        load_res = next(m["result"] for m in out2.messages if m.get("id") == 10)
        assert load_res == {}
        replayed_user = [
            m["params"]["update"]["content"]["text"]
            for m in out2.messages
            if m.get("method") == "session/update" and m["params"]["update"].get("sessionUpdate") == "user_message_chunk"
        ]
        replayed_agent = [
            m["params"]["update"]["content"]["text"]
            for m in out2.messages
            if m.get("method") == "session/update" and m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
        ]
        assert any("Read notes.txt please" in t for t in replayed_user)
        assert any("Checked notes.txt." in t for t in replayed_agent)

        out2.messages.clear()
        await srv2.handle_line(json.dumps({
            "jsonrpc": "2.0", "id": 11, "method": "session/prompt",
            "params": {"sessionId": sid1, "prompt": [{"type": "text", "text": "Follow up"}]},
        }))
        await asyncio.gather(*list(srv2._tasks))
        follow = "".join(
            m["params"]["update"]["content"]["text"]
            for m in out2.messages
            if m.get("method") == "session/update" and m["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
        )
        assert "Resumed reply ok." in follow
        await srv2.close()

    asyncio.run(go())


def test_legacy_db_without_session_columns_migrates_cleanly(tmp_path):
    """Opening a pre-sessions SQLite store adds session_id='default' columns and preserves search."""
    db_path = str(tmp_path / "legacy.db")
    con = sqlite3.connect(db_path)
    con.executescript("""
        CREATE TABLE skills(skill_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, description TEXT NOT NULL, instructions TEXT NOT NULL);
        CREATE TABLE tools(tool_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, input_schema TEXT NOT NULL);
        CREATE TABLE skill_tools(skill_id INTEGER NOT NULL, tool_id INTEGER NOT NULL, PRIMARY KEY(skill_id, tool_id));
        CREATE TABLE timelines(timeline_id TEXT PRIMARY KEY, source_id TEXT, status TEXT NOT NULL, created_at REAL NOT NULL, name TEXT UNIQUE, join_reason TEXT, join_trigger INTEGER);
        CREATE TABLE timeline_skills(timeline_id TEXT NOT NULL, skill_id INTEGER NOT NULL, PRIMARY KEY(timeline_id, skill_id));
        CREATE TABLE turns(row_id INTEGER PRIMARY KEY AUTOINCREMENT, owner_timeline TEXT NOT NULL, role TEXT NOT NULL, kind TEXT NOT NULL, tool_name TEXT, content TEXT NOT NULL, tokens INTEGER, ts REAL NOT NULL, harness INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE context(timeline_id TEXT NOT NULL, pos INTEGER NOT NULL, row_id INTEGER NOT NULL, PRIMARY KEY(timeline_id, pos), UNIQUE(timeline_id, row_id));
        CREATE TABLE transactions(tx_id INTEGER PRIMARY KEY AUTOINCREMENT, timeline_id TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, committed_sql TEXT, target TEXT, scratch TEXT);
        CREATE TABLE compressions(row_id INTEGER PRIMARY KEY, timeline_id TEXT NOT NULL, begin_row_id INTEGER NOT NULL, end_row_id INTEGER NOT NULL);
        CREATE TABLE compactions(compaction_id INTEGER PRIMARY KEY AUTOINCREMENT, timeline_id TEXT NOT NULL, view_row_ids TEXT NOT NULL, after_pos INTEGER NOT NULL, ts REAL NOT NULL);
        CREATE TABLE withdrawals(timeline_id TEXT NOT NULL, row_id INTEGER NOT NULL, ts REAL NOT NULL, PRIMARY KEY(timeline_id, row_id));
        CREATE TABLE a2a_events(seq INTEGER PRIMARY KEY, task_id TEXT, body TEXT NOT NULL);
        CREATE VIRTUAL TABLE turns_fts USING fts5(content, tokenize='porter unicode61');
        INSERT INTO timelines VALUES ('o', NULL, 'active', 1.0, NULL, NULL, NULL);
        INSERT INTO turns VALUES (1, 'o', 'user', 'text', NULL, 'legacy-marker-Z42', 4, 1.0, 0);
        INSERT INTO context VALUES ('o', 0, 1);
        INSERT INTO turns_fts(rowid, content) VALUES (1, 'legacy-marker-Z42');
    """)
    con.close()

    store = Store(db_path)
    hits = store.search("legacy-marker-Z42")
    assert len(hits) == 1 and hits[0]["session_id"] == "default"
    assert store.root() == "o"
