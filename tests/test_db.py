import json
import sqlite3

import pytest

from _util import install_fake

from graft.db import Graft, Store, render, validate


@pytest.fixture
def store(tmp_path):
    s = Store(str(tmp_path / "t.db"))
    install_fake(s)
    s.create_timeline(tl="o", source=None, skills=["fork"])
    return s


def row(rid, role, kind, content, owner="o", tool=None):
    return {"row_id": rid, "owner_timeline": owner, "role": role, "kind": kind, "tool_name": tool,
            "content": content if isinstance(content, str) else json.dumps(content)}


def use(rid, uid, owner="o"):
    return row(rid, "assistant", "tool_use", {"id": uid, "input": {}}, owner, "site_write")


def res(rid, uid, owner="o"):
    return row(rid, "user", "tool_result", {"tool_use_id": uid, "content": "ok"}, owner, "site_write")


def test_turns_and_context_are_append_only(store):
    rid = store.add_turn("o", "user", "text", "hi")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store.con.execute("UPDATE turns SET content='x' WHERE row_id=?", (rid,))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store.con.execute("DELETE FROM turns")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store.con.execute("DELETE FROM context")


def test_pointer_dedup_and_stored_once(store):
    rid = store.add_turn("o", "user", "text", "hi")
    store.commit_branch(source="o", grafts=[Graft(child="c1", seed=[rid], skills=["website", "merge"], focus=True)])
    assert store.append("c1", rid) is None  # already pointed: skipped
    assert [r["row_id"] for r in store.view("c1")] == [rid]
    assert store.con.execute("SELECT count(*) FROM turns").fetchone()[0] == 1
    # a join that re-selects a row the source already holds does not duplicate it
    tx = store.begin_tx("o", "join", target="c1")
    store.commit_join("o", "c1", [rid], merge=None, implicit={"use": {"id": "m", "input": {}}, "result": {
        "tool_use_id": "m", "content": "merged", "is_error": False}}, result={"tool_use_id": "m", "content": "c1 merged.",
        "is_error": False}, note=None, trigger=None, tx=tx, status="committed", committed_sql=None, scratch=None)
    assert [r["row_id"] for r in store.view("o")].count(rid) == 1
    # the implicit merge call is written at the end of the branch's timeline and pointed at by the source
    use = store.view("c1")[-2]
    assert (use["kind"], use["tool_name"], use["harness"]) == ("tool_use", "merge", 1)
    assert [r["row_id"] for r in store.view("o")][-2] == use["row_id"]
    assert store.view("o")[-1]["owner_timeline"] == "o" and store.view("o")[-1]["kind"] == "tool_result"


def test_render_merges_consecutive_roles():
    msgs = render([row(1, "user", "text", "a"), row(2, "user", "text", "b"), use(3, "u1"), res(4, "u1")])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert len(msgs[0]["content"]) == 2


def test_render_tag_ids_keeps_assistant_turns_clean_and_prefix_stable():
    rows_t1 = [row(1, "user", "text", "An hour, Roblox.")]
    rows_t2 = rows_t1 + [
        row(2, "assistant", "text", "I set the one-hour Roblox limit."),
        row(3, "user", "text", "Are you sure?"),
    ]
    rows_t3 = rows_t2 + [
        row(4, "assistant", "text", "Yes, checked."),
        row(5, "assistant", "text", "It is active now."),
        row(6, "user", "text", "Thanks!"),
    ]
    m1 = render(rows_t1, tag_ids=True)
    m2 = render(rows_t2, tag_ids=True)
    m3 = render(rows_t3, tag_ids=True)

    # Prefix immutability across turns (KV-cache contract).
    assert m2[:len(m1)] == m1
    assert m3[:len(m2)] == m2

    # Assistant turns never carry [#id] prefixes.
    for m in m3:
        if m["role"] == "assistant":
            for b in m["content"]:
                assert "[#" not in b["text"]

    # Preceding assistant text row ID(s) travel in a user-side harness block on the next user turn.
    assert m2[1]["content"] == [{"type": "text", "text": "I set the one-hour Roblox limit."}]
    assert m2[2]["content"] == [
        {"type": "text", "text": "(harness note: previous assistant message id: #2)", "harness": True},
        {"type": "text", "text": "[#3] Are you sure?"},
    ]
    assert m3[4]["content"] == [
        {"type": "text", "text": "(harness note: previous assistant message ids: #4, #5)", "harness": True},
        {"type": "text", "text": "[#6] Thanks!"},
    ]


def test_valid_view():
    rows = [row(1, "user", "text", "hi"), use(2, "u1"), res(3, "u1"), row(4, "user", "text", "next")]
    assert validate(rows, "o") == []


@pytest.mark.parametrize("rows,needle", [
    ([], "empty"),
    ([row(1, "user", "text", "x"), use(2, "u1"), row(3, "user", "text", "y")], "has no tool_result"),
    ([row(1, "user", "text", "x"), res(2, "zz")], "has no tool_use"),
    ([row(1, "user", "text", "x"), use(2, "u1"), row(3, "user", "text", "y"), res(4, "u1")],
     "must come before text"),
    ([row(1, "user", "text", "x"), row(2, "assistant", "text", "y")], "end on a user turn"),
    ([row(1, "user", "text", "x"), row(2, "assistant", "thinking", {"thinking": "", "signature": "s"}, "c1"),
      row(3, "assistant", "text", "t"), row(4, "user", "text", "y")], "bound to its own conversation"),
    ([row(1, "user", "text", "x"), row(2, "assistant", "thinking", {"thinking": "", "signature": "s"}),
      row(3, "user", "text", "y")], "no text or tool_use"),
    ([row(1, "user", "text", "x"), row(1, "user", "text", "x")], "appears twice"),
])
def test_violations(rows, needle):
    v = validate(rows, "o")
    assert any(needle in x for x in v), v


def test_trigger_must_be_last():
    rows = [row(1, "user", "text", "trig"), row(2, "assistant", "text", "a"), row(3, "user", "text", "b")]
    assert any("trigger row 1" in x for x in validate(rows, "o", trigger=1))
    assert validate(rows, "o", trigger=3) == []


def test_tools_only_through_skills(store):
    rid = store.add_turn("o", "user", "text", "hi")
    store.commit_branch(source="o", grafts=[Graft(child="c1", seed=[rid], skills=["website", "merge"], focus=True)])
    assert {t["name"] for t in store.tools_for("c1")} == {"site_write", "site_read", "merge"}
    assert "site_write" not in {t["name"] for t in store.tools_for("o")}
