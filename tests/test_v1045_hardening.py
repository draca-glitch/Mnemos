"""v10.45.0: write safety, bounded regex, HTTP request checks, self identity.

Search runs with search_mode=fts and the embedder is faked or absent, so no
model is needed. Every database is a temp file.
"""

import hashlib
import importlib
import json
import math
import os
import re
import socket
import stat
import threading
import time
import urllib.request

import pytest

from mnemos.storage.base import Memory


def _fake_embed(texts, prefix="passage"):
    out = []
    for t in texts:
        v = [0.0] * 384
        for tok in re.findall(r"\w+", (t or "").lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 384] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def _mnemos(tmp_path, ns="t", name="m.db"):
    from mnemos.core import Mnemos
    from mnemos.storage.sqlite_store import SQLiteStore
    return Mnemos(store=SQLiteStore(db_path=str(tmp_path / name), namespace=ns),
                  namespace=ns, enable_rerank=False,
                  enable_contradiction_detection=False)


def _put(m, content, project="p", **kw):
    return m.store.store_memory(Memory(namespace=m.namespace, project=project,
                                       content=content, **kw))


def _content(m, mid):
    return m.store.get_memory(mid, increment_access=False).content


# --- bulk_rewrite -----------------------------------------------------------

class TestBulkRewrite:
    def test_write_needs_the_dry_run_token(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: alpha beta")
        out = m.bulk_rewrite("alpha", "gamma", dry_run=False)
        assert "confirm_token" in out["error"] and out["affected"] == 0
        assert _content(m, mid) == "F: alpha beta"

    def test_token_is_bound_to_arguments_and_single_use(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: alpha beta")
        token = m.bulk_rewrite("alpha", "gamma")["confirm_token"]
        other = m.bulk_rewrite("alpha", "", dry_run=False, confirm_token=token,
                               allow_blank=True)
        assert "differ" in other["error"]
        assert _content(m, mid) == "F: alpha beta"
        # The failed attempt consumed the token.
        again = m.bulk_rewrite("alpha", "gamma", dry_run=False, confirm_token=token)
        assert "confirm_token" in again["error"]
        token = m.bulk_rewrite("alpha", "gamma")["confirm_token"]
        done = m.bulk_rewrite("alpha", "gamma", dry_run=False, confirm_token=token)
        assert done["affected"] == 1 and done["op_id"]
        assert _content(m, mid) == "F: gamma beta"

    def test_token_refused_when_rows_changed_or_expired(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: alpha beta")
        token = m.bulk_rewrite("alpha", "gamma")["confirm_token"]
        m.store.update_memory(mid, {"content": "F: alpha beta changed"})
        out = m.bulk_rewrite("alpha", "gamma", dry_run=False, confirm_token=token)
        assert "changed since the dry run" in out["error"]
        token = m.bulk_rewrite("alpha", "gamma")["confirm_token"]
        m._rewrite_tokens[token]["expires"] = time.monotonic() - 1
        out = m.bulk_rewrite("alpha", "gamma", dry_run=False, confirm_token=token)
        assert "error" in out
        assert _content(m, mid) == "F: alpha beta changed"

    def test_max_affected_is_clamped_to_500(self, tmp_path):
        m = _mnemos(tmp_path)
        for i in range(501):
            _put(m, f"F: item {i} marker")
        out = m.bulk_rewrite("marker", "x", max_affected=10 ** 9)
        assert "max_affected=500" in out["error"]
        assert "confirm_token" not in out

    def test_blanking_a_memory_needs_allow_blank(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: wipe me")
        out = m.bulk_rewrite(r"(?s).+", "", use_regex=True)
        assert "empty" in out["error"] and "confirm_token" not in out
        token = m.bulk_rewrite(r"(?s).+", "", use_regex=True,
                               allow_blank=True)["confirm_token"]
        m.bulk_rewrite(r"(?s).+", "", use_regex=True, allow_blank=True,
                       dry_run=False, confirm_token=token)
        assert _content(m, mid) == ""

    def test_history_and_undo(self, tmp_path):
        m = _mnemos(tmp_path)
        a, b = _put(m, "F: one alpha"), _put(m, "F: two alpha")
        token = m.bulk_rewrite("alpha", "omega")["confirm_token"]
        op = m.bulk_rewrite("alpha", "omega", dry_run=False, confirm_token=token)["op_id"]
        rows = m.history(op_id=op)
        assert {(r["memory_id"], r["field"], r["old_value"]) for r in rows} == {
            (a, "content", "F: one alpha"), (b, "content", "F: two alpha")}
        undone = m.undo(op)
        assert undone["memories"] == 2
        assert _content(m, a) == "F: one alpha" and _content(m, b) == "F: two alpha"
        # The undo is itself recorded and undoable.
        m.undo(undone["op_id"])
        assert _content(m, a) == "F: one omega"

    def test_undo_refuses_a_conflict_unless_forced(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: one alpha")
        token = m.bulk_rewrite("alpha", "omega")["confirm_token"]
        op = m.bulk_rewrite("alpha", "omega", dry_run=False, confirm_token=token)["op_id"]
        m.store.update_memory(mid, {"content": "F: edited later"})
        assert "error" in m.undo(op)
        assert _content(m, mid) == "F: edited later"
        assert "error" not in m.undo(op, force=True)
        assert _content(m, mid) == "F: one alpha"

    def test_undo_is_namespace_scoped(self, tmp_path):
        m = _mnemos(tmp_path)
        _put(m, "F: one alpha")
        token = m.bulk_rewrite("alpha", "omega")["confirm_token"]
        op = m.bulk_rewrite("alpha", "omega", dry_run=False, confirm_token=token)["op_id"]
        other = _mnemos(tmp_path, ns="other")
        assert "no history" in other.undo(op)["error"]

    def test_rewrite_is_one_transaction(self, tmp_path):
        m = _mnemos(tmp_path)
        a, b = _put(m, "F: one alpha"), _put(m, "F: two alpha")
        with pytest.raises(ValueError):
            m.store.apply_memory_changes([
                {"id": a, "fields": {"content": "F: one omega"},
                 "expect": {"content": "F: one alpha"}},
                {"id": b, "fields": {"content": "F: two omega"},
                 "expect": {"content": "not what is stored"}},
            ], "op-x", "bulk_rewrite")
        assert _content(m, a) == "F: one alpha"
        assert m.history(op_id="op-x") == []

    def test_tags_filter_matches_literally(self, tmp_path):
        m = _mnemos(tmp_path)
        _put(m, "F: target one", tags="a_b")
        _put(m, "F: target two", tags="axb")
        assert m.bulk_rewrite("target", "T", tags="%")["matched"] == 0
        assert m.bulk_rewrite("target", "T", tags="a_b")["matched"] == 1

    def test_regex_is_bounded_off_the_main_thread(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MNEMOS_BULK_REWRITE_TIMEOUT", "2")
        m = _mnemos(tmp_path)
        _put(m, "a" * 64 + "!")
        out = {}

        def run():
            t = time.monotonic()
            out["res"] = m.bulk_rewrite(r"(a+)+$", "x", use_regex=True)
            out["secs"] = time.monotonic() - t

        th = threading.Thread(target=run)
        th.start()
        th.join(30)
        assert not th.is_alive()
        assert "timed out" in out["res"]["error"] and out["secs"] < 10

    def test_invalid_regex_is_an_error(self, tmp_path):
        m = _mnemos(tmp_path)
        _put(m, "F: x")
        assert "invalid regex" in m.bulk_rewrite("(", "y", use_regex=True)["error"]


# --- update -----------------------------------------------------------------

class TestUpdate:
    def test_status_and_dates_are_validated(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: keep me")
        assert "status" in m.update(mid, status="purged")["error"]
        assert "valid_until" in m.update(mid, valid_until="0")["error"]
        assert "valid_from" in m.update(mid, valid_from="zzzz")["error"]
        mem = m.store.get_memory(mid, increment_access=False)
        assert mem.status == "active" and mem.valid_until is None
        assert m.update(mid, valid_until="2099-01-01")["status"] == "updated"
        assert m.update(mid, valid_until=None)["status"] == "updated"

    @pytest.mark.parametrize("op_id", ["", "   ", None, False])
    def test_undo_requires_an_operation_id(self, tmp_path, op_id):
        m = _mnemos(tmp_path)
        mids = [_put(m, content, importance=5) for content in ("F: first", "F: second")]
        for mid in mids:
            m.update(mid, importance=8, confirmed=False)
        before = m.history()
        assert len(before) == 2
        for force in (False, True):
            assert "error" in m.undo(op_id, force=force)
        assert m.history() == before
        assert m.history(op_id="") == []
        assert all(m.store.get_memory(mid, increment_access=False).importance == 8
                   for mid in mids)

    def test_history_and_undo_of_an_update(self, tmp_path):
        m = _mnemos(tmp_path)
        mid = _put(m, "F: before", importance=5)
        out = m.update(mid, importance=8, tags="x", confirmed=False)
        assert out["fields"] == ["importance", "tags"]
        old = {r["field"]: r["old_value"] for r in m.history(op_id=out["op_id"])}
        assert old == {"importance": 5, "tags": ""}
        m.undo(out["op_id"])
        mem = m.store.get_memory(mid, increment_access=False)
        assert mem.importance == 5 and mem.tags == ""

    def test_mcp_update_refuses_bookkeeping_fields(self, tmp_path):
        from mnemos.mcp_server import tool_update
        m = _mnemos(tmp_path)
        mid = _put(m, "F: counted")
        for key, value in (("access_count", 99999), ("last_accessed", "2099-01-01"),
                           ("last_confirmed", "2099-01-01 00:00:00"),
                           ("namespace", "elsewhere")):
            out = tool_update(m, {"id": mid, key: value})
            assert "error" in out, key
        mem = m.store.get_memory(mid, increment_access=False)
        assert mem.access_count == 0 and mem.last_confirmed is None

    def test_store_refuses_garbage_dates(self, tmp_path):
        m = _mnemos(tmp_path)
        out = m.store_memory("p", "F: dated", valid_until="0", skip_dedup=True)
        assert "valid_until" in out["error"]


# --- dated series -----------------------------------------------------------

SERIES = "→ battery ninety one percent; tyres rotated; no faults; next service march"


class TestSeries:
    @pytest.fixture
    def m(self, tmp_path, monkeypatch):
        import mnemos.core as core
        monkeypatch.setattr(core, "embed", _fake_embed)
        return _mnemos(tmp_path)

    def _older(self, m, **kw):
        return m.store_memory("car", "F:CAR STATUS LOG 2026-11-01 " + SERIES,
                              skip_dedup=True, **kw)["id"]

    def test_an_expired_entry_expires_nothing(self, m):
        old = self._older(m)
        out = m.store_memory("car", "F:CAR STATUS LOG 2026-11-20 " + SERIES,
                             skip_dedup=True, valid_until="2000-01-01")
        assert not out.get("evolved")
        assert m.store.get_memory(old, False).valid_until is None

    def test_a_not_yet_valid_entry_expires_nothing(self, m):
        old = self._older(m)
        out = m.store_memory("car", "F:CAR STATUS LOG 2026-11-20 " + SERIES,
                             skip_dedup=True, valid_from="2099-01-01")
        assert not out.get("evolved")
        assert m.store.get_memory(old, False).valid_until is None

    def test_subcategory_must_match(self, m):
        old = self._older(m, subcategory="blue")
        out = m.store_memory("car", "F:CAR STATUS LOG 2026-11-20 " + SERIES,
                             skip_dedup=True, subcategory="red")
        assert not out.get("evolved")
        assert m.store.get_memory(old, False).valid_until is None

    def test_a_real_successor_still_expires_and_is_undoable(self, m):
        old = self._older(m)
        out = m.store_memory("car", "F:CAR STATUS LOG 2026-11-20 " + SERIES,
                             skip_dedup=True)
        assert [e["id"] for e in out["evolved"]] == [old]
        assert m.store.get_memory(old, False).valid_until is not None
        m.undo(out["evolved"][0]["op_id"])
        assert m.store.get_memory(old, False).valid_until is None


# --- search bounds, logs, schema ------------------------------------------------

class TestSearchAndLogs:
    def test_limit_is_clamped(self, tmp_path):
        m = _mnemos(tmp_path)
        for i in range(60):
            _put(m, f"F: zebra fact {i}")
        assert m.search("zebra", search_mode="fts", limit=-1)["count"] == 1
        assert m.search("zebra", search_mode="fts", limit=0)["count"] == 1
        assert m.search("zebra", search_mode="fts", limit=10 ** 6)["count"] == 50
        assert "error" in m.search("zebra", search_mode="fts", limit="lots")
        out = m.search("zebra", search_mode="fts", snippet_chars=10 ** 6)
        assert out["snippet_chars"] == 2000

    def test_retrieval_log_is_namespaced(self, tmp_path):
        from mnemos.core import Mnemos
        from mnemos.storage.sqlite_store import SQLiteStore
        a = Mnemos(store=SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="a"),
                   namespace="a", enable_rerank=False, enable_retrieval_log=True)
        b = Mnemos(store=SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="b"),
                   namespace="b", enable_rerank=False, enable_retrieval_log=True)
        _put(a, "F: walrus in a")
        _put(b, "F: walrus in b")
        a.search("walrus", search_mode="fts")
        b.search("walrus", search_mode="fts")
        b.search("walrus in", search_mode="fts")
        assert a.retrieval_report()["events"] == 1
        assert b.retrieval_report()["events"] == 2
        rows = a.store._get_conn().execute(
            "SELECT namespace, COUNT(*) FROM retrieval_log GROUP BY 1").fetchall()
        assert dict((r[0], r[1]) for r in rows) == {"a": 1, "b": 2}

    def test_old_retrieval_log_gets_namespace_backfilled(self, tmp_path):
        import sqlite3
        from mnemos.storage.sqlite_store import SQLiteStore
        path = str(tmp_path / "old.db")
        s = SQLiteStore(db_path=path, namespace="a")
        mid = s.store_memory(Memory(namespace="a", project="p", content="F: x"))
        s.close()
        raw = sqlite3.connect(path)
        raw.execute("DROP TABLE retrieval_log")
        raw.execute("CREATE TABLE retrieval_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "memory_id INTEGER NOT NULL, query TEXT NOT NULL, retrieved_at TEXT "
                    "DEFAULT (datetime('now', 'localtime')), useful INTEGER DEFAULT NULL, "
                    "session_id TEXT DEFAULT NULL)")
        raw.execute("INSERT INTO retrieval_log (memory_id, query) VALUES (?, 'q')", (mid,))
        raw.commit()
        raw.close()
        s = SQLiteStore(db_path=path, namespace="a")
        assert s._get_conn().execute(
            "SELECT namespace FROM retrieval_log").fetchone()[0] == "a"
        assert s.retrieval_report()["events"] == 1
        s.close()

    def test_phase6_prunes_old_retrieval_rows(self, tmp_path):
        from mnemos.consolidation.orchestrator import prune_retrieval_log
        m = _mnemos(tmp_path)
        conn = m.store._get_conn()
        conn.executemany(
            "INSERT INTO retrieval_log (memory_id, query, retrieved_at, namespace) "
            "VALUES (1, 'q', ?, 't')",
            [("2000-01-01 00:00:00",), ("2999-01-01 00:00:00",)])
        conn.commit()
        assert prune_retrieval_log(conn, execute=False, days=30) == 1
        assert prune_retrieval_log(conn, execute=True, days=30) == 1
        assert conn.execute("SELECT COUNT(*) FROM retrieval_log").fetchone()[0] == 1

    def test_new_database_is_private_and_wal(self, tmp_path):
        m = _mnemos(tmp_path, name="fresh.db")
        conn = m.store._get_conn()
        assert stat.S_IMODE(os.stat(tmp_path / "fresh.db").st_mode) == 0o600
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        _put(m, "F: one row")
        assert stat.S_IMODE(os.stat(tmp_path / "fresh.db-wal").st_mode) == 0o600

    def test_unknown_tool_name_is_logged_as_unknown(self, tmp_path, monkeypatch):
        import mnemos.mcp_server as srv
        monkeypatch.setattr(srv, "DEFAULT_TOOL_USAGE_LOG", True)
        m = _mnemos(tmp_path)
        srv.handle_message(m, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "x" * 100000, "arguments": {}}})
        rows = m.store._get_conn().execute("SELECT tool_name FROM tool_usage").fetchall()
        assert [r[0] for r in rows] == ["unknown"]

    def test_malformed_json_rpc_gets_an_error(self, tmp_path):
        import mnemos.mcp_server as srv
        m = _mnemos(tmp_path)
        out = srv.handle_message(m, {"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                                     "params": ["not", "an", "object"]})
        assert out["error"]["code"] == -32602
        assert srv.handle_message(m, [1, 2])["error"]["code"] == -32600
        out = srv.handle_message(m, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                     "params": {"name": "memory_get", "arguments": [1]}})
        assert out["result"]["isError"] is True


# --- HTTP transport -----------------------------------------------------------

@pytest.fixture
def http(tmp_path, monkeypatch):
    monkeypatch.setenv("MNEMOS_EAGER_WARMUP", "0")
    from mnemos.http_server import MnemosHTTPServer
    m = _mnemos(tmp_path)
    server = MnemosHTTPServer(("127.0.0.1", 0), m)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        yield m, host, port
    finally:
        server.shutdown()
        server.server_close()
        m.close()


def _raw(host, port, request: bytes, timeout=10):
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(request)
        data = b""
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
            if b"\r\n\r\n" in data:
                head, _, body = data.partition(b"\r\n\r\n")
                m = re.search(rb"Content-Length: (\d+)", head)
                if m and len(body) >= int(m.group(1)):
                    break
    return int(data.split(b" ", 2)[1]), data


def _req(path="/", body=b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
         ctype="application/json", host="127.0.0.1", extra=b"", length=None):
    length = len(body) if length is None else length
    return (f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: {ctype}\r\n"
            f"Content-Length: {length}\r\n").encode() + extra + b"\r\n" + body


class TestHttp:
    def test_well_formed_request_is_served(self, http):
        _, host, port = http
        status, data = _raw(host, port, _req(host=f"127.0.0.1:{port}"))
        assert status == 200 and b"memory_search" in data
        assert _raw(host, port, _req(path="/mcp"))[0] == 200

    def test_request_checks(self, http, monkeypatch):
        import mnemos.http_server as hs
        _, host, port = http
        assert _raw(host, port, _req(path="/other"))[0] == 404
        assert _raw(host, port, _req(host="attacker.example"))[0] == 403
        assert _raw(host, port, _req(host="attacker.example:80"))[0] == 403
        assert _raw(host, port, _req(extra=b"Origin: http://site.example\r\n"))[0] == 403
        assert _raw(host, port, _req(ctype="text/plain"))[0] == 415
        assert _raw(host, port, _req(length=-1, body=b""))[0] == 400
        assert _raw(host, port, _req(length="12abc", body=b""))[0] == 400
        monkeypatch.setattr(hs, "HTTP_MAX_BODY", 100)
        assert _raw(host, port, _req(body=b" " * 101))[0] == 413
        monkeypatch.setattr(hs, "HTTP_ALLOWED_ORIGINS", frozenset({"http://ok.example"}))
        assert _raw(host, port, _req(extra=b"Origin: http://ok.example\r\n"))[0] == 200

    def test_malformed_batch_entries_get_errors(self, http):
        _, host, port = http
        status, data = _raw(host, port, _req(body=b'[1, {"jsonrpc":"2.0","id":2,"method":"tools/list","params":[]}]'))
        body = json.loads(data.partition(b"\r\n\r\n")[2])
        assert status == 200
        assert [r["error"]["code"] for r in body] == [-32600, -32602]

    def test_stalled_connection_is_dropped(self, http, monkeypatch):
        import mnemos.http_server as hs
        assert hs.MnemosHTTPHandler.timeout == hs.HTTP_TIMEOUT
        monkeypatch.setattr(hs.MnemosHTTPHandler, "timeout", 1)
        _, host, port = http
        with socket.create_connection((host, port), timeout=10) as s:
            s.sendall(b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            t = time.monotonic()
            assert s.recv(100) == b""
            assert time.monotonic() - t < 5

    def test_catastrophic_regex_does_not_hold_the_server(self, http, monkeypatch):
        monkeypatch.setenv("MNEMOS_BULK_REWRITE_TIMEOUT", "2")
        m, host, port = http
        _put(m, "a" * 64 + "!")
        call = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "memory_bulk_rewrite",
            "arguments": {"pattern": "(a+)+$", "replacement": "x", "use_regex": True}}}).encode()
        out = {}

        def slow():
            t = time.monotonic()
            out["status"], out["data"] = _raw(host, port, _req(body=call), timeout=60)
            out["secs"] = time.monotonic() - t

        th = threading.Thread(target=slow)
        th.start()
        time.sleep(0.3)
        t = time.monotonic()
        assert _raw(host, port, _req())[0] == 200
        assert time.monotonic() - t < 2
        search = json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "memory_search", "arguments": {"query": "aaa", "search_mode": "fts"}}}).encode()
        assert _raw(host, port, _req(body=search), timeout=30)[0] == 200
        th.join(30)
        assert out["status"] == 200 and out["secs"] < 10
        assert b"timed out" in out["data"]


class TestUnixSocket:
    def test_refuses_to_replace_a_non_socket(self, tmp_path):
        from mnemos.http_server import MnemosUnixHTTPServer
        victim = tmp_path / "not-a-socket"
        victim.write_text("keep")
        with pytest.raises(ValueError):
            MnemosUnixHTTPServer(str(victim), object())
        assert victim.read_text() == "keep"


# --- self namespaces ------------------------------------------------------------

def _reload(monkeypatch, **env):
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    import mnemos.constants as c
    import mnemos.embed as embed
    import mnemos.storage.sqlite_store as sqlite_store
    import mnemos.core as core
    import mnemos.cli as cli
    import mnemos.mcp_server as srv
    import mnemos.http_server as http_mod
    for mod in (c, embed, sqlite_store, core, cli, srv, http_mod):
        importlib.reload(mod)
    return srv


@pytest.fixture
def self_server(tmp_path, monkeypatch):
    srv = _reload(monkeypatch, MNEMOS_SELF="1", MNEMOS_EAGER_WARMUP="0",
                  MNEMOS_ENABLE_RERANK="0", MNEMOS_SELF_TOKENS=None)
    from mnemos.core import Mnemos
    from mnemos.storage.sqlite_store import SQLiteStore
    from mnemos.http_server import MnemosHTTPServer
    m = Mnemos(store=SQLiteStore(db_path=str(tmp_path / "s.db"), namespace="user"),
               namespace="user")
    server = MnemosHTTPServer(("127.0.0.1", 0), m)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    try:
        yield srv, m, f"http://{host}:{port}/"
    finally:
        server.shutdown()
        server.server_close()
        m.close()
        _reload(monkeypatch, MNEMOS_SELF=None, MNEMOS_SELF_TOKENS=None)


def _post(url, payload, session=None, ua="test-client/1", headers=None):
    h = {"Content-Type": "application/json", "User-Agent": ua}
    if session:
        h["Mcp-Session-Id"] = session
    h.update(headers or {})
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=h,
                                 method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        body = resp.read()
        return dict(resp.headers), json.loads(body) if body else None


def _init(url, name, ua="test-client/1"):
    hdr, _ = _post(url, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {"clientInfo": {"name": name}}}, ua=ua)
    return hdr["Mcp-Session-Id"]


def _call(url, tool, args, **kw):
    _, body = _post(url, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                          "params": {"name": tool, "arguments": args}}, **kw)
    return json.loads(body["result"]["content"][0]["text"])


class TestSelf:
    def test_self_must_be_a_boolean(self, self_server):
        _, m, url = self_server
        sid = _init(url, "bot-a")
        out = _call(url, "memory_store", {"project": "p", "content": "F: x", "self": "false"},
                    session=sid)
        assert "boolean" in out["error"]
        assert m.store.count_active("user") == 0

    def test_bulk_rewrite_refuses_self(self, self_server):
        _, _, url = self_server
        sid = _init(url, "bot-a")
        out = _call(url, "memory_bulk_rewrite",
                    {"pattern": "a", "replacement": "b", "self": True}, session=sid)
        assert "does not accept self" in out["error"]

    def test_user_agent_cannot_switch_a_session(self, self_server):
        _, _, url = self_server
        sid = _init(url, "bot-a", ua="bot-a/1")
        out = _call(url, "memory_store", {"project": "p", "content": "F: mine", "self": True},
                    session=sid, ua="bot-b/1")
        assert out["namespace"] == "self:bot-a"

    def test_unknown_or_evicted_session_has_no_identity(self, self_server, monkeypatch):
        srv, _, url = self_server
        out = _call(url, "memory_search", {"query": "x", "self": True}, session="f" * 32)
        assert "does not know the session" in out["error"]
        monkeypatch.setattr(srv, "SESSIONS_MAX", 2)
        first = _init(url, "bot-a")
        _init(url, "bot-b")
        _init(url, "bot-c")
        out = _call(url, "memory_search", {"query": "x", "self": True}, session=first,
                    ua="bot-z/1")
        assert "error" in out and "namespace" not in out

    def test_self_views_are_bounded_and_closed(self, self_server, monkeypatch):
        import mnemos.core as core
        _, m, _ = self_server
        monkeypatch.setattr(core, "SELF_VIEWS_MAX", 2)
        views = []
        for i in range(3):
            views.append(m.self_view(f"bot-{i}"))
            views[-1].store._get_conn()
        assert len(m._self_views) == 2
        assert views[0].store._conn is None and views[2].store._conn is not None
        assert m.self_view("bot-2") is views[2]

    def test_tokens_make_self_real(self, self_server, monkeypatch):
        srv, _, url = self_server
        monkeypatch.setattr(srv, "SELF_TOKENS", {"bot-a": "secret-a", "bot-b": "secret-b"})
        sid = _init(url, "bot-a")
        out = _call(url, "memory_search", {"query": "x", "self": True}, session=sid)
        assert "X-Mnemos-Self-Token" in out["error"]
        tok = {"X-Mnemos-Self-Token": "secret-b"}
        out = _call(url, "memory_search", {"query": "x", "self": True}, session=sid, headers=tok)
        assert "different agent" in out["error"]
        tok = {"X-Mnemos-Self-Token": "secret-a"}
        out = _call(url, "memory_search", {"query": "x", "self": True}, session=sid, headers=tok)
        assert out["namespace"] == "self:bot-a"
        # Without a session the token alone names the agent, whatever the User-Agent says.
        out = _call(url, "memory_search", {"query": "x", "self": True}, ua="bot-b/1",
                    headers=tok)
        assert out["namespace"] == "self:bot-a"
