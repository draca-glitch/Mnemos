"""10.47.0, group 3: findings M-017, M-018, M-021 and M-023 of the 2026-12-24
audit."""

import re
import sys

import pytest

import mnemos.core as core_mod
from mnemos.constants import (
    BULK_REWRITE_MAX_REPLACEMENT, RETRIEVAL_LOG_QUERY_CHARS, SEARCH_QUERY_MAX_CHARS)
from mnemos.consolidation.orchestrator import decay_access_counts
from mnemos.core import Mnemos
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore


@pytest.fixture
def m(tmp_path, monkeypatch):
    monkeypatch.setattr(core_mod, "embed", lambda texts, prefix="passage": [None for _ in texts])
    return Mnemos(store=SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t"),
                  namespace="t", enable_rerank=False, enable_retrieval_log=True)


def put(store, content="F:alpha", **kw):
    return store.store_memory(
        Memory(namespace=store.namespace, project="dev", content=content, **kw))


def one(store, sql, *args):
    return store._get_conn().execute(sql, args).fetchone()[0]


class TestLongQueries:  # M-017
    LONG = "alpha " + "x" * 5000

    def test_query_is_cut_and_the_response_says_so(self, m, monkeypatch):
        mid = put(m.store)
        seen = []
        real = m.store.search_fts
        monkeypatch.setattr(m.store, "search_fts",
                            lambda q, **k: seen.append(len(q)) or real(q, **k))
        out = m.search(self.LONG, search_mode="fts")
        assert [r["id"] for r in out["results"]] == [mid]
        assert max(seen) == SEARCH_QUERY_MAX_CHARS and str(len(self.LONG)) in out["query_truncated"]
        assert "query_truncated" not in m.search("alpha", search_mode="fts")

    def test_long_query_text_is_logged_once_per_search(self, m):
        for i in range(10):
            put(m.store, f"F:alpha {i}")
        m.search(self.LONG, search_mode="fts")
        rows = [r[0] for r in m.store._get_conn().execute(
            "SELECT query FROM retrieval_log ORDER BY id")]
        assert len(rows) == 10
        assert rows[0].startswith("alpha xxx") and len(rows[0]) < RETRIEVAL_LOG_QUERY_CHARS + 40
        assert set(rows[1:]) == {rows[0][-25:]} and rows[1].startswith("[sha256:")

    @pytest.mark.parametrize("query", [LONG, "alpha", "what is [sha256: alpha"])
    def test_feedback_and_report_still_work(self, m, query):
        ids = [put(m.store, f"F:alpha {i}") for i in range(3)]
        shown = [r["id"] for r in m.search(query, search_mode="fts")["results"]]
        assert sorted(shown) == ids
        assert m.mark_cited([(query, shown[1])], uncited_zero=True) == {"cited": 1, "uncited": 2}
        report = m.retrieval_report()
        assert report["events"] == 1 and report["mrr"] == 0.5


    def test_rows_logged_whole_before_the_upgrade_are_found(self, m):
        mid = put(m.store)
        conn = m.store._get_conn()
        conn.execute("INSERT INTO retrieval_log (memory_id, query, namespace) VALUES (?, ?, 't')",
                     (mid, self.LONG))
        conn.commit()
        assert m.mark_cited([(self.LONG, mid)])["cited"] == 1


class TestBulkRewriteLimits:  # M-018
    @pytest.mark.parametrize("use_regex", [False, True])
    def test_output_is_capped(self, m, monkeypatch, use_regex):
        monkeypatch.setattr(core_mod, "BULK_REWRITE_MAX_OUTPUT", 1000)
        put(m.store, "e" * 100)
        out = m.bulk_rewrite("e", "y" * 50, use_regex=use_regex)
        assert "exceed 1000 characters" in out["error"] and out["matched"] == 1
        assert "confirm_token" in m.bulk_rewrite("e", "yy", use_regex=use_regex)

    def test_backreference_growth_is_seen_before_it_is_built(self):
        rows = [{"id": 1, "content": "a" * 1_000_000}]
        scan = core_mod._regex_rewrite("(a+)", r"\1" * 5000, rows, 20)
        assert scan["over"] == "output" and scan["changes"] == []

    @pytest.mark.parametrize("use_regex", [False, True])
    def test_max_affected_is_checked_first(self, m, use_regex):
        for i in range(5):
            put(m.store, f"needle {i}")
        out = m.bulk_rewrite("needle", "y", use_regex=use_regex, max_affected=2)
        assert "max_affected=2" in out["error"] and out["matched"] == 5

    def test_replacement_length(self, m):
        put(m.store, "needle")
        out = m.bulk_rewrite("needle", "y" * (BULK_REWRITE_MAX_REPLACEMENT + 1))
        assert "maximum" in out["error"]

    @pytest.mark.parametrize("use_regex,limit", [(True, 2000), (False, 10000)])
    def test_pattern_length(self, m, use_regex, limit):
        put(m.store, "needle")
        out = m.bulk_rewrite("n" * (limit + 1), "y", use_regex=use_regex)
        assert f"maximum is {limit}" in out["error"]
        assert "error" not in m.bulk_rewrite("n" * limit, "y", use_regex=use_regex)

    def test_groups_are_measured_without_copying_them(self, monkeypatch):
        """300 nested groups over a 4 MB match are 1.2 GB when copied; the
        child has about 600 MB, so a copy would end in a memory error."""
        pytest.importorskip("resource")
        rows = [{"id": 1, "content": "a" * 4_000_000 + "b"}]
        scan = core_mod._regex_rewrite("(" * 300 + "a+" + ")" * 300, r"\1\1\1", rows, 60)
        assert scan.get("over") == "output", scan

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS")
    def test_child_memory_is_limited(self, monkeypatch):
        monkeypatch.setattr(core_mod, "_REGEX_CHILD_MEMORY", 64 * 1024 * 1024)
        rows = [{"id": 1, "content": "ab" * 500_000}]
        scan = core_mod._regex_rewrite("(a)(b)", r"\1" + "x" * 4000, rows, 60, max_output=10**10)
        assert "too much memory" in scan["error"]

    @pytest.mark.parametrize("pattern,repl", [
        (r"(\w)(x)?", r"<\1\2>"), (r"(q)|b", r"[\1]"), (r"x*", "-"), (r"\b", "|"), (r"(?P<n>b+)", r"\g<n>\n"),
        ("z", "q"), ("a", "a")])
    def test_same_result_as_re_sub(self, pattern, repl):
        text = "axb bbb\nxx ab"
        scan = core_mod._regex_rewrite(pattern, repl, [{"id": 1, "content": text}], 20)
        new = re.sub(pattern, repl, text)
        assert scan["changes"] == ([[1, new]] if new != text else [])


class TestAccessDecay:  # M-021
    def idle(self, store, mid, count=1):
        conn = store._get_conn()
        conn.execute("UPDATE memories SET access_count = ?, "
                     "last_accessed = datetime('now', 'localtime', '-8 days') WHERE id = ?",
                     (count, mid))
        conn.commit()

    def importance(self, store, mid):
        return one(store, "SELECT importance FROM memories WHERE id = ?", mid)

    def test_importance_set_by_the_caller_is_kept(self, m):
        mid = put(m.store, importance=8)
        self.idle(m.store, mid)
        assert decay_access_counts(m.store._get_conn()) == (1, 0)
        assert self.importance(m.store, mid) == 8

    def test_importance_raised_by_reads_returns_to_its_base_and_no_lower(self, m):
        mid = put(m.store, importance=4)
        for _ in range(60):
            m.get(mid)
        raised = self.importance(m.store, mid)
        assert raised > 5
        self.idle(m.store, mid)
        assert decay_access_counts(m.store._get_conn(), execute=False) == (1, 1)
        assert self.importance(m.store, mid) == raised
        assert decay_access_counts(m.store._get_conn()) == (1, 1)
        assert self.importance(m.store, mid) == 4
        assert {h["operation"] for h in m.history()} == {"access-decay"}
        m.undo(m.history()[0]["op_id"])
        assert self.importance(m.store, mid) == raised
        assert decay_access_counts(m.store._get_conn())[1] == 0  # count is 0 now
        self.idle(m.store, mid)
        assert decay_access_counts(m.store._get_conn())[1] == 1
        assert self.importance(m.store, mid) == 4

    def test_an_explicit_importance_replaces_the_base(self, m):
        mid = put(m.store, importance=4)
        for _ in range(60):
            m.get(mid)
        m.update(mid, importance=7)
        self.idle(m.store, mid)
        decay_access_counts(m.store._get_conn())
        assert self.importance(m.store, mid) == 7

    def test_only_its_own_namespace(self, m):
        other = m.store.for_namespace("u")
        mine, theirs = put(m.store), put(other)
        self.idle(m.store, mine), self.idle(other, theirs)
        assert decay_access_counts(m.store._get_conn(), namespace="t") == (1, 0)
        assert one(other, "SELECT access_count FROM memories WHERE id = ?", theirs) == 1


def test_hard_delete_leaves_no_text_behind(m):  # M-023
    mid, other = put(m.store, "F:alpha secret"), put(m.store, "F:alpha")
    m.update(mid, content="F:alpha changed")
    m.update(other, content="F:alpha other")
    m.search("alpha", search_mode="fts")
    assert m.delete(mid, hard=True)["status"] == "deleted"
    for table in ("memory_history", "retrieval_log"):
        assert one(m.store, f"SELECT COUNT(*) FROM {table} WHERE memory_id = ?", mid) == 0
        assert one(m.store, f"SELECT COUNT(*) FROM {table} WHERE memory_id = ?", other) > 0


def test_hard_delete_of_a_foreign_memory_changes_nothing(m):
    other = m.store.for_namespace("u")
    mid = put(other, "F:alpha")
    Mnemos(store=other, namespace="u", enable_rerank=False).update(mid, content="F:beta")
    assert not m.store.delete_memory(mid, hard=True)
    assert one(other, "SELECT COUNT(*) FROM memory_history WHERE memory_id = ?", mid) > 0


class TestNulBytes:
    def test_update_strips_nul_from_content_and_tags(self, m):
        mid = put(m.store, "F:alpha needle")
        m.update(mid, content="\x00F:beta needle", tags="a\x00b")
        row = m.store._get_conn().execute(
            "SELECT content, tags FROM memories WHERE id=?", (mid,)).fetchone()
        assert "\x00" not in row[0] and "\x00" not in (row[1] or "")
        assert row[0].startswith("F:beta")

    @pytest.mark.parametrize("use_regex", [False, True])
    def test_bulk_rewrite_result_carries_no_nul(self, m, use_regex):
        mid = put(m.store, "F:alpha needle")
        dry = m.bulk_rewrite("needle", "pin\x00", use_regex=use_regex)
        m.bulk_rewrite("needle", "pin\x00", use_regex=use_regex, dry_run=False,
                       confirm_token=dry["confirm_token"])
        assert one(m.store, "SELECT content FROM memories WHERE id=?", mid) == "F:alpha pin"

    def test_long_text_behind_a_nul_takes_the_bounded_path(self, m):
        mid = put(m.store, "seed needle")
        conn = m.store._get_conn()
        conn.execute("UPDATE memories SET content=? WHERE id=?",
                     ("\x00needle " + "needle " * 30_000, mid))
        conn.commit()
        import time
        started = time.perf_counter()
        got = m.store.get_snippets([mid], "needle", chars=200)[mid]
        assert time.perf_counter() - started < 3 and len(got) < 600
