"""10.47.0, group 2: findings M-001, M-006, M-007, M-013 to M-016, M-019 and
M-024 to M-026 of the 2026-12-24 audit. Models are stubbed, databases are
temporary."""

import re
import sqlite3
import time
from datetime import date, timedelta

import numpy as np
import pytest

import mnemos.core as core_mod
import mnemos.embed as embed_mod
from mnemos.constants import FASTEMBED_DIMS as DIMS
from mnemos.core import Mnemos, _check_iso, _series_key
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore

TODAY = date.today().isoformat()
PAST = (date.today() - timedelta(days=3)).isoformat()


def vec(axis=0, lean=0.0, dims=DIMS):
    v = np.zeros(dims, dtype="float32")
    v[axis] = 1.0
    v[-1] = lean
    return [float(x) for x in v / np.linalg.norm(v)]


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(core_mod, "embed", lambda texts, prefix="passage": [vec() for _ in texts])
    monkeypatch.setattr(embed_mod, "probe", lambda: None)


@pytest.fixture
def m(tmp_path):
    return Mnemos(store=SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t"),
                  namespace="t", enable_rerank=False, enable_contradiction_detection=False)


def put(store, content, axis=0, **kw):
    return store.store_memory(
        Memory(namespace=store.namespace, project="dev", content=content, **kw),
        embedding=vec(axis), text_hash="h" * 64)


def vectors(store, mid):
    """(in the active index, in the archived index)"""
    conn = store._get_conn()
    return tuple(conn.execute(
        f"SELECT COUNT(*) FROM {t} WHERE source_id = ?", (mid,)).fetchone()[0]
        for t in ("embed_meta", "embed_meta_arch"))


LEGACY = """
CREATE TRIGGER mem_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, content, project, tags)
  VALUES (new.id, new.content, new.project, new.tags); END;
CREATE TRIGGER mem_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content, project, tags)
  VALUES('delete', old.id, old.content, old.project, old.tags); END;
CREATE TRIGGER mem_au AFTER UPDATE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content, project, tags)
  VALUES('delete', old.id, old.content, old.project, old.tags);
  INSERT INTO memories_fts(rowid, content, project, tags)
  VALUES (new.id, new.content, new.project, new.tags); END;
"""


class TestFts:  # M-001, M-019
    def legacy(self, m):
        conn = m.store._get_conn()
        conn.executescript(LEGACY)
        for i in range(5):
            put(m.store, f"alpha beta {i}")
        assert m.store._fts_problem(conn)
        return conn

    def triggers(self, conn):
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}

    def test_open_drops_legacy_triggers_and_repairs(self, m):
        conn = self.legacy(m)
        fresh = SQLiteStore(db_path=m.store.db_path, namespace="t")
        conn = fresh._get_conn()
        assert self.triggers(conn) == {"memories_ai", "memories_ad", "memories_au"}
        assert fresh._fts_problem(conn) is None
        put(fresh, "gamma")
        assert fresh._fts_problem(conn) is None and len(fresh.search_fts("alpha")) == 5

    def test_nothing_is_rebuilt_without_them(self, m, monkeypatch):
        seen = []
        conn = m.store._get_conn()
        conn.set_trace_callback(seen.append)
        m.store.init_schema()
        conn.set_trace_callback(None)
        assert not any("rebuild" in s for s in seen)

    def test_doctor_detects_and_repairs_a_stale_index(self, m):
        put(m.store, "alpha beta")
        conn = m.store._get_conn()
        conn.execute("DROP TRIGGER memories_ai")
        conn.execute("INSERT INTO memories (namespace, project, content) VALUES ('t','dev','lost')")
        conn.commit()
        assert any("FTS index out of sync" in i for i in m.doctor()["issues"])
        report = m.doctor(migrate=True)
        assert "Rebuilt FTS index" in report["migrations_applied"]
        assert not any("FTS" in i for i in report["issues"])
        assert m.store.search_fts("lost")

    def test_a_locked_database_is_not_called_out_of_sync(self, m, monkeypatch):
        def locked(conn):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(m.store, "_fts_problem", locked)
        report = m.doctor(migrate=True)
        assert any("could not run" in i for i in report["issues"])
        assert "backup" not in report and not any("integrity-check" in c for c in report["checks"])

    def test_healthy_index_passes_and_leaves_no_transaction(self, m):
        put(m.store, "alpha")
        report = m.doctor()
        assert any("integrity-check" in c for c in report["checks"])
        assert not m.store._get_conn().in_transaction


class TestReembed:  # M-006
    def two(self, m):
        other = m.store.for_namespace("u")
        ids = [put(m.store, "F:mine"), put(other, "F:theirs", axis=3)]
        gone = put(other, "F:theirs, archived", axis=4)
        other.delete_memory(gone)
        return other, ids, gone

    def test_same_width_touches_only_its_own_namespace(self, m):
        other, (mine, theirs), gone = self.two(m)
        out = m.reembed(backup=False)
        assert out["reembedded"] == 1 and out["namespaces"] == ["t"]
        assert vectors(other, theirs) == (1, 0) and vectors(other, gone) == (0, 1)
        assert other.search_vec(vec(3), limit=1)[0][1] == pytest.approx(0, abs=1e-5)

    def test_rebuild_archived_touches_only_its_own_namespace(self, m):
        other, _, gone = self.two(m)
        m.reindex_archived(rebuild=True)
        assert vectors(other, gone) == (0, 1)

    def test_width_change_refused_then_rebuilds_all(self, m, monkeypatch):
        other, (mine, theirs), gone = self.two(m)
        monkeypatch.setattr(embed_mod, "effective_dims", lambda: 8)
        monkeypatch.setattr(core_mod, "embed",
                            lambda texts, prefix="passage": [vec(dims=8) for _ in texts])
        for refused in (m.reembed(backup=False), m.reindex_archived(rebuild=True)):
            assert "nothing was changed" in refused["error"]
            assert "--all-namespaces" in refused["error"]
        assert m.store.get_vec_dims() == DIMS and vectors(other, theirs) == (1, 0)
        out = m.reembed(backup=False, all_namespaces=True)
        assert out["reembedded"] == 2 and out["archived_reembedded"] == 1 and out["failed"] == 0
        assert m.store.get_vec_dims() == m.store.get_arch_vec_dims() == 8
        assert vectors(m.store, mine) == vectors(other, theirs) == (1, 0)
        assert vectors(other, gone) == (0, 1)

    def test_all_namespaces_opens_no_second_store(self, m, monkeypatch):
        self.two(m)
        monkeypatch.setattr(m.store, "for_namespace", lambda ns: pytest.fail("second store"))
        assert m.reembed(backup=False, all_namespaces=True)["reembedded"] == 2

    def test_unloadable_model_leaves_the_archive_alone(self, m, monkeypatch):
        other, _, gone = self.two(m)
        monkeypatch.setattr(embed_mod, "effective_dims", lambda: 8)
        monkeypatch.setattr(embed_mod, "probe", lambda: "no such model")
        assert "nothing was changed" in m.reindex_archived(rebuild=True, all_namespaces=True)["error"]
        assert vectors(other, gone) == (0, 1)

    def test_memory_archived_during_the_run_has_one_vector(self, m, monkeypatch):
        mid = put(m.store, "F:mine")

        def embed_and_archive(texts, prefix="passage"):
            m.store.delete_memory(mid)
            return [vec() for _ in texts]

        monkeypatch.setattr(core_mod, "embed", embed_and_archive)
        m.reembed(backup=False)
        assert vectors(m.store, mid) == (0, 1)

    def test_dry_run_announces_the_refusal(self, m, monkeypatch):
        self.two(m)
        monkeypatch.setattr(embed_mod, "effective_dims", lambda: 8)
        assert "refused" in m.reembed(dry_run=True)["warning"]
        assert m.reembed(dry_run=True, all_namespaces=True)["would_reembed"] == 2

    def test_width_change_with_one_namespace_needs_no_flag(self, m, monkeypatch):
        mid = put(m.store, "F:mine")
        monkeypatch.setattr(embed_mod, "effective_dims", lambda: 8)
        monkeypatch.setattr(core_mod, "embed",
                            lambda texts, prefix="passage": [vec(dims=8) for _ in texts])
        assert m.reembed(backup=False)["reembedded"] == 1
        assert vectors(m.store, mid) == (1, 0)


class TestSeries:  # M-007, M-013
    def test_parts_of_one_split_do_not_expire_each_other(self, m, monkeypatch):
        monkeypatch.setenv("MNEMOS_SPLIT_THRESHOLD", "300")
        import mnemos.splitter as splitter
        monkeypatch.setattr(splitter, "needs_split", lambda c, *a, **k: True)
        monkeypatch.setattr(splitter, "split_content", lambda c, *a, **k: c.split("\n"))
        out = m.store_memory("dev", "D:TMG SWEEP 2026-10-14 first\nD:TMG SWEEP 2026-10-21 second")
        assert out["status"] == "stored-split" and out["parts"] == 2
        for mid in out["ids"]:
            assert m.store.get_memory(mid).valid_until is None
        later = m.store_memory("dev", "D:TMG SWEEP 2026-10-28 third", skip_dedup=True)
        assert {e["id"] for e in later["evolved"]} == set(out["ids"])

    def test_another_subject_with_the_same_start_is_left_alone(self, m):
        old = m.store_memory("dev", "D:TMG nightly sweep of reviews 2026-10-14 done",
                             skip_dedup=True)["id"]
        out = m.store_memory("dev", "D:TMG nightly sweep of invoices 2026-10-21 done",
                             skip_dedup=True)
        assert "evolved" not in out and m.store.get_memory(old).valid_until is None

    def test_key_ignores_case_and_punctuation(self):
        assert (_series_key("D:TMG Sweep, reviews: 2026-10-14")[1]
                == _series_key("D:tmg sweep reviews 2026-10-21")[1] == "tmg sweep reviews")


class TestStatusMovesTheVector:  # M-014
    def test_archive_and_restore_through_update(self, m):
        mid = put(m.store, "F:a")
        m.update(mid, status="archived")
        assert vectors(m.store, mid) == (0, 1)
        op = m.update(mid, status="active")["op_id"]
        assert vectors(m.store, mid) == (1, 0)
        m.undo(op)
        assert vectors(m.store, mid) == (0, 1)

    def test_missing_vector_is_embedded(self, m):
        mid = put(m.store, "F:a")
        m.delete(mid)
        conn = m.store._get_conn()
        conn.execute("DELETE FROM embed_meta_arch")
        conn.commit()
        assert m.update(mid, status="active")["embedded"] is True
        assert vectors(m.store, mid) == (1, 0)

    def test_editing_an_archived_memory_keeps_it_out_of_the_active_index(self, m):
        mid = put(m.store, "F:a")
        m.delete(mid)
        m.update(mid, content="F:b")
        assert vectors(m.store, mid) == (0, 1)


class TestArchivedSearch:  # M-015
    @pytest.mark.parametrize("mode", ["vec", "hybrid"])
    def test_status_reaches_the_archive_index(self, m, mode):
        live, gone = put(m.store, "F:one"), put(m.store, "F:two")
        m.delete(gone)

        def ids(status):
            return {r["id"] for r in m.search("zzz", status=status, search_mode=mode)["results"]}

        assert ids("active") == {live}
        assert ids("archived") == {gone}
        assert ids("all") == {live, gone}

    def test_distance_order_and_limit_across_indexes(self, m):
        far, near = put(m.store, "F:far", axis=1), put(m.store, "F:near")
        m.delete(near)
        assert [i for i, _ in m.store.search_vec(vec(), status="all", limit=2)] == [near, far]
        assert [i for i, _ in m.store.search_vec(vec(), status="all", limit=1)] == [near]

    def test_archive_of_another_width_does_not_break_the_search(self, m):
        live = put(m.store, "F:one")
        m.store.reset_arch_vec_index(8)
        assert [i for i, _ in m.store.search_vec(vec(), status="all")] == [live]


def test_expired_memory_is_no_duplicate(m, monkeypatch):  # M-016
    old = put(m.store, "F:Disk 512GB", valid_until=PAST)
    seen = []
    monkeypatch.setattr(core_mod.nli, "is_available", lambda: True)
    monkeypatch.setattr(core_mod.nli, "bidirectional_entailment",
                        lambda a, b: seen.append(b) or 1.0)
    monkeypatch.setenv("MNEMOS_DEDUP_CONFIRM", "nli")
    assert m.store.find_cml_subject_matches("t", "dev", "F:Disk%") == []
    out = m.store_memory("dev", "F:Disk 512GB")
    assert out["status"] == "stored" and out["id"] != old and seen == []


class TestValidityDates:  # M-024
    @pytest.mark.parametrize("field,value,expected", [
        ("valid_from", "2026-10-14T15:00", "2026-10-14"),
        ("valid_until", "2026-10-14T15:00", "2026-10-15"),
        ("valid_until", "2026-12-31 23:59:59", "2027-01-01"),
        ("valid_until", "2026-10-14T00:00:00", "2026-10-14"),
        ("valid_until", "9999-12-31T23:59:59", "9999-12-31"),
        ("valid_until", "2026-10-14", "2026-10-14"), ("valid_from", "", None)])
    def test_normalised_to_a_day(self, field, value, expected):
        assert _check_iso(value, field) == expected

    def test_valid_from_today_with_a_time_is_visible_today(self, m):
        mid = m.store_memory("dev", "F:alpha", valid_from=f"{TODAY}T00:01")["id"]
        assert m.store.search_fts("alpha") == [mid]
        m.update(mid, valid_until=f"{TODAY}T23:00")
        assert m.store.search_fts("alpha") == [mid]


@pytest.mark.parametrize("distance_axis,blocked", [(0, True), (1, False)])
def test_failed_reranker_falls_back_to_distance(m, monkeypatch, distance_axis, blocked):  # M-025
    monkeypatch.setenv("MNEMOS_DEDUP_CONFIRM", "rerank")
    monkeypatch.setattr("mnemos.constants.rerank_confirm_calibrated", lambda: True)
    monkeypatch.setattr(core_mod, "rerank", lambda q, docs: docs)
    m.enable_rerank = True
    old = put(m.store, "F:Disk one two three four", axis=distance_axis)
    out = m.store_memory("dev", "F:Disk one two three four")
    assert (out.get("existing_id") == old) is blocked


class TestSnippets:  # M-026
    def text(self):
        filler = " ".join(f"filler{i}" for i in range(600))
        return f"{filler} needle one needle two {filler}"

    def snippet(self, m, chars, text=None, query="needle"):
        put(m.store, text or self.text())
        return m.search(query, search_mode="fts", snippet_chars=chars)["results"][0]["content"]

    @pytest.mark.parametrize("chars", [500, 1000, 2000])
    def test_budget_above_the_token_limit_is_honoured(self, m, chars):
        got = self.snippet(m, chars)
        plain = re.sub("[⟪⟫]", "", got)
        assert chars * 0.9 <= len(plain) <= chars + 6
        assert got.count("⟪needle⟫") == 2
        assert got.startswith("… filler") and got.endswith(" …")

    @pytest.mark.parametrize("chars", [200, 1000])
    @pytest.mark.parametrize("filler", ["⟪", "⟪a ", "⟪ ⟫", "needle ", "x\x02"])
    def test_large_hostile_text_is_fast_and_bounded(self, m, chars, filler):
        put(m.store, "needle " + filler * (200_000 // len(filler)))
        started = time.perf_counter()
        got = m.store.get_snippets([1], "needle", chars=chars)[1]
        assert time.perf_counter() - started < 1
        assert "⟪needle⟫" in got and len(got) < chars * 3

    def test_match_beyond_the_length_cap_is_found(self, m):
        got = self.snippet(m, 1000, "filler " * 40_000 + "needle here " + "filler " * 40_000)
        assert "⟪needle⟫ here" in got and got.startswith("… ") and got.endswith(" …")
        assert "\x02" not in got and len(got) < 1020

    def test_markers_in_the_text_are_not_matches(self, m):
        got = self.snippet(m, 1000, "⟪stray⟫ and ⟪ open, needle ⟫")
        assert got == "⟪stray⟫ and ⟪ open, ⟪needle⟫ ⟫"

    def test_short_memory_is_returned_whole(self, m):
        assert self.snippet(m, 1000, "a needle here") == "a ⟪needle⟫ here"

    def test_small_budget_is_unchanged(self, m):
        assert len(self.snippet(m, 200)) < 420

    @pytest.mark.parametrize("chars", [200, 500])
    def test_text_without_whitespace(self, m, chars):
        got = self.snippet(m, chars, "needle," + "x" * 5000)
        assert "⟪needle⟫" in got and len(got) <= chars + 10
