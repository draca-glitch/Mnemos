"""10.47.1: what the 10.47.0 audit fixes left open. Models are stubbed; every
database is temporary."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

import mnemos.cli as cli
import mnemos.consolidation.orchestrator as orch
import mnemos.consolidation.phases as phases
import mnemos.core as core_mod
import mnemos.embed as embed_mod
import mnemos.nli as nli
import mnemos.rerank as rerank_mod
from mnemos.constants import FASTEMBED_DIMS as DIMS
from mnemos.core import Mnemos
from mnemos.ingest import ingest_path
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore

HEAD = "F:api listens on port 8080 " + "same words here " * 30
A, B = HEAD + "tail alpha", HEAD + "tail omega"


def vec(axis=0):
    v = np.zeros(DIMS, dtype="float32")
    v[axis] = 1.0
    return [float(x) for x in v]


class WordTokenizer:
    """One token per word. `overflowing` holds what truncation cut, as in the
    tokenizers library."""

    def __init__(self, limit):
        self.limit = limit

    def encode(self, *texts, **_):
        words = " ".join(texts).split()
        return SimpleNamespace(overflowing=[1] if len(words) > self.limit else [])


@pytest.fixture
def store(tmp_path):
    s = SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t")
    s._get_conn().execute("PRAGMA busy_timeout=20")
    yield s
    s.close()


@pytest.fixture
def m(store, monkeypatch):
    fake = lambda texts, prefix="passage": [vec() for _ in texts]
    monkeypatch.setattr(core_mod, "embed", fake)
    monkeypatch.setattr(embed_mod, "embed", fake)
    monkeypatch.setattr(phases, "fastembed_embed", fake)
    return Mnemos(store=store, namespace="t", enable_rerank=False,
                  enable_contradiction_detection=False)


def put(store, content, **kw):
    return store.store_memory(
        Memory(namespace=store.namespace, project="dev", content=content, **kw),
        embedding=vec(), text_hash="0" * 64)


def evolves(store):
    return {tuple(r) for r in store._get_conn().execute(
        "SELECT source_id, target_id FROM memory_links WHERE relation_type = 'evolves'")}


class TestDedupSeesTheWholeText:
    @pytest.fixture
    def windows(self, monkeypatch):
        def set_limits(embedder=512, reranker=512):
            for mod, getter, limit in ((embed_mod, "_get_model", embedder),
                                       (rerank_mod, "_get_reranker", reranker)):
                inner = SimpleNamespace(tokenizer=WordTokenizer(limit))
                monkeypatch.setattr(mod, getter, lambda inner=inner: SimpleNamespace(model=inner))
        return set_limits

    @pytest.fixture
    def reranker(self, m, monkeypatch):
        """Scores by the head only: every pair looks like a duplicate."""
        m.enable_rerank = True
        monkeypatch.setenv("MNEMOS_DEDUP_CONFIRM", "rerank")
        monkeypatch.setattr("mnemos.constants.rerank_confirm_calibrated", lambda: True)
        monkeypatch.setattr(core_mod, "rerank", lambda q, docs: [
            {**d, "_rerank_score": 5.0 - i} for i, d in enumerate(docs)])

    def test_embedding_tier_stores_texts_that_differ_past_the_window(self, m, windows):
        windows(embedder=50)
        assert m.store_memory("dev", A)["status"] == "stored"
        assert m.store_memory("dev", B)["status"] == "stored"

    def test_embedding_tier_still_blocks_what_it_sees_whole(self, m, windows):
        windows(embedder=512)
        first = m.store_memory("dev", A)["id"]
        assert m.store_memory("dev", B)["existing_id"] == first

    def test_embedding_tier_counts_the_stored_side_too(self, m, windows):
        windows(embedder=50)
        m.store_memory("dev", A)
        assert m.store_memory("dev", "F:api listens on port 8080")["status"] == "stored"

    def test_reranker_tier_stores_texts_that_differ_past_the_window(self, m, windows, reranker):
        windows(reranker=150)  # each text fits alone, the pair does not
        assert m.store_memory("dev", A)["status"] == "stored"
        assert m.store_memory("dev", B)["status"] == "stored"

    def test_reranker_tier_still_blocks_what_it_sees_whole(self, m, windows, reranker):
        windows()
        first = m.store_memory("dev", A)["id"]
        assert m.store_memory("dev", B)["existing_id"] == first

    def test_a_long_candidate_does_not_hide_a_short_duplicate(self, m, windows, reranker):
        windows(reranker=60)
        put(m.store, A)
        short = put(m.store, "F:api listens on port 8080 now")
        assert m.store_memory("dev", "F:api listens on port 8080")["existing_id"] == short

    @pytest.mark.parametrize("tier", ["embedding", "reranker"])
    def test_identical_long_text_is_a_duplicate(self, m, windows, tier, request):
        if tier == "reranker":
            request.getfixturevalue("reranker")
        windows(50, 50)
        first = m.store_memory("dev", A)["id"]
        assert m.store_memory("dev", A)["existing_id"] == first

    def test_an_unreadable_tokenizer_is_not_a_duplicate(self, m, monkeypatch, capsys):
        monkeypatch.setattr(embed_mod, "_get_model", lambda: object())
        m.store_memory("dev", "F:api listens on port 8080")
        assert m.store_memory("dev", "F:api listens on port 8081")["status"] == "stored"
        assert "tokenizer" in capsys.readouterr().err

    def test_window_check_reads_what_the_model_is_given(self, monkeypatch):
        seen = []
        tok = SimpleNamespace(encode=lambda *t, **k: seen.append(t) or SimpleNamespace(overflowing=[]))
        model = SimpleNamespace(model=SimpleNamespace(tokenizer=tok))
        monkeypatch.setattr(embed_mod, "_get_model", lambda: model)
        monkeypatch.setattr(rerank_mod, "_get_reranker", lambda: model)
        monkeypatch.setattr(embed_mod, "_prefixes", lambda: ("passage: ", "query: "))
        monkeypatch.setattr(embed_mod, "effective_normalize", lambda: True)
        monkeypatch.setattr(rerank_mod, "_needs_cml_map", frozenset("\u2235"))
        assert embed_mod.sees_whole("a \u2235 b")
        assert rerank_mod.sees_whole("a \u2235 b", "c \u2235 d")
        assert seen == [("passage: a because b",), ("a because b", "c because d")]
        monkeypatch.setattr(rerank_mod, "RERANK_MAX_CHARS", 5)
        assert not rerank_mod.sees_whole("a", "c \u2235 d")

    def test_consolidation_keeps_both_tails(self, m, monkeypatch):
        """Equal vectors only nominate a cluster; the merge drops a line on an
        NLI verdict over the whole pair, never on the vectors."""
        ids = [put(m.store, t) for t in (A, B)]
        monkeypatch.setattr(nli, "is_available", lambda: True)
        monkeypatch.setattr(nli, "NLI_MAX_LENGTH", 60)
        monkeypatch.setattr(nli, "_get_scorer", lambda multilingual=False: SimpleNamespace(
            fits=lambda a, b: len((a + " " + b).split()) <= 60, score=lambda a, b: (1.0, 0.0)))
        monkeypatch.setenv("MNEMOS_CLUSTER_GATE", "off")
        stats = orch.run_nyx_cycle(m.store, execute=True, phases={2})
        assert stats["phase2"]["tight_merged"] == 1
        merged = m.store._get_conn().execute(
            "SELECT content FROM memories WHERE status = 'active' AND id NOT IN (?, ?)", ids
        ).fetchone()[0]
        assert "tail alpha" in merged and "tail omega" in merged


class TestDoctorOnALockedDatabase:
    @pytest.fixture
    def locked(self, store):
        """Returns a function that takes the write lock from another connection."""
        other = sqlite3.connect(store.db_path, isolation_level=None)
        yield lambda: other.execute("BEGIN IMMEDIATE")
        other.close()

    def check(self, m, step):
        report = m.doctor(migrate=True)
        assert not m.store._get_conn().in_transaction
        hits = [i for i in report["issues"] if i.startswith(step)]
        assert hits and "locked by another process" in hits[0], report["issues"]
        assert report["status"] == "issues_detected"
        return report

    def test_reembed(self, m, locked):
        put(m.store, "F:alpha")
        locked()
        self.check(m, "Coherence check failed")

    def test_mojibake_repair(self, m, locked):
        put(m.store, "F:tr\u00c3\u00a4d")
        locked()
        self.check(m, "Mojibake check failed")

    def test_orphan_cleanup(self, m, locked):
        m.store._store_archived_embedding(999, vec())
        locked()
        self.check(m, "Archive-lifecycle check failed")

    def test_timestamp_conversion_is_all_or_nothing(self, m, monkeypatch):
        conn = m.store._get_conn()
        put(m.store, "F:alpha")
        conn.execute("DROP TABLE embed_meta_arch")
        conn.execute("CREATE TABLE embed_meta_arch (id INTEGER PRIMARY KEY, source_db TEXT, "
                     "source_id INTEGER, text_hash TEXT, model TEXT, embedded_at TEXT)")
        # Two rows for one memory: the copy into the new table hits its UNIQUE.
        conn.executemany("INSERT INTO embed_meta_arch (source_db, source_id) VALUES (?, ?)",
                         [("memory", 1), ("memory", 1)])
        conn.commit()
        report = m.doctor(migrate=True)
        assert any("Archive-lifecycle" in i for i in report["issues"])
        assert not conn.in_transaction
        assert conn.execute("SELECT COUNT(*) FROM embed_meta_arch").fetchone()[0] == 2
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name LIKE '%_utc_old'").fetchall()

    @pytest.mark.parametrize("tier", ["_store_embedding", "_store_archived_embedding"])
    def test_a_failed_vector_write_leaves_no_transaction(self, m, locked, tier):
        mid = put(m.store, "F:alpha")
        locked()
        with pytest.raises(sqlite3.OperationalError):
            getattr(m.store, tier)(mid, vec())
        assert not m.store._get_conn().in_transaction

    def old_store(self, path):
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, project TEXT, content TEXT, "
                     "tags TEXT, importance INTEGER, status TEXT, created_at TEXT, access_count INTEGER)")
        conn.commit()
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("BEGIN IMMEDIATE")
        return conn

    def test_a_store_that_cannot_be_opened_is_reported(self, tmp_path, monkeypatch, capsys):
        path = str(tmp_path / "old.db")
        other = self.old_store(path)
        real = sqlite3.connect

        class Impatient(sqlite3.Connection):
            def execute(self, sql, *args):
                return super().execute(sql.replace("busy_timeout=5000", "busy_timeout=20"), *args)

        monkeypatch.setattr(sqlite3, "connect", lambda p, **k: real(p, factory=Impatient, **k))
        store = SQLiteStore(db_path=path, namespace="t")
        cli.cmd_doctor(Mnemos(store=store, namespace="t"), SimpleNamespace(migrate=True, json=False))
        assert "locked by another process" in capsys.readouterr().out
        other.rollback()
        cols = {r[1] for r in store._get_conn().execute("PRAGMA table_info(memories)")}
        assert {"namespace", "base_importance"} <= cols
        store.close()

    def test_a_lock_during_the_schema_step_is_not_a_half_open_store(self, tmp_path, monkeypatch):
        store = SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t")
        real, calls = SQLiteStore.init_schema, []

        def once(self):
            calls.append(1)
            if len(calls) == 1:
                raise sqlite3.OperationalError("database is locked")
            real(self)

        monkeypatch.setattr(SQLiteStore, "init_schema", once)
        with pytest.raises(sqlite3.OperationalError):
            store.count_active()
        assert store.count_active() == 0
        store.close()

    def test_retrieval_log_backfill_is_retried_after_a_failure(self, tmp_path):
        path = str(tmp_path / "m.db")
        store = SQLiteStore(db_path=path, namespace="t")
        mid = put(store, "F:alpha")
        conn = store._get_conn()
        conn.execute("DROP TABLE retrieval_log")
        conn.execute("CREATE TABLE retrieval_log (id INTEGER PRIMARY KEY, memory_id INTEGER, "
                     "query TEXT, retrieved_at TEXT, useful INTEGER, session_id TEXT)")
        conn.execute("INSERT INTO retrieval_log (memory_id, query) VALUES (?, 'q')", (mid,))
        conn.execute("CREATE TRIGGER fail BEFORE UPDATE ON retrieval_log BEGIN "
                     "SELECT RAISE(ABORT, 'no'); END")
        conn.commit()
        store.close()
        with pytest.raises(sqlite3.IntegrityError):
            store._get_conn()
        raw = sqlite3.connect(path)
        raw.execute("DROP TRIGGER fail")
        raw.commit()
        raw.close()
        assert store._get_conn().execute(
            "SELECT namespace FROM retrieval_log").fetchone()[0] == "t"
        store.close()


class TestDryRunWritesNothing:
    @pytest.fixture
    def unchanged(self, store):
        """data_version moves when any other connection commits anything."""
        watcher = sqlite3.connect(store.db_path)
        version = lambda: watcher.execute("PRAGMA data_version").fetchone()[0]
        yield version
        watcher.close()

    @pytest.fixture
    def full_store(self, m, monkeypatch):
        monkeypatch.setenv("MNEMOS_LLM_API_KEY", "x")
        monkeypatch.setattr(orch, "llm_is_configured", lambda: True)
        monkeypatch.setattr(nli, "is_available", lambda: True)
        monkeypatch.setattr(nli, "line_max_duplicate", lambda a, b, **k: 1.0)
        monkeypatch.setattr(nli, "line_max_contradiction", lambda a, b, **k: 1.0)

        def no_llm(*a, **k):
            raise AssertionError("a dry run called the LLM")
        monkeypatch.setattr(phases, "opus_chat", no_llm)
        ids = [put(m.store, f"F:fact number {i}") for i in range(12)]
        conn = m.store._get_conn()
        conn.execute("UPDATE memories SET project = 'work' WHERE id > 6")
        conn.execute("UPDATE memories SET access_count = 3, last_accessed = '2020-01-01' "
                     "WHERE id = 1")
        conn.execute("UPDATE memories SET status = 'archived' WHERE id = ?", (ids[-1],))
        conn.execute("INSERT INTO memory_links (source_id, target_id, relation_type) "
                     "VALUES (1, 12, 'related'), (2, 3, 'contradiction-candidate')")
        conn.execute("INSERT INTO retrieval_log (memory_id, query, retrieved_at) "
                     "VALUES (1, 'q', '2020-01-01')")
        conn.commit()
        return m

    @pytest.mark.parametrize("judge", ["llm", "queue"])
    def test_consolidate(self, full_store, unchanged, monkeypatch, judge):
        monkeypatch.setenv("MNEMOS_CONTRADICT_JUDGE", judge)
        before = unchanged()
        stats = full_store.consolidate(execute=False, phases={1, 2, 3, 4, 5, 6})
        assert set(stats) == {f"phase{i}" for i in range(1, 7)}
        assert stats["phase6"]["orphans_cleaned"] and stats["phase6"]["stale_links_removed"]
        assert unchanged() == before
        tables = {r[0] for r in full_store.store._get_conn().execute(
            "SELECT name FROM sqlite_master")}
        assert not tables & {"contradict_audit", "nli_scan_cache", "idx_links_type"}

    def test_a_write_in_a_dry_run_is_refused(self, full_store, unchanged, monkeypatch):
        monkeypatch.setattr(orch, "cleanup_orphan_vectors", lambda conn, execute: conn.execute(
            "DELETE FROM memories"))
        before = unchanged()
        with pytest.raises(sqlite3.OperationalError):
            full_store.consolidate(execute=False, phases={6})
        assert unchanged() == before
        assert put(full_store.store, "F:writable again")

    def test_other_dry_runs(self, full_store, unchanged, tmp_path):
        put(full_store.store, "F:long\n" + "\n".join(f"F:line {i} of many" for i in range(400)))
        doc = tmp_path / "doc.txt"
        doc.write_text("some text")
        before = unchanged()
        assert full_store.remediate_oversized(dry_run=True)["split"] == 1
        full_store.embed_fill(dry_run=True)
        full_store.reembed(dry_run=True)
        full_store.bulk_rewrite("fact", "claim")
        ingest_path(full_store, str(doc), dry_run=True)
        full_store.doctor()
        assert unchanged() == before


class TestUndoSeriesExpiry:
    OLD, NEW = "D:TMG SWEEP 2026-10-14 done", "D:TMG SWEEP 2026-10-21 done"

    def expire(self, m):
        old = m.store_memory("dev", self.OLD, skip_dedup=True)["id"]
        res = m.store_memory("dev", self.NEW, skip_dedup=True)
        return old, res["id"], res["evolved"][0]["op_id"]

    def test_the_link_goes_with_the_expiry_and_comes_back(self, m):
        old, new, op = self.expire(m)
        other = put(m.store, "F:other")
        m.store.store_link(old, other, "evolves")
        m.store.store_link(old, new, "related")
        undone = m.undo(op)
        assert m.store.get_memory(old).valid_until is None
        assert evolves(m.store) == {(old, other)}
        assert m.store._get_conn().execute(
            "SELECT COUNT(*) FROM memory_links WHERE relation_type = 'related'").fetchone()[0] == 1
        m.undo(undone["op_id"])
        assert evolves(m.store) == {(old, other), (old, new)}
        assert m.store.get_memory(old).valid_until

    def test_a_link_that_was_there_before_stays(self, m, monkeypatch):
        def judge(self, new_id, content, project, embedding):
            for (mid,) in self.store._get_conn().execute(
                    "SELECT id FROM memories WHERE id < ?", (new_id,)).fetchall():
                self.store.store_link(mid, new_id, "evolves", 0.9)
        monkeypatch.setattr(Mnemos, "_detect_contradictions", judge)
        m.enable_contradiction_detection = True
        old, new, op = self.expire(m)
        m.undo(op)
        assert m.store.get_memory(old).valid_until is None
        assert evolves(m.store) == {(old, new)}

    def test_link_and_expiry_commit_together(self, m):
        old = m.store_memory("dev", self.OLD, skip_dedup=True)["id"]
        m.store._get_conn().execute(
            "CREATE TRIGGER fail BEFORE UPDATE OF valid_until ON memories BEGIN "
            "SELECT RAISE(ABORT, 'no'); END")
        with pytest.raises(sqlite3.Error):
            m.store_memory("dev", self.NEW, skip_dedup=True)
        assert evolves(m.store) == set() and m.store.get_memory(old).valid_until is None

    def test_a_protected_memory_gets_the_link_only(self, m):
        old = m.store_memory("dev", self.OLD, skip_dedup=True, verified=True)["id"]
        res = m.store_memory("dev", self.NEW, skip_dedup=True)
        assert "op_id" not in res["evolved"][0] and evolves(m.store) == {(old, res["id"])}
        assert m.history(memory_id=old) == []


class TestBulkRewriteAndNul:
    def rewrite(self, m, *args, **kw):
        dry = m.bulk_rewrite(*args, **kw)
        return dry, m.bulk_rewrite(*args, dry_run=False, confirm_token=dry.get("confirm_token"), **kw)

    @pytest.mark.parametrize("use_regex", [False, True])
    def test_dry_run_and_write_agree(self, m, use_regex):
        keep = put(m.store, "F:needle")
        change = put(m.store, "F:needle\x00 two")
        dry, wet = self.rewrite(m, "needle", "pi\x00n", use_regex=use_regex)
        assert (dry["matched"], dry["affected"]) == (wet["matched"], wet["affected"]) == (2, 2)
        assert dry["changes"] == wet["changes"]
        assert m.store.get_memory(keep).content == "F:pin"
        assert m.store.get_memory(change).content == "F:pin two"

    @pytest.mark.parametrize("use_regex", [False, True])
    def test_no_effect_after_stripping_gives_no_token(self, m, use_regex):
        put(m.store, "F:needle")
        dry = m.bulk_rewrite("needle", "need\x00le", use_regex=use_regex)
        assert (dry["matched"], dry["affected"], dry["changes"]) == (1, 0, [])
        assert "confirm_token" not in dry

    @pytest.mark.parametrize("use_regex", [False, True])
    def test_rows_without_effect_do_not_count_against_the_limit(self, m, use_regex):
        for i in range(3):
            put(m.store, f"F:needle {i}")
        out = m.bulk_rewrite("needle", "need\x00le", use_regex=use_regex, max_affected=1)
        assert "error" not in out and out["affected"] == 0

    @pytest.mark.parametrize("use_regex", [False, True])
    def test_preview_shows_the_match(self, m, use_regex):
        put(m.store, "F:" + "filler " * 100 + "needle end")
        out = m.bulk_rewrite("needle", "pi\x00n", use_regex=use_regex)
        assert "pin end" in out["changes"][0]["after"]

    def test_undo_restores_the_row_as_it_was(self, m):
        mid = put(m.store, "F:needle\x00 two")
        _, wet = self.rewrite(m, "needle", "pin")
        assert m.store.get_memory(mid).content == "F:pin two"
        assert "error" not in m.undo(wet["op_id"])
        assert m.store.get_memory(mid).content == "F:needle\x00 two"
