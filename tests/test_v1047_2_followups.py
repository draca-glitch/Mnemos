"""10.47.2: a dry run does not migrate the store it opens, a failed write
leaves no transaction open, a literal rewrite finds text behind a NUL byte.
Models are stubbed; every database is temporary."""

import os
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

import mnemos.cli as cli
import mnemos.consolidation.phases as phases
import mnemos.core as core_mod
import mnemos.embed as embed_mod
from mnemos.constants import FASTEMBED_DIMS as DIMS
from mnemos.core import Mnemos
from mnemos.ingest import ingest_path
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore


def vec(axis=0):
    v = np.zeros(DIMS, dtype="float32")
    v[axis] = 1.0
    return [float(x) for x in v]


@pytest.fixture(autouse=True)
def stub_embedder(monkeypatch):
    fake = lambda texts, prefix="passage": [vec() for _ in texts]
    monkeypatch.setattr(core_mod, "embed", fake)
    monkeypatch.setattr(embed_mod, "embed", fake)
    monkeypatch.setattr(phases, "fastembed_embed", fake)


def make(path):
    store = SQLiteStore(db_path=str(path), namespace="default")
    return Mnemos(store=store, namespace="default", enable_rerank=False,
                  enable_contradiction_detection=False)


@pytest.fixture
def m(tmp_path):
    mnemos = make(tmp_path / "m.db")
    mnemos.store._get_conn().execute("PRAGMA busy_timeout=20")
    yield mnemos
    mnemos.close()


def put(store, content="F:needle"):
    return store.store_memory(Memory(namespace=store.namespace, project="dev", content=content),
                              embedding=vec(), text_hash="0" * 64)


DRY_RUNS = {
    "bulk_rewrite": lambda m: m.bulk_rewrite("needle", "pin"),
    "bulk_rewrite_regex": lambda m: m.bulk_rewrite("need.e", "pin", use_regex=True),
    "remediate_oversized": lambda m: m.remediate_oversized(dry_run=True),
    "embed_fill": lambda m: m.embed_fill(dry_run=True),
    "reembed": lambda m: m.reembed(dry_run=True),
    "consolidate": lambda m: m.consolidate(execute=False, phases={1, 2, 3, 4, 6}),
}
dry_runs = pytest.mark.parametrize("dry_run", DRY_RUNS.values(), ids=DRY_RUNS)


def on_disk(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


class TestDryRunDoesNotMigrate:
    @pytest.fixture
    def old(self, tmp_path):
        """A store as an early version left it: no namespace, no vectors."""
        folder = tmp_path / "old"
        folder.mkdir()
        conn = sqlite3.connect(folder / "m.db")
        conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, project TEXT, content TEXT, "
                     "tags TEXT, importance INTEGER, status TEXT, created_at TEXT, "
                     "access_count INTEGER)")
        conn.execute("INSERT INTO memories VALUES (1, 'dev', 'F:needle', '', 5, 'active', "
                     "'2026-01-01', 0)")
        conn.commit()
        conn.close()
        return folder

    @dry_runs
    def test_an_older_store_is_refused_and_untouched(self, old, dry_run):
        mnemos, before = make(old / "m.db"), on_disk(old)
        if dry_run is DRY_RUNS["consolidate"]:
            with pytest.raises(RuntimeError) as e:
                dry_run(mnemos)
            error = str(e.value)
        else:
            error = dry_run(mnemos)["error"]
        assert "memories.namespace" in error and "memory_history" in error
        assert on_disk(old) == before
        mnemos.close()
        assert on_disk(old) == before

    @dry_runs
    def test_it_works_once_a_normal_command_has_migrated(self, old, dry_run):
        mnemos = make(old / "m.db")
        try:
            dry_run(mnemos)
        except RuntimeError:
            pass
        assert mnemos.stats()["active"] == 1
        assert "error" not in dry_run(mnemos)
        mnemos.close()

    @dry_runs
    @pytest.mark.parametrize("journal", ["wal", "delete"])
    def test_a_store_that_only_lacks_an_index_is_read_as_it_is(self, tmp_path, dry_run, journal):
        folder = tmp_path / "s"
        folder.mkdir()
        mnemos = make(folder / "m.db")
        put(mnemos.store)
        mnemos.close()
        conn = sqlite3.connect(folder / "m.db")
        conn.execute("DROP INDEX idx_mem_valid_until")
        conn.commit()
        conn.execute(f"PRAGMA journal_mode={journal}")
        conn.close()
        before = on_disk(folder)
        assert "error" not in dry_run(mnemos)
        assert on_disk(folder) == before
        # The next command gets a writable, migrated connection.
        assert put(mnemos.store, "F:two")
        assert mnemos.store._get_conn().execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'idx_mem_valid_until'").fetchone()
        mnemos.close()

    @pytest.mark.parametrize("column", ["embed_meta.text_hash", "retrieval_log.namespace",
                                        "memories.base_importance"])
    def test_one_missing_column_is_named(self, tmp_path, column):
        folder = tmp_path / "s"
        folder.mkdir()
        mnemos = make(folder / "m.db")
        put(mnemos.store)
        mnemos.close()
        conn = sqlite3.connect(folder / "m.db")
        conn.execute("ALTER TABLE {} DROP COLUMN {}".format(*column.split(".")))
        conn.commit()
        conn.close()
        before = on_disk(folder)
        assert column in mnemos.embed_fill(dry_run=True)["error"]
        assert on_disk(folder) == before

    @dry_runs
    def test_a_missing_store_is_not_created(self, tmp_path, dry_run):
        folder = tmp_path / "none"
        mnemos = make(folder / "m.db")
        try:
            assert "no store" in dry_run(mnemos)["error"]
        except RuntimeError as e:
            assert "no store" in str(e)
        assert not folder.exists()

    @dry_runs
    def test_the_wal_of_a_crashed_process_stays_where_it_is(self, old, tmp_path, dry_run):
        if not hasattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE"):
            pytest.skip("needs Python 3.12")
        live = sqlite3.connect(old / "m.db")
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("UPDATE memories SET tags = 'x'")
        live.commit()
        crashed = tmp_path / "crashed"
        crashed.mkdir()
        for name in ("m.db", "m.db-wal"):
            (crashed / name).write_bytes((old / name).read_bytes())
        live.close()
        before = on_disk(crashed)
        try:
            dry_run(make(crashed / "m.db"))
        except RuntimeError:
            pass
        after = on_disk(crashed)
        after.pop("m.db-shm", None)  # an index of the WAL, rebuilt by every reader
        assert after == before

    def test_ingest_does_not_open_the_store(self, old, tmp_path):
        doc = tmp_path / "doc.txt"
        doc.write_text("some text")
        before = on_disk(old)
        assert ingest_path(make(old / "m.db"), str(doc), dry_run=True)["stored"] == 1
        assert on_disk(old) == before

    def test_the_cli_reports_it_without_a_traceback(self, old, capsys):
        args = SimpleNamespace(phases="6", nyx=False, execute=False, surge=False, project=None)
        with pytest.raises(SystemExit):
            cli.cmd_consolidate(make(old / "m.db"), args)
        assert "memories.namespace" in capsys.readouterr().err


# name -> (call, whether the failure reaches the caller)
WRITERS = {
    "get_memory": (lambda s: s.get_memory(1), True),
    "raise_importance": (lambda s: s.raise_importance(1, 9), True),
    "delete_soft": (lambda s: s.delete_memory(1), True),
    "delete_hard": (lambda s: s.delete_memory(1, hard=True), True),
    "store_link": (lambda s: s.store_link(1, 2, "related"), True),
    "store_nyx_insight": (lambda s: s.store_nyx_insight(1, [2], "merge"), True),
    "mark_retrievals_cited": (lambda s: s.mark_retrievals_cited([("q", 1)]), True),
    "mark_retrievals_uncited": (lambda s: s.mark_retrievals_uncited(["q"]), True),
    "set_store_setting": (lambda s: s.set_store_setting("k", "v"), True),
    "unset_store_setting": (lambda s: s.set_store_setting("k", None), True),
    "store_memory": (lambda s: put(s), True),
    "update_memory": (lambda s: s.update_memory(1, {"tags": "x"}), True),
    "apply_memory_changes": (lambda s: s.apply_memory_changes(
        [{"id": 1, "fields": {"tags": "x"}}], "op", "update"), True),
    "move_embedding_to_archive": (lambda s: s.move_embedding_to_archive(1), True),
    "reset_vec_index": (lambda s: s.reset_vec_index(DIMS), True),
    "reset_arch_vec_index": (lambda s: s.reset_arch_vec_index(DIMS), True),
    "log_consolidation_run": (lambda s: s.log_consolidation_run(), False),
    "log_tool_usage": (lambda s: s.log_tool_usage("t"), False),
    "log_retrieval": (lambda s: s.log_retrieval("q", [1]), False),
    "mark_retrieval_useful": (lambda s: s.mark_retrieval_useful(1), False),
}


class TestAFailedWriteLeavesNoTransaction:
    @pytest.mark.parametrize("write, raises", WRITERS.values(), ids=WRITERS)
    def test_on_a_lock(self, m, write, raises):
        store = m.store
        put(store), put(store, "F:two")
        store.log_retrieval("q", [1])
        other = sqlite3.connect(store.db_path, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        try:
            if raises:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    write(store)
            else:
                write(store)
            assert not store._get_conn().in_transaction
        finally:
            other.rollback()
            other.close()
        write(store)  # the same connection works when the lock is gone
        assert not store._get_conn().in_transaction

    @pytest.mark.parametrize("table, call", [
        ("memories", lambda s: s.delete_memory(1, hard=True)),
        ("embed_meta", lambda s: s.reset_vec_index(DIMS)),
        ("embed_meta_arch", lambda s: s.reset_arch_vec_index(DIMS))])
    def test_a_step_that_fails_undoes_the_ones_before(self, m, table, call):
        store = m.store
        put(store)
        store._store_archived_embedding(1, vec())
        conn = store._get_conn()
        conn.execute(f"CREATE TRIGGER fail BEFORE DELETE ON {table} BEGIN "
                     "SELECT RAISE(ABORT, 'no'); END")
        with pytest.raises(sqlite3.IntegrityError):
            call(store)
        assert not conn.in_transaction
        for vectors in ("embed_vec", "embed_vec_arch"):
            assert conn.execute(f"SELECT COUNT(*) FROM {vectors}").fetchone()[0] == 1


class TestLiteralRewriteBehindANul:
    def raw(self, m, content):
        conn = m.store._get_conn()
        mid = conn.execute("INSERT INTO memories (namespace, project, content) "
                           "VALUES ('default', 'dev', ?)", (content,)).lastrowid
        conn.commit()
        return mid

    def test_the_row_is_found_and_rewritten(self, m):
        mid = self.raw(m, "F:head\x00 tail needle end")
        dry = m.bulk_rewrite("needle", "pin")
        assert (dry["matched"], dry["affected"]) == (1, 1)
        m.bulk_rewrite("needle", "pin", dry_run=False, confirm_token=dry["confirm_token"])
        assert m.store.get_memory(mid).content == "F:head tail pin end"

    def test_a_pattern_may_hold_the_nul(self, m):
        self.raw(m, "F:head\x00 tail")
        assert m.bulk_rewrite("head\x00 t", "x")["matched"] == 1
        assert m.bulk_rewrite("head\x00 z", "x")["matched"] == 0

    def test_only_rows_with_the_exact_text_are_loaded(self, m):
        hits = [self.raw(m, "F:50%_å\\ off"), self.raw(m, "F:\x0050%_å\\ off")]
        self.raw(m, "F:50xxå\\ off")
        self.raw(m, "F:50%_Å\\ OFF")
        rows = m.store.find_memories_by_content("default", contains="50%_å\\ off")
        assert [r["id"] for r in rows] == hits
