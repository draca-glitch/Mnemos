"""10.47.0, group 1: consolidation loses nothing, fails closed, is reversible.

Findings M-002 to M-005, M-008 to M-012, M-020 and M-022 of the 2026-12-24
audit. Models are stubbed; every database is temporary.
"""

import json
from datetime import date, timedelta

import numpy as np
import pytest

import mnemos.consolidation.orchestrator as orch
import mnemos.consolidation.phases as phases
import mnemos.core as core_mod
import mnemos.nli as nli
from mnemos.constants import FASTEMBED_DIMS as DIMS
from mnemos.core import Mnemos
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore

TODAY = date.today().isoformat()
PAST = (date.today() - timedelta(days=30)).isoformat()
FUTURE = (date.today() + timedelta(days=30)).isoformat()


def vec(axis=0, lean=0.0):
    v = np.zeros(DIMS, dtype="float32")
    v[axis] = 1.0
    v[-1] = lean
    return [float(x) for x in v / np.linalg.norm(v)]


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    fake = lambda texts, prefix="passage": [vec() for _ in texts]
    monkeypatch.setattr(phases, "fastembed_embed", fake)
    monkeypatch.setattr(core_mod, "embed", fake)
    monkeypatch.setattr(phases.time, "sleep", lambda s: None)


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t")


def put(store, content, axis=0, lean=0.0, created="2026-01-01 00:00:00", **kw):
    lock = kw.pop("consolidation_lock", 0)
    mid = store.store_memory(
        Memory(namespace=store.namespace, project="dev", content=content,
               consolidation_lock=lock, **kw),
        embedding=vec(axis, lean), text_hash="h" * 64)
    conn = store._get_conn()
    conn.execute("UPDATE memories SET created_at=?, updated_at=? WHERE id=?",
                 (created, created, mid))
    conn.commit()
    return mid


def snapshot(store):
    return phases.load_embeddings(store._get_conn(), namespace=store.namespace)


def row(store, mid):
    return dict(store._get_conn().execute(
        "SELECT * FROM memories WHERE id=?", (mid,)).fetchone())


def links(store, relation=None):
    rows = store._get_conn().execute(
        "SELECT source_id, target_id, relation_type FROM memory_links").fetchall()
    return {tuple(r) for r in rows if relation in (None, r[2])}


def link(store, a, b, relation, strength=0.5):
    assert store.store_link(a, b, relation, strength)


def has_vec(store, mid, archived=False):
    meta = "embed_meta_arch" if archived else "embed_meta"
    return store._get_conn().execute(
        f"SELECT COUNT(*) FROM {meta} WHERE source_id=?", (mid,)).fetchone()[0] == 1


def merge(store, ids, content="F:merged fact"):
    _, _, mem = snapshot(store)
    return phases.apply_merge(store._get_conn(), ids, content, mem, namespace="t")


class TestMergeMetadata:  # M-002
    def test_verified_needs_every_source(self, store):
        a = put(store, "F:alpha", verified=1)
        b = put(store, "F:beta")
        assert row(store, merge(store, [a, b]))["verified"] == 0

    def test_verified_kept_when_all_are(self, store):
        a = put(store, "F:alpha", verified=1)
        b = put(store, "F:beta", verified=1)
        assert row(store, merge(store, [a, b]))["verified"] == 1

    def test_protective_tag_of_one_source_survives(self, store):
        a = put(store, "F:alpha", tags="STRICTLY-PRIVATE,x")
        b = put(store, "F:beta", tags="Evergreen-note")
        tags = row(store, merge(store, [a, b]))["tags"].split(",")
        assert "STRICTLY-PRIVATE" in tags and "Evergreen-note" in tags
        assert "x" not in tags

    def test_protective_tag_ignores_the_tag_budget(self):
        kept = phases.filter_chunk_tags(
            "text", {"Private", "a" * 30}, {"a" * 30}, budget=5)
        assert kept == ["Private"]

    def test_subcategory_copied_only_when_sources_agree(self, store):
        same = [put(store, c, subcategory="tmg") for c in ("F:a1", "F:a2")]
        differ = [put(store, "F:b1", subcategory="tmg"), put(store, "F:b2", subcategory="kay")]
        assert row(store, merge(store, same))["subcategory"] == "tmg"
        assert row(store, merge(store, differ))["subcategory"] is None

    @pytest.mark.parametrize("window", [{"valid_until": PAST}, {"valid_until": TODAY},
                                        {"valid_from": FUTURE}])
    def test_non_current_rows_are_not_candidates(self, store, window):
        a = put(store, "F:alpha", **window)
        b = put(store, "F:beta")
        everything, mergeable, _ = snapshot(store)
        assert a in everything and set(mergeable) == {b}
        assert merge(store, [a, b]) is None
        assert row(store, a)["status"] == row(store, b)["status"] == "active"

    def test_different_windows_do_not_cluster_or_merge(self, store):
        a = put(store, "F:alpha", valid_until=FUTURE)
        b = put(store, "F:beta")
        _, mergeable, mem = snapshot(store)
        ids, sim = phases.cosine_similarity_matrix(mergeable)
        assert phases.find_clusters(ids, sim, 0.8, mem) == []
        assert merge(store, [a, b]) is None

    def test_shared_window_is_copied(self, store):
        ids = [put(store, c, valid_from=PAST, valid_until=FUTURE) for c in ("F:a", "F:b")]
        merged = row(store, merge(store, ids))
        assert (merged["valid_from"], merged["valid_until"]) == (PAST, FUTURE)

    def test_undo_reverses_a_merge(self, store):
        other = put(store, "F:other", axis=1)
        a = put(store, "F:alpha", tags="x")
        b = put(store, "F:beta", tags="y")
        link(store, a, other, "informs")
        new = merge(store, [a, b])
        orch.cleanup_stale_links(store._get_conn())
        m = Mnemos(store=store, namespace="t", enable_rerank=False)
        ops = {h["op_id"] for h in m.history()}
        assert len(ops) == 1
        out = m.undo(ops.pop())
        assert "error" not in out, out
        assert row(store, new)["status"] == "archived"
        for mid, tags in ((a, "x"), (b, "y")):
            assert row(store, mid)["status"] == "active" and row(store, mid)["tags"] == tags
            assert has_vec(store, mid) and not has_vec(store, mid, archived=True)
        assert has_vec(store, new, archived=True) and not has_vec(store, new)
        assert links(store) == {(a, other, "informs")}
        orch.cleanup_stale_links(store._get_conn())
        redo = m.undo(out["op_id"])
        assert row(store, new)["status"] == "active" and row(store, a)["status"] == "archived"
        orch.cleanup_stale_links(store._get_conn())
        assert links(store) == {(new, other, "informs")}
        m.undo(redo["op_id"])
        assert links(store) == {(a, other, "informs")}

    def test_undone_merge_is_not_made_again(self, store, monkeypatch):
        monkeypatch.setenv("MNEMOS_MERGE_ENGINE", "mechanical")
        monkeypatch.setattr(phases, "nli_cluster_gate", lambda c, m: list(c))
        monkeypatch.setattr(phases, "mechanical_merge_cluster", lambda c, m: "F:a and b")
        a, b = put(store, "F:a"), put(store, "F:b")
        m = Mnemos(store=store, namespace="t", enable_rerank=False)
        assert orch.run_nyx_cycle(store, execute=True, phases={2})["phase2"]["tight_merged"] == 1
        m.undo(m.history()[0]["op_id"])
        assert orch.run_nyx_cycle(store, execute=True, phases={2})["phase2"]["tight_merged"] == 0
        assert row(store, a)["status"] == row(store, b)["status"] == "active"

    def test_undo_does_not_archive_an_edit_of_the_merged_memory(self, store):
        ids = [put(store, "F:alpha"), put(store, "F:beta")]
        new = merge(store, ids)
        m = Mnemos(store=store, namespace="t", enable_rerank=False)
        op = m.history()[0]["op_id"]
        m.update(new, content="F:merged fact and a new one")
        assert "edited since the merge" in m.undo(op)["error"]
        assert row(store, new)["status"] == "active"
        assert "error" not in m.undo(op, force=True)


class TestStaleSnapshot:  # M-003
    def test_merge_skips_a_source_edited_after_the_snapshot(self, store):
        a, b = put(store, "F:alpha"), put(store, "F:beta")
        _, _, mem = snapshot(store)
        store.update_memory(a, {"content": "F:alpha corrected"})
        assert phases.apply_merge(store._get_conn(), [a, b], "F:alpha", mem) is None
        assert row(store, a)["content"] == "F:alpha corrected"
        assert row(store, a)["status"] == "active"

    def test_merge_skips_a_source_tagged_within_the_same_second(self, store):
        a, b = put(store, "F:alpha"), put(store, "F:beta")
        _, _, mem = snapshot(store)
        conn = store._get_conn()
        conn.execute("UPDATE memories SET tags = 'STRICTLY-PRIVATE' WHERE id = ?", (a,))
        conn.commit()
        assert phases.apply_merge(conn, [a, b], "F:x", mem) is None

    @pytest.mark.parametrize("verdict", ["SUPERSEDED", "EVOLVED", "COMPATIBLE", "CONTRADICTS"])
    def test_verdict_skipped_when_a_side_was_edited_during_the_call(
            self, store, monkeypatch, verdict):
        a, b = pair(store)

        def judge(*_a, **_k):
            store.update_memory(a, {"content": "F: disk is 1TB, corrected"})
            return f"{verdict}|reason"

        stats = run_judge(store, monkeypatch, judge)
        assert row(store, a)["status"] == "active" and row(store, a)["valid_until"] is None
        assert links(store) == set()
        assert stats["stale_skipped"] == 1 and stats["judged"] == 0


class TestMergeAtomicity:  # M-004
    def test_failed_vector_move_rolls_everything_back(self, store, monkeypatch):
        ids = [put(store, c) for c in ("F:a", "F:b", "F:c")]
        real, calls = phases.move_embedding_to_archive_conn, []

        def flaky(conn, mid, source_key="memory"):
            calls.append(mid)
            if len(calls) == 2:
                raise OSError("disk I/O error")
            return real(conn, mid, source_key)

        monkeypatch.setattr(phases, "move_embedding_to_archive_conn", flaky)
        assert merge(store, ids) is None
        conn = store._get_conn()
        assert not conn.in_transaction
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM memory_history").fetchone()[0] == 0
        for mid in ids:
            assert row(store, mid)["status"] == "active"
            assert has_vec(store, mid) and not has_vec(store, mid, archived=True)

    def test_vector_move_joins_an_open_transaction(self, store):
        from mnemos.storage.sqlite_store import move_embedding_to_archive_conn
        a = put(store, "F:a")
        conn = store._get_conn()
        conn.execute("UPDATE memories SET tags='z' WHERE id=?", (a,))
        assert move_embedding_to_archive_conn(conn, a)
        assert conn.in_transaction
        conn.rollback()
        assert row(store, a)["tags"] == "" and has_vec(store, a)

    def test_failure_is_counted_as_failure(self, store, monkeypatch):
        put(store, "F:the same line about disks"), put(store, "F:the same line about disks too")
        monkeypatch.setattr(phases, "nli_cluster_gate", lambda c, m: list(c))
        monkeypatch.setattr(phases, "mechanical_merge_cluster", lambda c, m: "F:x")
        monkeypatch.setattr(phases, "archive_memory",
                            lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
        _, mergeable, mem = snapshot(store)
        stats = phases.phase_dedup(store._get_conn(), mergeable, mem, False, execute=True)
        assert stats["merge_aborted"] == 1 and stats["tight_merged"] == 0


class _TruncatingScorer:
    """Entailment as a 512-token model sees it: only the head is compared."""

    def fits(self, a, b):
        return len(a.split()) + len(b.split()) <= nli.NLI_MAX_LENGTH

    def score(self, a, b):
        return (0.97 if a.split()[:200] == b.split()[:200] else 0.1), 0.0


class TestNliTruncation:  # M-005
    LONG = "the server keeps this fact " * 110

    @pytest.fixture(autouse=True)
    def scorer(self, monkeypatch):
        monkeypatch.setattr(nli, "is_available", lambda: True)
        monkeypatch.setattr(nli, "_get_scorer", lambda multilingual=False: _TruncatingScorer())
        monkeypatch.setattr(nli, "embed", lambda texts, prefix="passage": [])

    def test_unseen_tail_is_not_a_duplicate(self):
        assert nli.bidirectional_entailment(self.LONG + "port 1", self.LONG + "port 2") == 0.0
        assert nli.line_max_duplicate(self.LONG + "port 1", self.LONG + "port 2") == 0.0
        assert nli.p_entailment(self.LONG + "port 1", self.LONG + "port 2") == 0.0

    def test_identical_and_short_texts_still_match(self):
        assert nli.bidirectional_entailment(self.LONG, self.LONG) == 1.0
        assert nli.line_max_duplicate(self.LONG, self.LONG) == 1.0
        assert nli.bidirectional_entailment("the disk is full", "the disk is full ") == 1.0

    def test_mechanical_merge_keeps_both_long_lines(self):
        from mnemos.consolidation.mechanical import mechanical_merge_cluster
        mem = {i: {"id": i, "created_at": str(i), "content": f"F:{self.LONG}port {i}"}
               for i in (1, 2)}
        merged = mechanical_merge_cluster([1, 2], mem)
        assert "port 1" in merged and "port 2" in merged

    def test_store_accepts_the_longer_variant(self, store, monkeypatch):
        monkeypatch.setenv("MNEMOS_DEDUP_CONFIRM", "nli")
        m = Mnemos(store=store, namespace="t", enable_rerank=False,
                   enable_contradiction_detection=False)
        assert m.store_memory("dev", self.LONG + "port 1")["status"] == "stored"
        assert m.store_memory("dev", self.LONG + "port 2").get("status") == "stored"
        assert "existing_id" in m.store_memory("dev", self.LONG + "port 2")


def pair(store, **older):
    a = put(store, "F: disk is 512GB", axis=0, created="2026-01-01 00:00:00", **older)
    b = put(store, "F: disk is 256GB", axis=0, lean=1.0, created="2026-02-01 00:00:00")
    return a, b


def run_judge(store, monkeypatch, reply, judge="llm"):
    monkeypatch.delenv("MNEMOS_NYX_CONTRADICT_FINDER", raising=False)
    monkeypatch.setattr(phases, "opus_chat",
                        reply if callable(reply) else lambda *a, **k: reply)
    everything, _, mem = snapshot(store)
    return phases.phase_contradict(store._get_conn(), everything, mem, False,
                                   execute=True, judge=judge, namespace=store.namespace)


class TestVerdictGuard:  # M-008, M-009
    @pytest.mark.parametrize("protection", [
        {"verified": 1}, {"importance": 9}, {"consolidation_lock": 1}, {"tags": "a,evergreen"}])
    @pytest.mark.parametrize("verdict,relation", [
        ("SUPERSEDED", "superseded_by"), ("EVOLVED", "evolves")])
    def test_protected_memory_gets_the_link_only(
            self, store, monkeypatch, capsys, protection, verdict, relation):
        a, b = pair(store, **protection)
        stats = run_judge(store, monkeypatch, f"{verdict}|steered")
        after = row(store, a)
        assert after["status"] == "active" and after["valid_until"] is None
        assert links(store) == {(a, b, relation)}
        assert stats[f"{verdict.lower()}_skipped"] == 1 and stats[verdict.lower()] == 0
        assert "NOT applied" in capsys.readouterr().out

    def test_applied_verdicts_can_be_undone(self, store, monkeypatch):
        m = Mnemos(store=store, namespace="t", enable_rerank=False)
        a, b = pair(store)
        run_judge(store, monkeypatch, "EVOLVED|later value")
        assert row(store, a)["valid_until"] == TODAY
        op, = {h["op_id"] for h in m.history()}
        assert {h["operation"] for h in m.history()} == {"nyx-evolved"}
        assert "error" not in m.undo(op)
        assert row(store, a)["valid_until"] is None
        assert links(store) == {(a, b, "contradiction-cleared")}

    def test_superseded_can_be_undone(self, store, monkeypatch):
        m = Mnemos(store=store, namespace="t", enable_rerank=False)
        a, b = pair(store)
        run_judge(store, monkeypatch, "SUPERSEDED|replaced")
        assert row(store, a)["status"] == "archived" and has_vec(store, a, archived=True)
        op, = {h["op_id"] for h in m.history()}
        assert "error" not in m.undo(op)
        assert row(store, a)["status"] == "active" and row(store, a)["tags"] == ""
        assert has_vec(store, a)
        assert links(store) == {(a, b, "contradiction-cleared")}
        assert run_judge(store, monkeypatch, "SUPERSEDED|again")["judged"] == 0

    def test_series_evolution_uses_the_same_guard(self, store):
        m = Mnemos(store=store, namespace="t", enable_rerank=False,
                   enable_contradiction_detection=False)
        old = m.store_memory("dev", "D:TMG SWEEP 2026-10-14 done", skip_dedup=True,
                             tags="evergreen")["id"]
        res = m.store_memory("dev", "D:TMG SWEEP 2026-10-21 done", skip_dedup=True)
        assert "evergreen" in res["evolved"][0]["guard"]
        assert row(store, old)["valid_until"] is None


class TestLinks:  # M-010
    def test_merge_moves_links_and_keeps_direction(self, store):
        x, y = put(store, "F:x", axis=1), put(store, "F:y", axis=2)
        a, b = put(store, "F:a"), put(store, "F:b")
        link(store, a, x, "informs")
        link(store, y, b, "enables")
        link(store, a, b, "related")
        link(store, a, y, "contradiction-cleared")
        new = merge(store, [a, b])
        orch.cleanup_stale_links(store._get_conn())
        assert links(store) == {(new, x, "informs"), (y, new, "enables")}

    @pytest.mark.parametrize("relation", ["superseded_by", "evolves", "merged_into"])
    def test_cleanup_keeps_the_audit_trail(self, store, relation):
        a, b = put(store, "F:a"), put(store, "F:b")
        link(store, a, b, relation)
        link(store, a, b, "related")
        store.delete_memory(a)
        assert orch.cleanup_stale_links(store._get_conn(), execute=False) == 1
        assert orch.cleanup_stale_links(store._get_conn()) == 1
        assert links(store) == {(a, b, relation)}


class TestJudgeReply:  # M-011
    @pytest.mark.parametrize("text,expected", [
        ("SUPERSEDED|x", "SUPERSEDED"), ("**SUPERSEDED**|x", "SUPERSEDED"),
        ("**Evolved:** x", "EVOLVED"), ("Compatible: both hold", "COMPATIBLE"),
        ("CLASSIFICATION: COMPATIBLE\nEXPLANATION: fine", "COMPATIBLE"),
        ("**Verdict:** `CONTRADICTS` | x", "CONTRADICTS"), ("UNRELATED", "UNRELATED"),
        ("I'm sorry, I can't help with that.", None), ("", None),
        ("NOT COMPATIBLE | x", None), ("SUPERSEDED or EVOLVED, hard to say", None),
        ("SUPERSEDED: no\nCOMPATIBLE: yes", None), ("SUPERSEDED does not apply here", None),
        ("SUPERSEDED|EVOLVED|CONTRADICTS|COMPATIBLE|UNRELATED", None),
        ("SUPERSEDED|x\nCLASSIFICATION: COMPATIBLE", None),
        ("COMPATIBLE|Not the same subject", "COMPATIBLE"), ("COMPATIBLE|no conflict", "COMPATIBLE"),
        ("EVOLVED|the value changed, this does not contradict: it is later", "EVOLVED")])
    def test_parser(self, text, expected):
        assert phases._parse_contradict(text)[0] == expected

    def test_explanation_is_kept(self):
        assert phases._parse_contradict("**EVOLVED**: new value")[1] == "new value"

    def test_unparseable_reply_leaves_the_pair_queued(self, store, monkeypatch):
        a, b = pair(store)
        link(store, a, b, "contradiction-candidate")
        stats = run_judge(store, monkeypatch, "I cannot judge this.")
        assert links(store) == {(a, b, "contradiction-candidate")}
        assert stats["parse_failures"] == 1 and stats["compatible"] == 0


class TestQueue:  # M-022, M-021 (queue part)
    def test_outage_keeps_the_queue(self, store, monkeypatch, capsys):
        a, b = pair(store)
        link(store, a, b, "contradiction-candidate")
        stats = run_judge(store, monkeypatch, None)
        assert links(store) == {(a, b, "contradiction-candidate")}
        assert stats["judge_failures"] == 1 and stats["judged"] == 0
        assert "0 judged" in capsys.readouterr().out

    def test_failed_write_keeps_the_queue(self, store, monkeypatch):
        a, b = pair(store)
        link(store, a, b, "contradiction-candidate")
        monkeypatch.setattr(phases, "move_embedding_to_archive_conn",
                            lambda *x, **k: (_ for _ in ()).throw(OSError("boom")))
        stats = run_judge(store, monkeypatch, "SUPERSEDED|x")
        assert links(store) == {(a, b, "contradiction-candidate")}
        assert row(store, a)["status"] == "active" and stats["apply_failures"] == 1

    def test_verdict_consumes_the_candidate(self, store, monkeypatch):
        a, b = pair(store)
        link(store, b, a, "contradiction-candidate")
        run_judge(store, monkeypatch, "COMPATIBLE|x")
        assert links(store) == {(a, b, "contradiction-cleared")}

    def test_other_namespace_and_other_project_queue_untouched(self, store, monkeypatch):
        pair(store)
        other = store.for_namespace("u")
        c, d = put(other, "F:c"), put(other, "F:d")
        link(other, c, d, "contradiction-candidate")
        run_judge(store, monkeypatch, "COMPATIBLE|x")
        assert links(store, "contradiction-candidate") == {(c, d, "contradiction-candidate")}


class TestNamespace:  # M-012
    def test_writes_follow_the_store_not_the_environment(self, store, monkeypatch):
        monkeypatch.setenv("MNEMOS_NAMESPACE", "someone-else")
        monkeypatch.setenv("MNEMOS_MERGE_ENGINE", "mechanical")
        monkeypatch.setattr(phases, "nli_cluster_gate", lambda c, m: list(c))
        monkeypatch.setattr(phases, "mechanical_merge_cluster", lambda c, m: "F:a and b")
        put(store, "F:a"), put(store, "F:b")
        stats = orch.run_nyx_cycle(store, execute=True, phases={2})
        assert stats["phase2"]["tight_merged"] == 1
        spaces = store._get_conn().execute("SELECT DISTINCT namespace FROM memories").fetchall()
        assert [r[0] for r in spaces] == ["t"]

    def test_foreign_sources_are_refused(self, store):
        a = put(store, "F:a")
        b = put(store.for_namespace("u"), "F:b")
        mem = {a: row(store, a), b: row(store, b)}
        assert phases.apply_merge(store._get_conn(), [a, b], "F:x", mem) is None

    def test_bridge_and_synthesis_namespace(self, store, monkeypatch):
        monkeypatch.setenv("MNEMOS_NAMESPACE", "someone-else")
        cid = phases.store_bridge_insight(store._get_conn(), 1, 2, "x", namespace="t")
        assert row(store, cid)["namespace"] == "t"
        for i in range(10):
            put(store, f"F:fact {i}")
        monkeypatch.setattr(phases, "opus_chat", lambda *a, **k: "L: an insight")
        everything, _, mem = snapshot(store)
        phases.phase_synthesize(store._get_conn(), everything, mem, execute=True)
        spaces = store._get_conn().execute("SELECT DISTINCT namespace FROM memories").fetchall()
        assert [r[0] for r in spaces] == ["t"]


class TestLlmMergeReply:  # M-020
    MEM = {1: {"project": "dev", "content": "F: backup runs at 03:45 to the storage box"},
           2: {"project": "dev", "content": "F: backup keeps 14 days on the storage box"}}

    def merged(self, monkeypatch, reply):
        monkeypatch.setattr(phases, "opus_chat", lambda *a, **k: reply)
        return phases.merge_cluster([1, 2], self.MEM)

    @pytest.mark.parametrize("reply", [
        "I'm sorry, I can't merge these.",
        "F: backup runs to the storage box and keeps 14 days",
        "F: backup runs at 03:45 to the storage box, keeps 14 days, port 9999",
        "03:45 14"])
    def test_bad_reply_falls_back_to_concatenation(self, monkeypatch, reply):
        out = self.merged(monkeypatch, reply)
        assert "runs at 03:45" in out and "keeps 14 days" in out and "9999" not in out
        assert out.count("F:") == 2

    def test_good_reply_is_used(self, monkeypatch):
        good = "F: backup runs at 03:45 to the storage box, keeps 14 days"
        assert self.merged(monkeypatch, good) == good


    @pytest.mark.parametrize("a,b,reply,ok", [
        ("F: Alerts go to the owner, Anna Lindqvist", "F: Alerts go to the pager first",
         "F: Alerts go to the pager first, then to the owner", False),
        ("F: never restart the worker by hand", "F: the worker runs nightly",
         "F: always restart the worker by hand; the worker runs nightly", False),
        ("F: retries 5", "F: timeout 15", "F: retries 15, timeout 5", False),
        ("F: retries 5", "F: timeout 15", "F: retries, timeout 15", False),
        ("F: the plan is ready", "F: the plan was reviewed",
         "F: the plan is ready and was reviewed by Bob Karlsson", False),
        ("F: server has 64GB memory", "F: maintenance 03:45-04:15",
         "F: server has 64 GB memory; maintenance 03:45 to 04:15", True)])
    def test_reply_check(self, a, b, reply, ok):
        assert (phases._merge_reply_problem(reply, a, b, f"{a}\n{b}") is None) is ok


def test_history_links_field_is_json(store):
    other = put(store, "F:other", axis=1)
    a, b = put(store, "F:a"), put(store, "F:b")
    link(store, a, other, "informs", 0.7)
    new = merge(store, [a, b])
    entry, = [h for h in store.get_history() if h["field"] == "links"]
    assert json.loads(entry["old_value"]) == [[a, other, "informs", 0.7]]
    assert json.loads(entry["new_value"]) == [[new, other, "informs", 0.7]]
