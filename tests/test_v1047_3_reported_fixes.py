"""10.47.3: three bugs reported from outside (GitHub #7, #8, #11).

undo with an empty operation id, the CML subject lookup of the dedup, and the
caches of the CML fidelity benchmark. No model is needed: the embedder and the
NLI check are faked, the benchmark's LLM call is replaced.
"""

import importlib.util
import os

import pytest

from mnemos import core as core_mod
from mnemos.core import Mnemos
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore


@pytest.fixture
def m(tmp_path):
    return Mnemos(store=SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t"),
                  namespace="t", enable_rerank=False,
                  enable_contradiction_detection=False)


def _put(m, content, project="dev", **kw):
    return m.store.store_memory(Memory(namespace=m.namespace, project=project,
                                       content=content, **kw))


# --- undo needs an operation id (#11) ----------------------------------------

@pytest.mark.parametrize("op_id", ["", "   ", None, False, 0])
def test_undo_without_an_operation_id_changes_nothing(m, op_id):
    mids = [_put(m, c, importance=5) for c in ("F: first", "F: second")]
    for mid in mids:
        m.update(mid, importance=8, confirmed=False)
    before = m.history()
    assert len({h["op_id"] for h in before}) == 2
    for force in (False, True):
        assert "error" in m.undo(op_id, force=force)
    assert m.history() == before
    assert [m.store.get_memory(i, increment_access=False).importance for i in mids] == [8, 8]


def test_history_of_an_empty_operation_id_is_empty(m):
    mid = _put(m, "F: first", importance=5)
    m.update(mid, importance=8, confirmed=False)
    assert len(m.history()) == 1
    assert m.history(op_id="") == []
    assert m.store.get_history(op_id="") == []


def test_undo_of_a_real_operation_still_works(m):
    mid = _put(m, "F: first", importance=5)
    op = m.update(mid, importance=8, confirmed=False)["op_id"]
    assert "error" not in m.undo(op)
    assert m.store.get_memory(mid, increment_access=False).importance == 5


# --- CML subject lookup (#7) --------------------------------------------------

@pytest.mark.parametrize(("stored", "repeat", "distractor"), [
    ("F: api listens on port 8080", "F:api uses port 8080", None),
    ("F:api listens on port 8080", "F: api uses port 8080", None),
    ("F:my_var is enabled", "F:my_var is on", "F:myXvar is disabled"),
    ("F:rate%cap is 5", "F:rate%cap has value 5", "F:rateLimitcap is 10"),
    ("F:my\\path exists", "F:my\\path is present", "F:mypath is missing"),
])
def test_cml_subject_lookup_is_literal_and_sees_both_spellings(
        m, monkeypatch, stored, repeat, distractor):
    # Only the CML tier may propose a candidate.
    monkeypatch.setattr(core_mod, "fts_dedup", lambda *_: [])
    monkeypatch.setattr(core_mod, "embed", lambda texts, **_: [None] * len(texts))
    monkeypatch.setenv("MNEMOS_DEDUP_CONFIRM", "nli")
    monkeypatch.setattr(core_mod.nli, "is_available", lambda: True)
    asked = []
    monkeypatch.setattr(core_mod.nli, "bidirectional_entailment",
                        lambda _new, old: asked.append(old) or 0.99)
    if distractor:
        _put(m, distractor)
    expected = _put(m, stored)

    out = m.store_memory("dev", repeat)

    assert asked == [stored]
    assert out["existing_id"] == expected
    assert "cml" in out["methods"]


def test_cml_subject_lookup_keeps_its_cap_over_both_spellings(m):
    for i in range(4):
        _put(m, f"F:api note {i}")
        _put(m, f"F: api note {i}")
    assert len(m._cml_subject_matches("F", "api", "dev")) == 5


def test_store_like_pattern_takes_a_backslash_escape(m):
    _put(m, "F:a_b one")
    _put(m, "F:aXb two")
    hit = m.store.find_cml_subject_matches("t", "dev", "F:a\\_b%")
    assert [r["content"] for r in hit] == ["F:a_b one"]
    assert len(m.store.find_cml_subject_matches("t", "dev", "F:a_b%")) == 2


# --- CML fidelity benchmark caches (#8) ---------------------------------------

@pytest.fixture
def bench(tmp_path, monkeypatch):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "benchmarks", "cml_fidelity_bench.py")
    spec = importlib.util.spec_from_file_location("cml_fidelity_bench_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MNEMOS_LLM_MODEL_MERGE", "compressor-a")
    monkeypatch.setenv("MNEMOS_LLM_MODEL", "judge-a")
    return mod


def _answers(bench, monkeypatch, *answers):
    it = iter(answers)
    monkeypatch.setattr(bench, "llm_chat", lambda *a, **k: next(it))


@pytest.mark.parametrize("prompt", ["MERGE_SYSTEM", "CEMELIFY_USER_TEMPLATE"])
def test_cemelify_cache_follows_its_prompts(bench, monkeypatch, prompt):
    _answers(bench, monkeypatch, "F: first", "F: second")
    prose = "The local service listens on port 8080."
    assert bench.cemelify(prose) == "F: first"
    assert bench.cemelify(prose) == "F: first"
    monkeypatch.setattr(bench, prompt, getattr(bench, prompt) + "\nRevised.")
    assert bench.cemelify(prose) == "F: second"
    assert bench.cemelify(prose) == "F: second"


def test_cemelify_cache_follows_the_compressor_model(bench, monkeypatch):
    _answers(bench, monkeypatch, "F: first", "F: second")
    assert bench.cemelify("prose") == "F: first"
    monkeypatch.setenv("MNEMOS_LLM_MODEL_MERGE", "compressor-b")
    assert bench.cemelify("prose") == "F: second"


@pytest.mark.parametrize("change", ["model", "prompt"])
def test_match_cache_follows_the_judge(bench, monkeypatch, change):
    _answers(bench, monkeypatch, "PRESERVED: port 8080", "DROPPED: port 8080")
    facts, compressed = ["port 8080"], "F: port 8080"
    assert bench.match_facts(facts, compressed) == (facts, [])
    assert bench.match_facts(facts, compressed) == (facts, [])
    if change == "model":
        monkeypatch.setenv("MNEMOS_LLM_MODEL", "judge-b")
    else:
        monkeypatch.setattr(bench, "FACT_MATCH_PROMPT", bench.FACT_MATCH_PROMPT + " Be strict.")
    assert bench.match_facts(facts, compressed) == ([], facts)
    assert bench.match_facts(facts, compressed) == ([], facts)


@pytest.mark.parametrize("change", ["model", "prompt"])
def test_fact_cache_follows_the_extractor(bench, monkeypatch, change):
    _answers(bench, monkeypatch, "port 8080", "port 8080\nlocal service")
    assert bench.extract_facts("text") == ["port 8080"]
    assert bench.extract_facts("text") == ["port 8080"]
    if change == "model":
        monkeypatch.setenv("MNEMOS_LLM_MODEL", "judge-b")
    else:
        monkeypatch.setattr(bench, "FACT_EXTRACT_PROMPT", bench.FACT_EXTRACT_PROMPT + " Be strict.")
    assert bench.extract_facts("text") == ["port 8080", "local service"]


def test_match_cache_keeps_facts_apart(bench, monkeypatch):
    # "a||b" as one fact and "a", "b" as two used to share a key.
    _answers(bench, monkeypatch, "PRESERVED: a||b", "PRESERVED: a\nDROPPED: b")
    assert bench.match_facts(["a||b"], "F: x") == (["a||b"], [])
    assert bench.match_facts(["a", "b"], "F: x") == (["a"], ["b"])
