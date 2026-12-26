"""10.49.1: T: is one pending action, the fidelity benchmark gives a model
the production output allowance, and Mnemos itself no longer writes the
older symbols."""
import importlib.util
import os
import sqlite3

import pytest

from mnemos.cemelify import CML_CEMELIFY_SYSTEM
from mnemos.constants import CML_LEGACY_SYMBOLS, llm_max_tokens
from mnemos.consolidation.prompts import MERGE_SYSTEM
from mnemos.mcp_server import _STORE_DESC_CML

LEGACY = [s for s in CML_LEGACY_SYMBOLS.split() if s]


def test_merge_prompt_keeps_todo_for_pending_actions():
    assert "T: is one action still waiting to be done" in MERGE_SYSTEM
    assert "steps of a procedure stay F: lines" in MERGE_SYSTEM
    assert "never T:" in MERGE_SYSTEM


def test_store_description_and_cemelify_prompt_say_one_pending_action():
    assert "T:(todo, one pending action)" in _STORE_DESC_CML
    assert "not a step of a procedure" in CML_CEMELIFY_SYSTEM


@pytest.fixture
def bench(tmp_path, monkeypatch):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "benchmarks", "cml_fidelity_bench.py")
    spec = importlib.util.spec_from_file_location("cml_fidelity_bench_1049_1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MNEMOS_LLM_MODEL", "judge-a")
    monkeypatch.delenv("MNEMOS_LLM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("MNEMOS_LLM_MAX_TOKENS_MERGE", raising=False)
    return mod


def _capture(bench, monkeypatch, answer):
    seen = []

    def fake(*a, **k):
        seen.append(k.get("max_tokens"))
        return answer
    monkeypatch.setattr(bench, "llm_chat", fake)
    return seen


def test_benchmark_rewrite_gets_the_production_allowance(bench, monkeypatch):
    seen = _capture(bench, monkeypatch, "F: a fact")
    bench.cemelify("A short memory about a fact.")
    assert seen == [llm_max_tokens("MERGE")]
    assert seen[0] > 512


def test_benchmark_rewrite_allowance_grows_with_a_long_text(bench, monkeypatch):
    seen = _capture(bench, monkeypatch, "F: a fact")
    long_text = "word " * (llm_max_tokens("MERGE") // 2)
    bench.cemelify(long_text)
    assert seen == [len(long_text)]


def test_benchmark_judge_calls_get_the_production_allowance(bench, monkeypatch):
    seen = _capture(bench, monkeypatch, '["one fact"]')
    bench.extract_facts("One fact.")
    bench.match_facts(["one fact"], "F: one fact")
    assert seen and all(n >= llm_max_tokens() for n in seen)


def test_benchmark_allowance_follows_the_environment(bench, monkeypatch):
    monkeypatch.setenv("MNEMOS_LLM_MAX_TOKENS_MERGE", "20000")
    seen = _capture(bench, monkeypatch, "F: a fact")
    bench.cemelify("Another short memory.")
    assert seen == [20000]


def test_bridge_memory_is_written_without_older_symbols(monkeypatch):
    from mnemos.consolidation import phases
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE memories (id INTEGER PRIMARY KEY, namespace TEXT, project TEXT, "
                 "content TEXT, tags TEXT, importance INT, type TEXT, layer TEXT, "
                 "consolidation_lock INT)")
    monkeypatch.setattr(phases, "CML_MODE", "on")
    monkeypatch.setattr(phases, "fastembed_embed", lambda texts: [None])
    phases.store_bridge_insight(conn, 3, 9, "both concern the same supplier", namespace="t")
    content = conn.execute("SELECT content FROM memories").fetchone()[0]
    assert content == "L: Bridge #3<->#9: both concern the same supplier"
    assert not any(s in content for s in LEGACY)


def test_store_warning_text_carries_no_older_symbol():
    import inspect
    from mnemos import core
    src = inspect.getsource(core)
    line = next(ln for ln in src.splitlines() if "relationship flag(s) detected" in ln)
    assert "Warning:" in line
    assert not any(s in line for s in LEGACY)
