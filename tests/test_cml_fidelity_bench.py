"""Check the CML fidelity caches without calling a model provider."""

import pytest

from benchmarks import cml_fidelity_bench as bench


@pytest.mark.parametrize("prompt_name", ["MERGE_SYSTEM", "CEMELIFY_USER_TEMPLATE"])
def test_cemelify_cache_invalidates_when_prompt_changes(tmp_path, monkeypatch, prompt_name):
    monkeypatch.setattr(bench, "CACHE_DIR", str(tmp_path))
    responses = iter(["F: original response", "F: revised response"])
    monkeypatch.setattr(bench, "llm_chat", lambda *args, **kwargs: next(responses))
    prose = "The local service listens on port 8080."

    assert bench.cemelify(prose) == "F: original response"
    assert bench.cemelify(prose) == "F: original response"

    monkeypatch.setattr(bench, prompt_name, getattr(bench, prompt_name) + "\nRevised instructions.")

    assert bench.cemelify(prose) == "F: revised response"
    assert bench.cemelify(prose) == "F: revised response"


@pytest.mark.parametrize("change", ["model", "prompt"])
def test_match_cache_tracks_judge_configuration(tmp_path, monkeypatch, change):
    monkeypatch.setattr(bench, "CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MNEMOS_LLM_MODEL_MERGE", "fixed-compressor")
    monkeypatch.setenv("MNEMOS_LLM_MODEL", "judge-a")
    responses = iter(["PRESERVED: port 8080", "DROPPED: port 8080"])
    monkeypatch.setattr(bench, "llm_chat", lambda *args, **kwargs: next(responses))
    facts = ["port 8080"]
    compressed = "F: port 8080"

    assert bench.match_facts(facts, compressed) == (facts, [])
    assert bench.match_facts(facts, compressed) == (facts, [])
    if change == "model":
        monkeypatch.setenv("MNEMOS_LLM_MODEL", "judge-b")
    else:
        monkeypatch.setattr(bench, "FACT_MATCH_PROMPT", bench.FACT_MATCH_PROMPT + " Be strict.")
    assert bench.match_facts(facts, compressed) == ([], facts)
    assert bench.match_facts(facts, compressed) == ([], facts)
