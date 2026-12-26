"""10.48.0: the CML prefixes Q: (open question) and T: (todo), and "?" for an
unconfirmed detail. Every place that knows the prefixes reads one list."""

import pytest

from mnemos import constants, core as core_mod
from mnemos.cemelify import _needs_cemelify
from mnemos.consolidation import prompts
from mnemos.core import Mnemos, _extract_cml_subject, _series_key
from mnemos.splitter import explode_cml_chain
from mnemos.storage.base import Memory
from mnemos.storage.sqlite_store import SQLiteStore


@pytest.fixture
def m(tmp_path):
    return Mnemos(store=SQLiteStore(db_path=str(tmp_path / "m.db"), namespace="t"),
                  namespace="t", enable_rerank=False,
                  enable_contradiction_detection=False)


def test_one_list_of_prefixes():
    assert constants.CML_TYPE_PREFIXES == ("D:", "C:", "F:", "L:", "P:", "W:", "R:", "Q:", "T:")
    assert core_mod.CML_TYPE_PREFIXES is constants.CML_TYPE_PREFIXES


@pytest.mark.parametrize(("line", "expected"), [
    ("Q: cron runs twice on DST night?", ("Q", "cron")),
    ("T:renew the wildcard cert", ("T", "renew")),
    ("F:api? listens on 8080", ("F", "api")),
    ("F:api listens on 8080", ("F", "api")),
])
def test_subject_of_the_new_prefixes(line, expected):
    assert _extract_cml_subject(line) == expected


def test_a_dated_todo_is_a_series():
    assert _series_key("T: TMG sweep 2026-10-14 queue of 3") == ("T", "tmg sweep", "2026-10-14")
    assert _series_key("Q: backup window 2026-10-14 too short?") == ("Q", "backup window", "2026-10-14")


@pytest.mark.parametrize(("stored", "repeat"), [
    ("T: renew the wildcard cert before March", "T:renew wildcard cert"),
    ("Q:cron runs twice on DST night?", "Q: cron double run on DST?"),
])
def test_dedup_sees_the_new_prefixes(m, monkeypatch, stored, repeat):
    monkeypatch.setattr(core_mod, "fts_dedup", lambda *_: [])
    monkeypatch.setattr(core_mod, "embed", lambda texts, **_: [None] * len(texts))
    monkeypatch.setenv("MNEMOS_DEDUP_CONFIRM", "nli")
    monkeypatch.setattr(core_mod.nli, "is_available", lambda: True)
    asked = []
    monkeypatch.setattr(core_mod.nli, "bidirectional_entailment",
                        lambda _new, old: asked.append(old) or 0.99)
    old = m.store.store_memory(Memory(namespace="t", project="dev", content=stored))
    out = m.store_memory("dev", repeat)
    assert asked == [stored] and out["existing_id"] == old and "cml" in out["methods"]


def test_splitter_starts_a_statement_at_the_new_prefixes():
    blob = "F: disk is 512GB; Q: is swap needed?; T: check the cron; W: no root login"
    assert explode_cml_chain(blob).split("\n") == [
        "F: disk is 512GB", "Q: is swap needed?", "T: check the cron", "W: no root login"]
    # after a mere space the letter is interior content, as for the old prefixes
    assert explode_cml_chain("F: see the FAQ: section T: of the manual") == \
        "F: see the FAQ: section T: of the manual"


@pytest.mark.parametrize("text", ["Q: why does it restart?", "T: rotate the key"])
def test_new_prefixes_are_cml_already(text):
    assert _needs_cemelify(text) is False


def test_the_writer_is_told_about_them():
    from mnemos.mcp_server import _STORE_DESC_CML
    for text in (_STORE_DESC_CML, prompts.MERGE_SYSTEM):
        assert "Q:" in text and "T:" in text and "?" in text
    assert "Q:" in prompts.__doc__ and "T:" in prompts.__doc__
    for prefix in constants.CML_TYPE_PREFIXES:
        assert prefix in prompts.MERGE_SYSTEM_PROSE
