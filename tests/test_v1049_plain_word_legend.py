"""10.49.0: the CML legend teaches plain short words where a symbol costs more
tokens. One legend for the tool description and the merge prompt; stored
memories and the embedder map are untouched."""

import pytest

from mnemos import constants, embed
from mnemos.consolidation import prompts
from mnemos.core import _extract_cml_subject
from mnemos.mcp_server import _STORE_DESC_CML

LEGACY = constants.CML_LEGACY_SYMBOLS.split()


def test_the_legend_teaches_words_not_the_costly_symbols():
    legend = constants.CML_LEGEND
    assert not [s for s in LEGACY if s in legend]
    for word in ("because", "so", "none", "not", "ok", "done", "failed", "rejected",
                 "from", "up", "down", ">=", "<=", "!="):
        assert word in legend
    for sign in ("\u2192", "\u25b3", "@", "~", "?", "\u2026", ";", "#N"):
        assert sign in legend


def test_one_legend_for_the_writer_and_the_merge():
    assert constants.CML_LEGEND in _STORE_DESC_CML
    assert constants.CML_LEGEND in prompts.MERGE_SYSTEM
    # the agent is not shown the older symbols at all
    assert not [s for s in LEGACY if s in _STORE_DESC_CML]
    # the merge meets them in its input and is told to write the word
    assert constants.CML_LEGACY_SYMBOLS in prompts.MERGE_SYSTEM


def test_older_symbols_still_reach_the_models_as_words():
    assert embed.CML_MAP_VERSION == 2
    assert embed.apply_cml_map("disk full \u2235 logs").split() == ["disk", "full", "because", "logs"]
    for sym in ("\u2235", "\u2234", "\u2205", "\u26a0", "\u2713", "\u2717"):
        assert sym in embed.CML_EMBED_MAP


@pytest.mark.parametrize("line", ["F:api\u2235 old form", "F:api because new form", "F:api\u26a0 x", "F:api; x"])
def test_subject_is_the_same_in_both_forms(line):
    assert _extract_cml_subject(line) == ("F", "api")
