"""10.46.1: the temporal decay term follows the age of a memory.

DAYS_AGE_SQL had no parentheses, so `exp(-rate * now - then)` sat on the
floor for every row and the term was the same constant for all of them.
"""
import sqlite3

from mnemos.constants import DECAY_FLOOR, TEMPORAL_DECAY_SQL


def _decay(age_days, layer="episodic", tags=""):
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE memories (last_accessed TEXT, created_at TEXT, layer TEXT, tags TEXT)")
    conn.execute(
        "INSERT INTO memories VALUES (NULL, datetime('now','localtime', ?), ?, ?)",
        (f"-{age_days} days", layer, tags),
    )
    return conn.execute(f"SELECT {TEMPORAL_DECAY_SQL} FROM memories m").fetchone()[0]


def test_a_fresh_memory_gets_the_full_boost():
    assert abs(_decay(0) - 1.5) < 0.01


def test_the_boost_halves_at_the_half_life():
    assert abs(_decay(46) - 0.75) < 0.02
    assert abs(_decay(180, layer="semantic") - 0.75) < 0.02


def test_semantic_memories_decay_slower_than_episodic():
    assert _decay(90, layer="semantic") > _decay(90)


def test_an_old_memory_rests_on_the_floor():
    assert abs(_decay(2000) - 1.5 * DECAY_FLOOR) < 1e-9


def test_evergreen_never_decays():
    assert _decay(2000, tags="evergreen") == 1.5
