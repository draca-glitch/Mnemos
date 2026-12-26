"""
SQLite storage backend for Mnemos.

Single-file storage with FTS5 (BM25) and sqlite-vec (vector search) in one
unified database. Atomic transactions, no synchronization between stores.

Performance characteristics (1024-dim vectors (a snapshot from the e5 era; the 384-dim default scans proportionally faster), brute-force):
  - 1K memories:    ~5ms search
  - 5K memories:   ~25ms search
  - 10K memories:  ~45ms search
  - 25K memories:  ~75ms search
  - 50K memories: ~265ms search (cache boundary)
  - 100K memories: ~475ms search

Recommended for personal/small-team deployments up to ~10K memories on SSD,
~5K on HDD. Beyond that, use QdrantStore or PostgresStore.
"""

import bisect
import hashlib
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
import re
import struct
import sys
import time
from typing import Optional

from .base import DryRunRefused, MnemosStore, Memory, SearchResult
from ..constants import (
    DEFAULT_DB_PATH, DEFAULT_NAMESPACE, FASTEMBED_DIMS, FASTEMBED_MODEL,
    BM25_WEIGHTS, RANKING_ORDER_SQL, BM25_CALL, AUDIT_LINK_RELATIONS,
    RETRIEVAL_LOG_QUERY_CHARS,
)


def _serialize_vec(vec):
    """Pack a Python list/tuple of floats into the binary format sqlite-vec expects."""
    return struct.pack(f"{len(vec)}f", *vec)


def _vec_join_col_conn(conn, table):
    """Join/PK column for a vec0 table on this connection: 'id' when the
    schema declares `id INTEGER PRIMARY KEY`, 'rowid' otherwise. Conn-level
    twin of SQLiteStore._get_vec_join_col for callers that only hold a
    connection (consolidation phases, external plumbing)."""
    try:
        conn.execute(f"SELECT id FROM {table} LIMIT 0").fetchone()
        return "id"
    except sqlite3.OperationalError:
        return "rowid"


def _arch_join_col(conn):
    return _vec_join_col_conn(conn, "embed_vec_arch")


def _summarize_quick_check(rows):
    """Reduce PRAGMA quick_check output to (ok, summary). quick_check yields a
    single 'ok' row when clean, or one row per problem when corrupt; report the
    first few plus a count so the extent of corruption isn't hidden."""
    msgs = [r[0] for r in rows] or ["ok"]
    if msgs == ["ok"]:
        return True, "ok"
    shown = "; ".join(msgs[:3])
    if len(msgs) > 3:
        shown += f"; (+{len(msgs) - 3} more)"
    return False, shown


def describe_db_error(e):
    """The text of a database error for a report; a lock says what to do."""
    code = getattr(e, "sqlite_errorcode", None)
    locked = (code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) if code is not None
              else "is locked" in str(e)) if isinstance(e, sqlite3.OperationalError) else False
    if not locked:
        return str(e)
    return ("the database is locked by another process; what was already committed is kept, "
            "the open change was rolled back. Run it again when the other process is done")


@contextmanager
def write_tx(conn):
    """One all-or-nothing write. The write lock is taken first, so what is
    re-read inside cannot change before the commit."""
    if conn.in_transaction:
        raise RuntimeError("the connection already has an open transaction")
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


@contextmanager
def _own_or_joined_tx(conn, commit=True):
    """commit=False joins the caller's transaction and leaves its outcome to
    the caller. commit=True ends it here, whether this opened it or not.

    A bare write belongs in this or in write_tx: Python opens a transaction
    before an INSERT, UPDATE or DELETE and leaves it open when the
    statement fails, on a lock for example."""
    if not commit:
        yield conn
        return
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def new_op_id():
    return datetime.now().strftime("%Y%m%d%H%M%S-") + secrets.token_hex(4)


def record_history_conn(conn, op_id, operation, namespace, memory_id, changes):
    """Write one memory_history row per changed field ({field: (old, new)})
    inside the caller's transaction."""
    rows = [(op_id, operation, namespace, memory_id, field, old, new)
            for field, (old, new) in changes.items() if old != new]
    if rows:
        conn.executemany(
            "INSERT INTO memory_history "
            "(op_id, operation, namespace, memory_id, field, old_value, new_value) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", rows)


_TIER_TABLES = {"active": ("embed_vec", "embed_meta"),
                "archived": ("embed_vec_arch", "embed_meta_arch")}


def _drop_tier_embedding_conn(conn, tier, mid, source_key="memory"):
    vec, meta = _TIER_TABLES[tier]
    row = conn.execute(
        f"SELECT id FROM {meta} WHERE source_db = ? AND source_id = ?",
        (source_key, mid)).fetchone()
    if row:
        conn.execute(f"DELETE FROM {vec} WHERE {_vec_join_col_conn(conn, vec)} = ?", (row[0],))
        conn.execute(f"DELETE FROM {meta} WHERE id = ?", (row[0],))


def _put_tier_embedding_conn(conn, tier, mid, blob, text_hash, model, source_key="memory"):
    """Insert or replace a packed vector in one tier. Handles both vec0
    schemas (implicit rowid, declared id PK). Never commits."""
    vec, meta = _TIER_TABLES[tier]
    _drop_tier_embedding_conn(conn, tier, mid, source_key)
    if _vec_join_col_conn(conn, vec) == "id":
        rowid = conn.execute(
            f"INSERT INTO {meta} (source_db, source_id, text_hash, model) VALUES (?, ?, ?, ?)",
            (source_key, mid, text_hash, model)).lastrowid
        conn.execute(f"INSERT INTO {vec}(id, embedding) VALUES (?, ?)", (rowid, blob))
    else:
        rowid = conn.execute(f"INSERT INTO {vec}(embedding) VALUES (?)", (blob,)).lastrowid
        conn.execute(
            f"INSERT INTO {meta} (id, source_db, source_id, text_hash, model) VALUES (?, ?, ?, ?, ?)",
            (rowid, source_key, mid, text_hash, model))


def _store_archived_embedding_conn(conn, mid, embedding, text_hash=None,
                                   commit=True, model=None,
                                   source_key="memory"):
    """Insert or replace a memory's embedding in the tier-2 archived index."""
    with _own_or_joined_tx(conn, commit):
        _put_tier_embedding_conn(conn, "archived", mid, _serialize_vec(embedding),
                                 text_hash, model, source_key)


def _move_embedding_conn(conn, mid, source_tier, target_tier, source_key="memory"):
    """Move a vector between the active and the archived index.

    Inside an open transaction this joins it: no commit, no rollback, errors
    propagate, so the caller's unit of work stays all-or-nothing. Otherwise
    the move is its own transaction. Returns False when there is no vector to
    move."""
    vec, meta = _TIER_TABLES[source_tier]
    row = conn.execute(
        f"SELECT id, text_hash, model FROM {meta} WHERE source_db = ? AND source_id = ?",
        (source_key, mid)).fetchone()
    if not row:
        return False
    vrow = conn.execute(
        f"SELECT embedding FROM {vec} WHERE {_vec_join_col_conn(conn, vec)} = ?",
        (row[0],)).fetchone()
    if not vrow or vrow[0] is None:
        return False
    own = not conn.in_transaction
    if own:
        conn.execute("BEGIN IMMEDIATE")
    try:
        _put_tier_embedding_conn(conn, target_tier, mid, vrow[0], row[1], row[2], source_key)
        _drop_tier_embedding_conn(conn, source_tier, mid, source_key)
        if own:
            conn.commit()
    except Exception:
        if own:
            conn.rollback()
        raise
    return True


def move_embedding_to_archive_conn(conn, mid, source_key="memory"):
    """Active index -> archived index. See _move_embedding_conn for the
    transaction rules."""
    return _move_embedding_conn(conn, mid, "active", "archived", source_key)


def move_embedding_to_active_conn(conn, mid, source_key="memory"):
    """Archived index -> active index, for a memory that is restored."""
    return _move_embedding_conn(conn, mid, "archived", "active", source_key)


_SNIPPET_MAX_TOKENS = 64  # FTS5's own limit for snippet()


_SNIPPET_MAX_TEXT = 20_000
_HIGHLIGHT_MAX_CHARS = 100_000


def _parse_highlight(text, opening, closing):
    """(plain text, [(start, end) of each match]) in one pass. The markers are
    random per call, so markers in stored text are plain text here."""
    plain, marks, at, pos = [], [], 0, 0
    while (a := text.find(opening, at)) >= 0:
        b = text.find(closing, a)
        if b < 0:
            break
        before, match = text[at:a], text[a + len(opening):b]
        plain += (before, match)
        pos += len(before)
        marks.append((pos, pos + len(match)))
        pos += len(match)
        at = b + len(closing)
    plain.append(text[at:].replace(opening, ""))
    return "".join(plain), marks


def _render_highlight(body, marks, start, end):
    out, at = [], start
    for a, b in marks:
        if a >= start and b <= end:
            out += [body[at:a], "⟪", body[a:b], "⟫"]
            at = b
    out.append(body[at:end])
    return "".join(out)


def _cut_highlighted(body, marks, chars):
    """The window of about `chars` characters that holds the most matches, cut
    at whitespace, with the matches ⟪marked⟫. Markers are not counted."""
    if len(body) <= chars:
        return _render_highlight(body, marks, 0, len(body))
    lead = chars // 8
    starts, ends = [a for a, _ in marks], [b for _, b in marks]
    start, best = 0, -1
    for first, _ in marks:
        lo = max(0, min(first - lead, len(body) - chars))
        inside = bisect.bisect_right(ends, lo + chars) - bisect.bisect_left(starts, lo)
        if inside > best:
            start, best = lo, inside
    end = start + chars
    anchor = next((m for m in marks if m[0] >= start), None)
    if start:
        space = re.compile(r"\s").search(body, start, anchor[0] if anchor else end)
        start = space.end() if space else start
    if end < len(body):
        space = max(body.rfind(" ", start, end), body.rfind("\n", start, end))
        end = space if space > (anchor[1] if anchor else start) else end
    return (("… " if start else "") + _render_highlight(body, marks, start, end)
            + (" …" if end < len(body) else ""))


_LOG_KEY_SQL = ("CASE WHEN query GLOB '*[[]sha256:????????????????]' "
                "THEN substr(query, -25) ELSE query END")


def _log_query(query):
    """(text, key) of a query in retrieval_log. Short queries are both, as
    they are. A long one is cut and ends in the key, a digest of all of it."""
    if len(query) <= RETRIEVAL_LOG_QUERY_CHARS:
        return query, query
    digest = hashlib.sha256(query.encode("utf-8", "replace")).hexdigest()[:16]
    key = f"[sha256:{digest}]"
    return f"{query[:RETRIEVAL_LOG_QUERY_CHARS]} … {key}", key


def _log_match(query):
    """SQL condition and arguments for the retrieval_log rows of a query. Rows
    written before 10.47.0 hold a long query whole."""
    _text, key = _log_query(query)
    if key == query:
        return "query = ?", (query,)
    return f"(query = ? OR substr(query, -{len(key)}) = ?)", (query, key)


def _create_private(path):
    """Create a new database file 0600 before SQLite opens it; SQLite gives
    its -wal and -shm files the mode of the main file."""
    if path == ":memory:" or path.startswith("file:") or os.path.exists(path):
        return
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
    except FileExistsError:
        pass


_META_BACKFILL = ("text_hash", "model", "embedded_at")


def _ensure_vec_db(path, dims=FASTEMBED_DIMS):
    """Open a SQLite connection with the sqlite-vec extension loaded."""
    import sqlite_vec
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _create_private(path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA busy_timeout=5000")
    # The server, the CLI and the Nyx run are separate processes on one file;
    # readers must not block the writer. A no-op on a file already in WAL.
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        pass
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS embed_vec USING vec0(embedding float[{dims}])")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS store_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT DEFAULT (datetime('now', 'localtime'))
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS embed_meta (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_db TEXT NOT NULL,
            source_id INTEGER NOT NULL,
            text_hash TEXT,
            model TEXT,
            embedded_at TEXT DEFAULT (datetime('now', 'localtime')),
            UNIQUE(source_db, source_id)
        )
    """)
    # Tier-2 recall index (v10.7.0): a SEPARATE vector index for archived
    # memories. Keeping archived vectors out of embed_vec is deliberate, the
    # primary KNN over-fetches k=limit*3 and post-filters status, so mixing
    # archived (the bulk of the corpus) into embed_vec would crowd out active
    # hits before the filter runs. A separate index lets primary search stay
    # active-only with zero regression while expand_merged can vector-search
    # the archived originals directly instead of only reaching them by lineage.
    # Declared-PK schema (v10.24.0) to match what _get_vec_join_col already
    # handles on the active side; pre-existing implicit-rowid arch tables
    # keep working through _arch_join_col detection, mirroring the active
    # table's both-schemas-in-the-wild policy.
    conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS embed_vec_arch USING vec0(id INTEGER PRIMARY KEY, embedding float[{dims}])")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS embed_meta_arch (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_db TEXT NOT NULL,
            source_id INTEGER NOT NULL,
            text_hash TEXT,
            model TEXT,
            embedded_at TEXT DEFAULT (datetime('now', 'localtime')),
            UNIQUE(source_db, source_id)
        )
    """)
    # Back-compat column backfill, same treatment the memories table gets in
    # init_schema. CREATE TABLE IF NOT EXISTS is a no-op on a pre-v10.6
    # embed_meta (no text_hash/model), while _store_embedding writes
    # text_hash unconditionally, so without this every store/update on an
    # older DB throws "no such column". ALTER ADD COLUMN cannot carry a
    # non-constant default, hence nullable embedded_at here.
    for table in ("embed_meta", "embed_meta_arch"):
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col in _META_BACKFILL:
            if col not in existing:
                try:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT")
                except Exception:
                    pass
    return conn


def _tables(conn):
    """Names of the tables, without those SQLite and the virtual tables keep
    for themselves."""
    tables = {r[0]: r[1] or "" for r in conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table'")}
    virtual = {n for n, sql in tables.items() if sql.upper().startswith("CREATE VIRTUAL")}
    own = tuple(f"{n}_" for n in virtual) + ("sqlite_",)
    return {n for n in tables if n in virtual or not n.startswith(own)}


class SQLiteStore(MnemosStore):
    """SQLite + FTS5 + sqlite-vec storage backend."""

    SOURCE_KEY = "memory"
    supports_maintenance = True

    def __init__(self, db_path: Optional[str] = None, namespace: str = DEFAULT_NAMESPACE):
        super().__init__(namespace=namespace)
        self.db_path = db_path or DEFAULT_DB_PATH
        self._conn: Optional[sqlite3.Connection] = None
        # Lazy-resolved join column for embed_vec. sqlite-vec vec0 virtual
        # tables expose either `rowid` (when only `embedding` column is
        # declared) or `id` (when declared as `id INTEGER PRIMARY KEY`).
        # Both schemas exist in the wild; we detect at first use and cache.
        self._vec_join_col: Optional[str] = None
        # Set once per store, on first connection: what this store's existing
        # vectors were actually built with.
        self._embed_adopted = False
        self._embed_adoption: dict = {}
        self._reranker_adoption = None
        self._dry_run = False

    def for_namespace(self, namespace: str) -> "SQLiteStore":
        return SQLiteStore(db_path=self.db_path, namespace=namespace)

    # --- Connection management ---

    def _get_conn(self):
        if self._conn is not None:
            try:
                self._conn.execute("SELECT 1")
                return self._conn
            except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                self._conn = None
        if self._dry_run and self.db_path != ":memory:":
            return self._open_unmigrated()
        self._conn = _ensure_vec_db(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA synchronous=NORMAL")
        # Wait out cross-process write contention instead of raising SQLITE_BUSY.
        # The MCP server, the (now prod-default) CLI, and the Nyx consolidation
        # run are separate processes against one DB; WAL handles reader/writer
        # but write-vs-write still needs a timeout or one side's write throws.
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA cache_size=-200000")  # 200MB page cache
        try:
            self.init_schema()
        except BaseException:
            # A kept connection would be handed out next time without the schema.
            self.close()
            raise
        self._adopt_embed_config(self._conn)
        return self._conn

    @contextmanager
    def dry_run(self):
        """Nothing inside this block changes the store. SQLite refuses every
        write, and a store that is not open yet is read as it is: opening it
        the normal way would migrate it. Raises DryRunRefused when its schema
        is too old to read."""
        if self._dry_run:
            yield
            return
        self._dry_run = True
        before = self._conn
        try:
            conn = self._get_conn()
            conn.execute("PRAGMA query_only=ON")
            yield
        finally:
            self._dry_run = False
            if self._conn is before or self.db_path == ":memory:":
                if self._conn is not None:
                    self._conn.execute("PRAGMA query_only=OFF")
            else:
                # Not kept: the next command needs a migrated connection.
                self.close()

    def _connect_unmigrated(self):
        import sqlite_vec
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
        except BaseException:
            conn.close()
            raise
        return conn

    def _open_unmigrated(self):
        if not os.path.exists(self.db_path):
            raise DryRunRefused(f"dry run refused: there is no store at {self.db_path}, "
                                "and a dry run does not create one")
        leftover_wal = os.path.exists(os.path.realpath(self.db_path) + "-wal")
        conn = self._connect_unmigrated()
        try:
            if leftover_wal and hasattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE"):
                # Python 3.12. Closing would write the WAL into the main file.
                conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
            conn.execute("PRAGMA query_only=ON")
            missing, _ = self._schema_gaps(conn)
            if missing:
                raise DryRunRefused(
                    f"dry run refused: {self.db_path} has an older schema and lacks "
                    f"{', '.join(missing)}. Nothing was changed. Any normal command, for example "
                    "`mnemos stats`, migrates the store when it opens it (copy the file first if "
                    "you want to keep it as it is); then repeat the dry run", missing)
        except BaseException:
            conn.close()
            raise
        conn.row_factory = sqlite3.Row
        self._conn = conn
        self._adopt_embed_config(conn)
        return conn

    def _schema_gaps(self, conn):
        """What opening the store normally would change, as (missing,
        outdated). Without the missing tables and columns it cannot be read;
        indexes and triggers do not hinder reading."""
        named = lambda c: {(r[0], r[1]) for r in c.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('index', 'trigger') "
            "AND sql IS NOT NULL")}
        ref = SQLiteStore(db_path=":memory:")
        ref._conn = _ensure_vec_db(":memory:")
        try:
            ref.init_schema()
            tables, objects = _tables(ref._conn), named(ref._conn)
        finally:
            ref.close()
        have = _tables(conn)
        missing = [f"table {name}" for name in sorted(tables - have)]
        added = {"memories": [col for col, _ in self._MEMORIES_BACKFILL],
                 "embed_meta": _META_BACKFILL, "embed_meta_arch": _META_BACKFILL,
                 "retrieval_log": ["namespace"]}
        for table, cols in added.items():
            if table in have:
                present = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                missing += [f"column {table}.{col}" for col in cols if col not in present]
        outdated = [f"{kind} {name}" for kind, name in sorted(objects - named(conn))]
        if self._unguarded_update_trigger(conn):
            outdated.append("trigger memories_au")
        outdated += [f"legacy trigger {name}" for name in self._legacy_fts_triggers(conn)]
        return missing, outdated

    @staticmethod
    def _unguarded_update_trigger(conn):
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='memories_au'"
        ).fetchone()
        return bool(row) and "WHEN" not in row[0].upper().split("BEGIN")[0]

    def _adopt_embed_config(self, conn):
        """Pin the embedder to whatever this store's vectors were built with.

        A default is a decision about NEW stores. A populated store already
        answered the question, and its answer is the only one under which its
        vectors mean anything: mixing 768-dim bge vectors into a 1024-wide
        e5 index is rejected on insert, and mixing normalized with
        un-normalized vectors of the same width is worse because nothing
        rejects it. So an upgrade that moves the default must not move a
        populated store with it.

        Explicitly exported env vars still win; they are an instruction, and
        doctor reports the resulting provenance split so it is not silent.
        """
        if self._embed_adopted:
            return
        self._embed_adopted = True
        try:
            row = conn.execute(
                "SELECT model, COUNT(*) c FROM embed_meta WHERE source_db = ? "
                "AND model IS NOT NULL GROUP BY model ORDER BY c DESC LIMIT 1",
                (self.SOURCE_KEY,),
            ).fetchone()
            from ..embed import adopt_store_config
            model_id = row["model"] if row else None
            dims = self.get_vec_dims()
            if not model_id and not dims:
                return
            # NULL provenance (pre-v10.6 rows) still pins DIMS from the index
            # width, so a default flip cannot leave new inserts rejected
            # against an old-geometry index. Doctor reports the ambiguity.
            self._embed_adoption = adopt_store_config(model_id, dims)
            # Store-declared reranker (v10.35.0): a multilingual store gets
            # to say it needs a multilingual reranker, instead of correctness
            # depending on an env var reaching every launch context. Same
            # drift trap the namespace docs warn about and the embedder
            # solved by self-description. Explicit env still wins.
            try:
                from .. import constants as _consts
                declared = self.get_store_setting("reranker_model")
                if declared and not _consts.RERANKER_EXPLICIT \
                        and declared != _consts.RERANKER_MODEL:
                    self._reranker_adoption = (_consts.RERANKER_MODEL, declared)
                    _consts.RERANKER_MODEL = declared
            except Exception:
                pass
        except Exception:
            # A store too broken to report its own provenance is doctor's
            # problem, not a reason to refuse to open it.
            self._embed_adoption = {}

    def raw_connection(self):
        return self._get_conn()

    def abandon_transaction(self):
        if self._conn is not None and self._conn.in_transaction:
            self._conn.rollback()

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def get_vec_dims(self) -> Optional[int]:
        """Width the embed_vec table was declared with, or None if absent.

        Read from the stored DDL rather than a probe insert: vec0 exposes no
        introspection pragma, and the declared width is what every insert is
        validated against.
        """
        import re
        conn = self._get_conn()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'embed_vec'").fetchone()
        if not row or not row["sql"]:
            return None
        m = re.search(r"float\[(\d+)\]", row["sql"])
        return int(m.group(1)) if m else None

    def get_arch_vec_dims(self):
        """Declared width of embed_vec_arch, or None if absent."""
        import re
        conn = self._get_conn()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'embed_vec_arch'").fetchone()
        if not row or not row["sql"]:
            return None
        m = re.search(r"float\[(\d+)\]", row["sql"])
        return int(m.group(1)) if m else None

    def reset_arch_vec_index(self, dims: int):
        """Drop and recreate the tier-2 archived index at `dims`.

        Mirrors reset_vec_index for the archived side: reuses the stored DDL
        with only the width substituted, and clears embed_meta_arch so the
        backfill re-embeds every archived memory instead of skipping rows
        whose stale meta says they are already covered.
        """
        import re
        conn = self._get_conn()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'embed_vec_arch'").fetchone()
        if row and row["sql"]:
            ddl = re.sub(r"float\[\d+\]", f"float[{dims}]", row["sql"])
        else:
            ddl = ("CREATE VIRTUAL TABLE embed_vec_arch USING vec0("
                   f"id INTEGER PRIMARY KEY, embedding float[{dims}])")
        with _own_or_joined_tx(conn):
            conn.execute("DROP TABLE IF EXISTS embed_vec_arch")
            conn.execute(ddl)
            conn.execute("DELETE FROM embed_meta_arch")

    def reset_vec_index(self, dims: int):
        """Drop and recreate embed_vec at `dims`, clearing active vector meta.

        The old DDL is reused with only the width substituted, so a store whose
        vec0 table declares an explicit `id INTEGER PRIMARY KEY` keeps that
        shape and _get_vec_join_col stays correct across the rebuild. Archived
        vectors (embed_vec_arch) are untouched; they carry their own index and
        their own re-index command.

        Caller is responsible for re-embedding: this leaves the store with zero
        active vectors, which degrades search to FTS until it is refilled.
        """
        import re
        conn = self._get_conn()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'embed_vec'").fetchone()
        if row and row["sql"]:
            ddl = re.sub(r"float\[\d+\]", f"float[{dims}]", row["sql"])
        else:
            ddl = ("CREATE VIRTUAL TABLE embed_vec USING vec0("
                   f"embedding float[{dims}])")
        with _own_or_joined_tx(conn):
            conn.execute("DROP TABLE IF EXISTS embed_vec")
            conn.execute(ddl)
            conn.execute("DELETE FROM embed_meta WHERE source_db = 'memory'")
        self._vec_join_col = None

    def backup(self, dest_path: str) -> str:
        """Write a WAL-safe, consistent standalone snapshot of the DB.

        Uses VACUUM INTO, which captures the full committed state (including
        rows still resident in an un-checkpointed WAL) into a single
        defragmented file that needs no -wal/-shm sidecar to read. Safe while
        the DB is live. A raw file copy of a WAL-mode .db is NOT safe: it can
        omit WAL-resident rows and, when restored next to a stale -wal/-shm,
        replays mismatched frames and corrupts the btree (the failure mode that
        took out prod on 2026-06-27). Always use this instead of `cp`.

        Atomic: writes to a temp sibling then os.replace()s it into place, so a
        failed VACUUM (disk full, I/O error) never destroys an existing prior
        backup at dest_path. Resolves dest to an absolute path and creates the
        parent dir if missing. Returns the absolute path written.
        """
        return self._snapshot(self._get_conn(), dest_path)

    @staticmethod
    def _snapshot(conn, dest_path):
        dest_path = os.path.abspath(dest_path)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        conn.commit()  # VACUUM requires no open transaction
        tmp = dest_path + ".tmp"
        if os.path.exists(tmp):
            os.remove(tmp)  # VACUUM INTO refuses to write a non-empty file
        _create_private(tmp)
        try:
            conn.execute("VACUUM INTO ?", (tmp,))
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise  # dest_path was never touched, prior backup survives
        os.replace(tmp, dest_path)  # atomic on the same filesystem
        return dest_path

    # --- Schema ---

    _MEMORIES_BACKFILL = [
        ("namespace",         "TEXT NOT NULL DEFAULT 'default'"),
        ("type",              "TEXT DEFAULT 'fact'"),
        ("nyx_processed",     "TEXT DEFAULT NULL"),
        ("subcategory",       "TEXT DEFAULT NULL"),
        ("valid_from",        "TEXT DEFAULT NULL"),
        ("valid_until",       "TEXT DEFAULT NULL"),
        ("layer",             "TEXT DEFAULT 'semantic'"),
        ("consolidation_lock", "INTEGER DEFAULT 0"),
        ("verified",          "INTEGER DEFAULT 0"),
        ("last_confirmed",    "TEXT DEFAULT NULL"),
        ("last_accessed",     "TEXT DEFAULT NULL"),
        # v10.47.0: what importance was before reads raised it, NULL
        # when no read did. Access decay never goes below it.
        ("base_importance",   "INTEGER DEFAULT NULL"),
        ("updated_at",        "TEXT DEFAULT (datetime('now', 'localtime'))"),
    ]

    def init_schema(self):
        conn = self._conn
        if conn is None:
            return
        # Main memories table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace TEXT NOT NULL DEFAULT 'default',
                project TEXT NOT NULL,
                content TEXT NOT NULL,
                tags TEXT DEFAULT '',
                importance INTEGER DEFAULT 5,
                status TEXT DEFAULT 'active',
                type TEXT DEFAULT 'fact',
                layer TEXT DEFAULT 'semantic',
                verified INTEGER DEFAULT 0,
                consolidation_lock INTEGER DEFAULT 0,
                subcategory TEXT DEFAULT NULL,
                valid_from TEXT DEFAULT NULL,
                valid_until TEXT DEFAULT NULL,
                access_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                updated_at TEXT DEFAULT (datetime('now', 'localtime')),
                last_accessed TEXT DEFAULT NULL,
                last_confirmed TEXT DEFAULT NULL,
                nyx_processed TEXT DEFAULT NULL,
                base_importance INTEGER DEFAULT NULL
            )
        """)
        # Pre-v10 DBs may predate columns that v10.x adds (notably namespace
        # and nyx_processed). CREATE TABLE IF NOT EXISTS is idempotent but
        # doesn't ALTER an existing schema, so we explicitly patch missing
        # columns before any CREATE INDEX that might reference them. Without
        # this, pointing Mnemos at an older DB threw "no such column:
        # namespace" at the first index create - a cryptic first-run failure
        # that's now a silent migration.
        existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
        for col, coldef in self._MEMORIES_BACKFILL:
            if col not in existing_cols:
                try:
                    conn.execute(f"ALTER TABLE memories ADD COLUMN {col} {coldef}")
                except Exception as e:
                    if describe_db_error(e) != str(e):
                        raise
                    # ALTER ADD COLUMN can fail on exotic cases (e.g. a
                    # NOT NULL DEFAULT on a table with a trigger); log
                    # and press on - the index below will throw with a
                    # clearer error if the column truly didn't land.
                    pass
        # Indexes (only created after the backfill pass above so older DBs
        # don't trip on a missing column reference)
        for idx_sql in [
            "CREATE INDEX IF NOT EXISTS idx_mem_namespace ON memories(namespace)",
            "CREATE INDEX IF NOT EXISTS idx_mem_project ON memories(project)",
            "CREATE INDEX IF NOT EXISTS idx_mem_subcategory ON memories(subcategory)",
            "CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(status)",
            "CREATE INDEX IF NOT EXISTS idx_mem_type ON memories(type)",
            "CREATE INDEX IF NOT EXISTS idx_mem_importance ON memories(importance)",
            "CREATE INDEX IF NOT EXISTS idx_mem_created ON memories(created_at)",
            "CREATE INDEX IF NOT EXISTS idx_mem_last_accessed ON memories(last_accessed)",
            "CREATE INDEX IF NOT EXISTS idx_mem_valid_until ON memories(valid_until)",
        ]:
            conn.execute(idx_sql)
        # FTS5
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content, project, tags,
                content=memories,
                content_rowid=id,
                tokenize='porter unicode61 remove_diacritics 2'
            )
        """)
        # FTS triggers
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, content, project, tags)
                VALUES (new.id, new.content, new.project, new.tags);
            END
        """)
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, project, tags)
                VALUES('delete', old.id, old.content, old.project, old.tags);
            END
        """)
        # Guarded UPDATE trigger: without the WHEN clause every UPDATE fully
        # re-tokenized the row into FTS, and get_memory bumps access_count on
        # every read, i.e. a full FTS reindex per read. Upgrade in place when
        # an existing DB still carries the unguarded trigger (CREATE TRIGGER
        # IF NOT EXISTS would silently keep it).
        if self._unguarded_update_trigger(conn):
            conn.execute("DROP TRIGGER memories_au")
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories
            WHEN new.content IS NOT old.content
              OR new.project IS NOT old.project
              OR new.tags IS NOT old.tags
            BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, content, project, tags)
                VALUES('delete', old.id, old.content, old.project, old.tags);
                INSERT INTO memories_fts(rowid, content, project, tags)
                VALUES (new.id, new.content, new.project, new.tags);
            END
        """)
        self._drop_legacy_fts_triggers(conn)
        # Memory links (relationships)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                target_id INTEGER NOT NULL,
                relation_type TEXT DEFAULT 'related',
                strength REAL DEFAULT 0.5,
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                UNIQUE(source_id, target_id, relation_type)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_links_source ON memory_links(source_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_links_target ON memory_links(target_id)")
        # Nyx insights (consolidation history)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS nyx_insights (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                source_ids TEXT NOT NULL,
                insight_type TEXT DEFAULT 'merge',
                consolidation_type TEXT DEFAULT 'aggregation',
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_nyx_memory ON nyx_insights(memory_id)")
        # Consolidation audit log (always-on). Every Nyx-cycle run emits one
        # row here via store.log_consolidation_run() - health checks,
        # "last run" lookups, and post-hoc debugging all read this table.
        # Schema aligned with Epsilon's v8 layout so a shared DB works.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS consolidation_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at TEXT DEFAULT (datetime('now', 'localtime')),
                clusters_found INTEGER DEFAULT 0,
                clusters_merged INTEGER DEFAULT 0,
                memories_archived INTEGER DEFAULT 0,
                memories_created INTEGER DEFAULT 0,
                access_decayed INTEGER DEFAULT 0,
                importance_demoted INTEGER DEFAULT 0,
                details TEXT DEFAULT '',
                phase_details TEXT DEFAULT '{}'
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_consolidation_run_at ON consolidation_log(run_at)")
        # Nyx-cycle persistent state between runs (last-run markers, etc.)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS nyx_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        # Retrieval log (opt-in; populated when MNEMOS_RETRIEVAL_LOG=1). Schema
        # matches the Epsilon custom-server layout so the same table serves
        # both deployments if a DB is shared during migration.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS retrieval_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                retrieved_at TEXT DEFAULT (datetime('now', 'localtime')),
                useful INTEGER DEFAULT NULL,
                session_id TEXT DEFAULT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_memory ON retrieval_log(memory_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_useful ON retrieval_log(useful)")
        # v10.45.0: rows carry the namespace of the search. Older rows get the
        # namespace of the memory they returned, which is the same thing:
        # every search is scoped to one namespace.
        rl_cols = {r[1] for r in conn.execute("PRAGMA table_info(retrieval_log)").fetchall()}
        if "namespace" not in rl_cols:
            # Together: a column without its backfill would never be filled.
            with write_tx(conn):
                if "namespace" not in {r[1] for r in conn.execute(
                        "PRAGMA table_info(retrieval_log)").fetchall()}:
                    conn.execute("ALTER TABLE retrieval_log ADD COLUMN namespace TEXT DEFAULT NULL")
                    conn.execute(
                        "UPDATE retrieval_log SET namespace = "
                        "(SELECT m.namespace FROM memories m WHERE m.id = retrieval_log.memory_id) "
                        "WHERE namespace IS NULL")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retrieval_retrieved_at ON retrieval_log(retrieved_at)")
        # Previous values of every field a tool call or a bulk rewrite
        # changed, keyed by operation, so one operation can be undone.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                op_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                namespace TEXT NOT NULL,
                memory_id INTEGER NOT NULL,
                field TEXT NOT NULL,
                old_value,
                new_value,
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_op ON memory_history(namespace, op_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_history_memory ON memory_history(memory_id)")
        # Tool-usage log (opt-in; populated when MNEMOS_TOOL_USAGE_LOG=1).
        # Only tool name + timestamp - no content, no query text, no IDs.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tool_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_name TEXT NOT NULL,
                called_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tool_usage_called_at ON tool_usage(called_at)")
        conn.commit()

    # --- CRUD ---

    _LEGACY_FTS_TRIGGERS = ("mem_ai", "mem_ad", "mem_au")

    def _legacy_fts_triggers(self, conn):
        ph = ",".join("?" for _ in self._LEGACY_FTS_TRIGGERS)
        return [r[0] for r in conn.execute(
            f"SELECT name FROM sqlite_master WHERE type = 'trigger' AND name IN ({ph})",
            self._LEGACY_FTS_TRIGGERS).fetchall()]

    def _drop_legacy_fts_triggers(self, conn):
        """Remove the FTS triggers of the pre-Mnemos server and repair the index.

        Next to memories_ai/ad/au they index every write twice, and each
        delete then takes tokens out of the index that belong to other rows.
        Drop first, rebuild second: a rebuild while both sets exist counts
        every row twice."""
        if not self._legacy_fts_triggers(conn):
            return
        if conn.in_transaction:
            conn.commit()
        try:
            conn.execute("BEGIN IMMEDIATE")
            legacy = self._legacy_fts_triggers(conn)
            for name in legacy:
                conn.execute(f"DROP TRIGGER {name}")
            if legacy:
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
            conn.commit()
        except sqlite3.Error as e:
            if conn.in_transaction:
                conn.rollback()
            print(f"Mnemos: could not remove the legacy FTS triggers ({e}); "
                  "run `mnemos doctor`", file=sys.stderr)

    def _fts_problem(self, conn):
        """None when the FTS index matches the memories table, else why not.
        rank=1 makes FTS5 compare the index with the content table; a row
        count cannot differ, it is read from the content table itself. Raises
        when the check could not run (database locked or read-only)."""
        # Written as an INSERT, but it changes nothing: allowed in a dry run.
        conn.execute("PRAGMA query_only=OFF")
        try:
            conn.execute(
                "INSERT INTO memories_fts(memories_fts, rank) VALUES('integrity-check', 1)")
            return None
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError as e:
            return str(e)
        finally:
            if conn.in_transaction:
                conn.rollback()
            if self._dry_run:
                conn.execute("PRAGMA query_only=ON")

    def store_memory(self, memory: Memory, embedding: Optional[list] = None,
                     text_hash: Optional[str] = None) -> int:
        # Content and vector commit together: a crash between the two used to
        # leave a keyword-findable but vector-invisible memory (FTS triggers
        # are transactional with the INSERT, the vector write was not).
        # BEGIN IMMEDIATE takes the write lock up front so the read-then-write
        # inside _store_embedding cannot race a concurrent embedder of the
        # same id into an IntegrityError.
        conn = self._get_conn()
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        try:
            cur = conn.execute(
                """INSERT INTO memories
                   (namespace, project, content, tags, importance, type, layer,
                    verified, subcategory, valid_from, valid_until, consolidation_lock)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    memory.namespace or self.namespace,
                    memory.project, memory.content, memory.tags,
                    memory.importance, memory.type, memory.layer,
                    memory.verified, memory.subcategory,
                    memory.valid_from, memory.valid_until,
                    memory.consolidation_lock,
                ),
            )
            mid = cur.lastrowid
            if embedding is not None:
                self._store_embedding(mid, embedding, text_hash=text_hash,
                                      commit=False)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return mid

    def _get_vec_join_col(self) -> str:
        """Detect which column embed_vec uses for the PK/join.

        Returns 'id' for schemas declared as `vec0(id INTEGER PRIMARY KEY,
        embedding float[N])` or 'rowid' for `vec0(embedding float[N])`.
        Cached after first resolution per connection.
        """
        if self._vec_join_col is not None:
            return self._vec_join_col
        conn = self._get_conn()
        try:
            conn.execute("SELECT id FROM embed_vec LIMIT 0").fetchone()
            self._vec_join_col = "id"
        except sqlite3.OperationalError:
            self._vec_join_col = "rowid"
        return self._vec_join_col

    def _store_embedding(self, mid: int, embedding: list,
                         text_hash: Optional[str] = None,
                         commit: bool = True):
        """Insert or replace the embedding for a memory.

        Handles both embed_vec schemas (implicit rowid vs explicit id)
        so the same code works against fresh Mnemos-created DBs and
        against DBs created by other tooling that declares an explicit
        `id INTEGER PRIMARY KEY` column on the vec0 virtual table.

        text_hash records the canonical embed-text's hash so staleness
        (content updated, re-embed failed, old vector retained) is
        detectable later; without it a stale vector is indistinguishable
        from a fresh one.

        commit=False joins the caller's transaction instead of committing
        here, so content and vector land atomically.
        """
        from ..embed import embed_model_id
        with _own_or_joined_tx(self._get_conn(), commit) as conn:
            _put_tier_embedding_conn(conn, "active", mid, _serialize_vec(embedding),
                                     text_hash, embed_model_id(), self.SOURCE_KEY)

    def get_memory(self, mid: int, increment_access: bool = True) -> Optional[Memory]:
        conn = self._get_conn()
        if increment_access:
            with _own_or_joined_tx(conn):
                conn.execute(
                    "UPDATE memories SET access_count = access_count + 1, "
                    "last_accessed = datetime('now', 'localtime') "
                    "WHERE id = ? AND namespace = ?",
                    (mid, self.namespace),
                )
        row = conn.execute(
            "SELECT * FROM memories WHERE id = ? AND namespace = ?",
            (mid, self.namespace),
        ).fetchone()
        if not row:
            return None
        return self._row_to_memory(row)

    # Whitelist of column names that update_memory will write to. Anything
    # else passed in `fields` is silently dropped, prevents arbitrary
    # column injection from a misbehaving caller.
    _UPDATABLE_COLUMNS = frozenset({
        "project", "content", "tags", "importance", "status",
        "type", "layer", "verified", "consolidation_lock",
        "subcategory", "valid_from", "valid_until",
        "last_confirmed", "last_accessed", "access_count",
    })

    supports_history = True

    def update_memory(self, mid: int, fields: dict, embedding: Optional[list] = None,
                      text_hash: Optional[str] = None, history=None) -> bool:
        """history=(op_id, operation) records the previous value of every
        changed field in memory_history, in the same transaction."""
        conn = self._get_conn()
        # Filter to known columns so an unexpected key cannot inject SQL
        safe_fields = {k: v for k, v in (fields or {}).items() if k in self._UPDATABLE_COLUMNS}
        if not safe_fields and embedding is None:
            return False
        # Single transaction for content + vector: a crash between them used
        # to leave the new content searchable via FTS with the OLD vector and
        # text_hash still attached.
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        try:
            current = conn.execute(
                "SELECT * FROM memories WHERE id = ? AND namespace = ?",
                (mid, self.namespace),
            ).fetchone()
            if not current:
                conn.rollback()
                return False
            if history and safe_fields:
                self._record_history(conn, history[0], history[1], current, safe_fields)
            rowcount = 0
            if safe_fields:
                set_clause = self._set_clause(safe_fields)
                params = list(safe_fields.values()) + [mid, self.namespace]
                cur = conn.execute(
                    f"UPDATE memories SET {set_clause}, updated_at = datetime('now', 'localtime') WHERE id = ? AND namespace = ?",
                    params,
                )
                rowcount = cur.rowcount
            else:
                # Embedding-only update, verify the row exists so we don't lie about success
                row = conn.execute("SELECT 1 FROM memories WHERE id = ?", (mid,)).fetchone()
                if row is None:
                    conn.rollback()
                    return False
                rowcount = 1
            self._sync_vector_tier(conn, current, safe_fields, embedding, text_hash)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return rowcount > 0

    @staticmethod
    def _set_clause(fields):
        clause = ", ".join(f"{k} = ?" for k in fields)
        if "importance" in fields and "base_importance" not in fields:
            clause += ", base_importance = NULL"
        return clause

    def raise_importance(self, mid: int, importance: int) -> bool:
        """Access-driven bump. Remembers the importance the memory had before
        reads raised it, so decay can go back to that and no further."""
        with _own_or_joined_tx(self._get_conn()) as conn:
            cur = conn.execute(
                "UPDATE memories SET base_importance = COALESCE(base_importance, importance), "
                "importance = ?, updated_at = datetime('now', 'localtime') "
                "WHERE id = ? AND namespace = ? AND importance < ?",
                (importance, mid, self.namespace, importance))
        return cur.rowcount > 0

    def _sync_vector_tier(self, conn, current, fields, embedding, text_hash):
        """Keep the vector in the index that matches the row's status, inside
        the caller's transaction."""
        mid = current["id"]
        status = fields.get("status", current["status"])
        if embedding is not None:
            if status == "archived":
                self._store_archived_embedding(mid, embedding, text_hash=text_hash,
                                               commit=False)
                _drop_tier_embedding_conn(conn, "active", mid, self.SOURCE_KEY)
            else:
                self._store_embedding(mid, embedding, text_hash=text_hash, commit=False)
                _drop_tier_embedding_conn(conn, "archived", mid, self.SOURCE_KEY)
        elif status != current["status"] and self.vector_ready_for(mid, status):
            move = (move_embedding_to_archive_conn if status == "archived"
                    else move_embedding_to_active_conn)
            move(conn, mid, source_key=self.SOURCE_KEY)

    def vector_ready_for(self, mid: int, status: str) -> bool:
        """True when a change to `status` can keep the existing vector: it is
        already in that tier, or in the other one at the same width. False
        means the caller should re-embed."""
        conn = self._get_conn()
        target, source = (("archived", "active") if status == "archived"
                          else ("active", "archived"))
        for tier in (target, source):
            _, meta = _TIER_TABLES[tier]
            if conn.execute(f"SELECT 1 FROM {meta} WHERE source_db = ? AND source_id = ?",
                            (self.SOURCE_KEY, mid)).fetchone():
                return tier == target or self.get_vec_dims() == self.get_arch_vec_dims()
        return False

    def _record_history(self, conn, op_id, operation, current, fields):
        record_history_conn(conn, op_id, operation, self.namespace, current["id"],
                            {k: (current[k], v) for k, v in fields.items()})

    def apply_memory_changes(self, changes, op_id, operation, links=None) -> int:
        """Write several memories in ONE transaction, history first.

        `links` ({memory_id: (remove, add)}, each a list of [source_id,
        target_id, relation, strength]) changes links in the same transaction
        and records under the memory the ones that did change; a link to a
        memory that is gone is not put back.

        Each change is a dict: id, fields, optional embedding/text_hash, and
        optional `expect` (field -> value the row must still hold). A missing
        row or a failed expectation rolls back every change and raises
        ValueError. Returns the number of rows written.
        """
        conn = self._get_conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            written = 0
            for change in changes:
                mid = change["id"]
                fields = {k: v for k, v in change["fields"].items()
                          if k in self._UPDATABLE_COLUMNS or k == "base_importance"}
                current = conn.execute(
                    "SELECT * FROM memories WHERE id = ? AND namespace = ?",
                    (mid, self.namespace),
                ).fetchone()
                if not current:
                    raise ValueError(f"memory #{mid} no longer exists in this namespace")
                for k, v in (change.get("expect") or {}).items():
                    if current[k] != v:
                        raise ValueError(f"memory #{mid} changed since it was read ({k})")
                self._record_history(conn, op_id, operation, current, fields)
                set_clause = self._set_clause(fields)
                conn.execute(
                    f"UPDATE memories SET {set_clause}, updated_at = datetime('now', 'localtime') "
                    "WHERE id = ? AND namespace = ?",
                    list(fields.values()) + [mid, self.namespace],
                )
                self._sync_vector_tier(conn, current, fields, change.get("embedding"),
                                       change.get("text_hash"))
                written += 1
            for mid, (remove, add) in (links or {}).items():
                remove = [link for link in remove if conn.execute(
                    "DELETE FROM memory_links WHERE source_id = ? AND target_id = ? "
                    "AND relation_type = ?", link[:3]).rowcount]
                add = [link for link in add if conn.execute(
                    "INSERT OR IGNORE INTO memory_links "
                    "(source_id, target_id, relation_type, strength) "
                    "SELECT ?, ?, ?, ? WHERE "
                    "(SELECT COUNT(*) FROM memories WHERE id IN (?, ?) AND namespace = ?) = 2",
                    (*link, link[0], link[1], self.namespace)).rowcount]
                record_history_conn(conn, op_id, operation, self.namespace, mid,
                                    {"links": (json.dumps(remove), json.dumps(add))})
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        return written

    def get_history(self, op_id=None, memory_id=None, limit=200) -> list:
        conn = self._get_conn()
        where, params = "namespace = ?", [self.namespace]
        if op_id is not None:
            where += " AND op_id = ?"
            params.append(op_id)
        if memory_id is not None:
            where += " AND memory_id = ?"
            params.append(int(memory_id))
        rows = conn.execute(
            f"SELECT id, op_id, operation, memory_id, field, old_value, new_value, created_at "
            f"FROM memory_history WHERE {where} ORDER BY id DESC LIMIT ?",
            params + [int(limit)],
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, mid: int, hard: bool = False) -> bool:
        """Archive a memory, or with hard=True remove its row, vectors, links,
        memory_history and retrieval_log. A hard delete cannot be undone."""
        conn = self._get_conn()
        if hard:
            with _own_or_joined_tx(conn):
                join_col = self._get_vec_join_col()
                # Remove embedding first
                existing = conn.execute(
                    "SELECT id FROM embed_meta WHERE source_db = ? AND source_id = ?",
                    (self.SOURCE_KEY, mid),
                ).fetchone()
                if existing:
                    conn.execute(
                        f"DELETE FROM embed_vec WHERE {join_col} = ?",
                        (existing["id"],),
                    )
                    conn.execute(
                        "DELETE FROM embed_meta WHERE source_db = ? AND source_id = ?",
                        (self.SOURCE_KEY, mid),
                    )
                # Tier-2 rows too: hard delete used to stop at the active index,
                # leaving arch meta/vec rows behind forever (3 orphans found in
                # prod by the 2026-07-07 audit).
                arch = conn.execute(
                    "SELECT id FROM embed_meta_arch WHERE source_db = ? AND source_id = ?",
                    (self.SOURCE_KEY, mid),
                ).fetchone()
                if arch:
                    arch_col = _arch_join_col(conn)
                    conn.execute(
                        f"DELETE FROM embed_vec_arch WHERE {arch_col} = ?",
                        (arch["id"],),
                    )
                    conn.execute(
                        "DELETE FROM embed_meta_arch WHERE source_db = ? AND source_id = ?",
                        (self.SOURCE_KEY, mid),
                    )
                # Links referencing a hard-deleted memory would otherwise persist
                # as phantom rows forever (nothing else ever prunes by absence).
                conn.execute(
                    "DELETE FROM memory_links WHERE source_id = ? OR target_id = ?",
                    (mid, mid),
                )
                # Both keep text of the memory, or of searches that found it.
                conn.execute("DELETE FROM memory_history WHERE memory_id = ?", (mid,))
                conn.execute("DELETE FROM retrieval_log WHERE memory_id = ?", (mid,))
                cur = conn.execute(
                    "DELETE FROM memories WHERE id = ? AND namespace = ?",
                    (mid, self.namespace),
                )
                if cur.rowcount == 0:
                    conn.rollback()
                    return False
        else:
            with _own_or_joined_tx(conn):
                cur = conn.execute(
                    "UPDATE memories SET status = 'archived', updated_at = datetime('now', 'localtime') "
                    "WHERE id = ? AND namespace = ?",
                    (mid, self.namespace),
                )
                if cur.rowcount == 0:
                    conn.rollback()
                    return False
            # Move the vector into the tier-2 index so the archived memory
            # stays reachable by expand_merged. Never blocks the archive
            # itself; reindex-archived is the catch-up for failures here.
            try:
                self.move_embedding_to_archive(mid)
            except Exception:
                pass
        return True

    # --- Search ---

    def search_fts(self, query, namespace=None, project=None, subcategory=None,
                   layer=None, type_filter=None, status="active", valid_only=True,
                   limit=50, and_mode=True):
        from ..query import clean_fts_query
        conn = self._get_conn()
        ns = namespace or self.namespace

        for fts_mode in (("AND", "OR") if and_mode else ("OR",)):
            fts_query = clean_fts_query(query, mode=fts_mode)
            if not fts_query:
                continue
            where = " AND m.namespace = ?"
            params = [fts_query, ns]
            if status != "all":
                where += " AND m.status = ?"
                params.append(status)
            if project:
                where += " AND m.project = ?"
                params.append(project)
            if subcategory:
                where += " AND m.subcategory = ?"
                params.append(subcategory)
            if layer:
                where += " AND m.layer = ?"
                params.append(layer)
            if type_filter:
                where += " AND m.type = ?"
                params.append(type_filter)
            if valid_only:
                where += (" AND (m.valid_until IS NULL OR m.valid_until > date('now', 'localtime'))"
                          " AND (m.valid_from IS NULL OR m.valid_from <= date('now', 'localtime'))")
            params.append(limit)

            try:
                rows = conn.execute(f"""
                    SELECT m.id
                    FROM memories_fts fts
                    JOIN memories m ON m.id = fts.rowid
                    WHERE memories_fts MATCH ?{where}
                    {RANKING_ORDER_SQL}
                    LIMIT ?
                """, params).fetchall()
                if rows:
                    return [r["id"] for r in rows]
            except sqlite3.OperationalError:
                continue
        return []

    def search_vec(self, embedding, namespace=None, project=None, subcategory=None,
                   layer=None, type_filter=None, status="active", valid_only=True,
                   limit=50):
        """KNN by distance. Archiving moves a vector into the archived index,
        so any status but "active" reads both indexes."""
        def knn(archived):
            return self._search_vec_filtered(
                embedding, namespace=namespace, project=project,
                subcategory=subcategory, layer=layer, type_filter=type_filter,
                status=status, valid_only=valid_only, limit=limit, archived=archived)

        if status == "active":
            return knn(False)
        best = dict(knn(False))
        # An archived index of another width needs `reindex-archived --rebuild`,
        # which doctor reports; the active hits are still valid.
        if self.get_arch_vec_dims() == len(embedding):
            for mid, distance in knn(True):
                best[mid] = min(distance, best.get(mid, distance))
        return sorted(best.items(), key=lambda hit: (hit[1], hit[0]))[:limit]

    def _search_vec_filtered(self, embedding, namespace=None, project=None,
                             subcategory=None, layer=None, type_filter=None,
                             status="active", valid_only=True, limit=50,
                             archived=False):
        """Select eligible vector IDs before KNN, in both active and archived indexes.

        Filtering a fixed global candidate pool afterwards loses valid hits
        whenever nearer vectors belong to another namespace/project. vec0's
        primary-key IN subquery restricts the KNN candidate set itself.
        """
        if limit <= 0:
            return []
        conn = self._get_conn()
        vec_table = "embed_vec_arch" if archived else "embed_vec"
        meta_table = "embed_meta_arch" if archived else "embed_meta"
        join_col = _arch_join_col(conn) if archived else self._get_vec_join_col()
        clauses = ["em.source_db = ?", "m.namespace = ?"]
        params = [self.SOURCE_KEY, namespace or self.namespace]
        for column, value in (("project", project), ("subcategory", subcategory),
                              ("layer", layer), ("type", type_filter)):
            if value:
                clauses.append(f"m.{column} = ?")
                params.append(value)
        if status != "all":
            clauses.append("m.status = ?")
            params.append(status)
        if valid_only:
            today = datetime.now().date().isoformat()
            clauses.extend([
                "(m.valid_until IS NULL OR m.valid_until > ?)",
                "(m.valid_from IS NULL OR m.valid_from <= ?)",
            ])
            params += [today, today]
        rows = conn.execute(
            f"""SELECT em.source_id, ev.distance
                FROM {vec_table} ev
                JOIN {meta_table} em ON em.id = ev.{join_col}
                WHERE ev.embedding MATCH ? AND k = ?
                  AND ev.{join_col} IN (
                      SELECT em.id FROM {meta_table} em
                      JOIN memories m ON m.id = em.source_id
                      WHERE {" AND ".join(clauses)}
                  )
                ORDER BY ev.distance, em.source_id""",
            [_serialize_vec(embedding), limit] + params,
        ).fetchall()
        return [(r["source_id"], r["distance"]) for r in rows]

    # --- Tier-2 archived index (v10.7.0) ---

    def _store_archived_embedding(self, mid: int, embedding: list,
                                  text_hash: Optional[str] = None,
                                  commit: bool = True,
                                  model: Optional[str] = None):
        """Store/replace a memory's embedding in the tier-2 archived index.

        Mirrors _store_embedding; handles both arch vec schemas (implicit
        rowid on pre-v10.24 stores, declared id PK on new ones). `model`
        resolves at call time rather than import time so the recorded
        provenance tracks the live embedder config.
        """
        from ..embed import embed_model_id
        if model is None:
            model = embed_model_id()
        _store_archived_embedding_conn(self._get_conn(), mid, embedding,
                                       text_hash=text_hash, commit=commit,
                                       model=model, source_key=self.SOURCE_KEY)

    def move_embedding_to_archive(self, mid: int) -> bool:
        """Move a memory's vector from the active index into the archived index.

        Called when a memory is archived: its content now lives in a
        consolidated active memory (or it was soft-deleted), but we keep the
        original's vector for tier-2 recall instead of deleting it. Returns
        False if the memory had no active embedding to move.
        """
        if self.get_memory(mid, increment_access=False) is None:
            return False
        return move_embedding_to_archive_conn(self._get_conn(), mid,
                                              source_key=self.SOURCE_KEY)

    def search_vec_archived(self, embedding, namespace=None, project=None,
                            subcategory=None, layer=None, type_filter=None,
                            valid_only=True, limit=20):
        """KNN over the tier-2 archived index. Always status='archived'.

        Independent of whether an archived memory's consolidated parent ranked
        in primary search, so consolidation that dropped a detail no longer
        makes that detail unrecallable.
        """
        return self._search_vec_filtered(
            embedding, namespace=namespace, project=project,
            subcategory=subcategory, layer=layer, type_filter=type_filter,
            status="archived", valid_only=valid_only, limit=limit, archived=True,
        )

    def archived_embed_count(self) -> int:
        conn = self._get_conn()
        return conn.execute(
            "SELECT COUNT(*) FROM embed_meta_arch WHERE source_db = ?", (self.SOURCE_KEY,)
        ).fetchone()[0]

    def archived_missing_embeddings(self, namespace=None) -> list:
        """Archived memory rows that have no vector in the tier-2 index yet."""
        conn = self._get_conn()
        ns = namespace or self.namespace
        rows = conn.execute(
            """SELECT m.* FROM memories m
               WHERE m.status = 'archived' AND m.namespace = ?
               AND NOT EXISTS (
                   SELECT 1 FROM embed_meta_arch em
                   WHERE em.source_db = ? AND em.source_id = m.id
               )""",
            (ns, self.SOURCE_KEY),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def archived_legacy_hash_rows(self, namespace=None) -> list:
        """Archived memory rows whose tier-2 meta carries a legacy hash.

        Pre-v10.6 plumbing wrote 16-char truncated hashes; those vectors
        also predate the canonical embed-text formula, so reindex-archived
        re-embeds them instead of just re-hashing.
        """
        conn = self._get_conn()
        ns = namespace or self.namespace
        rows = conn.execute(
            """SELECT m.* FROM memories m
               JOIN embed_meta_arch em ON em.source_db = ? AND em.source_id = m.id
               WHERE m.status = 'archived' AND m.namespace = ?
               AND (em.text_hash IS NULL OR length(em.text_hash) < 64)""",
            (self.SOURCE_KEY, ns),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_memories_by_ids(self, ids: list) -> dict:
        if not ids:
            return {}
        conn = self._get_conn()
        ph = ",".join("?" for _ in ids)
        rows = conn.execute(
            f"SELECT * FROM memories WHERE id IN ({ph}) AND namespace = ?",
            list(ids) + [self.namespace],
        ).fetchall()
        return {r["id"]: self._row_to_memory(r) for r in rows}

    def count_active(self, namespace: Optional[str] = None) -> int:
        conn = self._get_conn()
        ns = namespace or self.namespace
        return conn.execute(
            "SELECT COUNT(*) FROM memories WHERE status = 'active' AND namespace = ?", (ns,)
        ).fetchone()[0]

    # --- Links ---

    def store_link(self, source_id, target_id, relation_type, strength=0.5) -> bool:
        endpoints = self.get_memories_by_ids([source_id, target_id])
        if any(mid not in endpoints for mid in (source_id, target_id)):
            return False
        with _own_or_joined_tx(self._get_conn()) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO memory_links (source_id, target_id, relation_type, strength) "
                "VALUES (?, ?, ?, ?)",
                (source_id, target_id, relation_type, strength),
            )
        return True

    def get_links(self, memory_ids, include_audit=False):
        if not memory_ids:
            return {}
        conn = self._get_conn()
        ph = ",".join("?" for _ in memory_ids)
        id_list = list(memory_ids)
        params = id_list + id_list + [self.namespace, self.namespace]
        audit_clause = ""
        if not include_audit:
            audit_ph = ",".join("?" for _ in AUDIT_LINK_RELATIONS)
            audit_clause = f" AND l.relation_type NOT IN ({audit_ph})"
            params += sorted(AUDIT_LINK_RELATIONS)
        rows = conn.execute(
            f"""SELECT l.source_id, l.target_id, l.relation_type, l.strength
                FROM memory_links l
                JOIN memories src ON src.id = l.source_id
                JOIN memories tgt ON tgt.id = l.target_id
                WHERE (l.source_id IN ({ph}) OR l.target_id IN ({ph}))
                  AND src.namespace = ? AND tgt.namespace = ?{audit_clause}
                ORDER BY l.strength DESC""",
            params,
        ).fetchall()
        link_map = {}
        id_set = set(memory_ids)
        for src, tgt, rtype, strength in rows:
            for a, b in [(src, tgt), (tgt, src)]:
                if a in id_set:
                    link_map.setdefault(a, []).append({
                        "linked_id": b,
                        "relation": rtype,
                        "source_id": src,
                        "target_id": tgt,
                        "direction": "outgoing" if a == src else "incoming",
                        "strength": round(strength or 0.5, 2),
                    })
        return link_map

    # --- Consolidation ---

    def store_nyx_insight(self, memory_id, source_ids, insight_type, consolidation_type="aggregation"):
        with _own_or_joined_tx(self._get_conn()) as conn:
            conn.execute(
                "INSERT INTO nyx_insights (memory_id, source_ids, insight_type, consolidation_type) "
                "VALUES (?, ?, ?, ?)",
                (memory_id, ",".join(str(s) for s in source_ids), insight_type, consolidation_type),
            )

    def get_merged_sources(self, memory_id, valid_only=True):
        """Return source memories that were merged into the given memory.

        If `valid_only` is True (default), filters out sources that have been
        explicitly superseded via `valid_until` set to a past date. This
        protects tier-2 recall from surfacing outdated facts that the
        consolidation pipeline marked as no longer current.
        """
        conn = self._get_conn()
        row = conn.execute(
            "SELECT ni.source_ids, ni.consolidation_type FROM nyx_insights ni "
            "JOIN memories m ON m.id = ni.memory_id "
            "WHERE ni.memory_id = ? AND m.namespace = ?",
            (memory_id, self.namespace),
        ).fetchone()
        if not row:
            return []
        source_ids = [int(x) for x in row["source_ids"].split(",")]
        if not source_ids:
            return []
        ph = ",".join("?" for _ in source_ids)
        where_extra = ""
        if valid_only:
            where_extra = (" AND (valid_until IS NULL OR valid_until > date('now', 'localtime'))"
                           " AND (valid_from IS NULL OR valid_from <= date('now', 'localtime'))")
        rows = conn.execute(
            f"SELECT * FROM memories WHERE id IN ({ph}) AND namespace = ?{where_extra} ORDER BY created_at DESC",
            source_ids + [self.namespace],
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    # --- Stats ---

    def stats(self, namespace=None):
        conn = self._get_conn()
        ns = namespace or self.namespace
        active = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE status='active' AND namespace=?", (ns,)
        ).fetchone()[0]
        archived = conn.execute(
            "SELECT COUNT(*) FROM memories WHERE status='archived' AND namespace=?", (ns,)
        ).fetchone()[0]
        by_project = dict(conn.execute(
            "SELECT project, COUNT(*) FROM memories WHERE status='active' AND namespace=? GROUP BY project",
            (ns,),
        ).fetchall())
        return {
            "active": active,
            "archived": archived,
            "total": active + archived,
            "by_project": by_project,
            "namespace": ns,
        }

    # --- Consolidation run logging ---

    def log_consolidation_run(self, clusters_found=0, clusters_merged=0,
                              memories_archived=0, memories_created=0,
                              details="", phase_details="{}",
                              access_decayed=0, importance_demoted=0):
        """Insert one audit row summarizing a Nyx cycle run.

        access_decayed/importance_demoted come from Phase 6 bookkeeping, so
        SQL-only runs (no LLM, no clusters) still record meaningful counts in
        the main columns instead of leaving an all-zero-looking row.

        Failures are non-fatal: the audit log is a best-effort side
        channel, never a hard dependency of cycle correctness. Callers
        can rely on the run itself having completed even if logging
        fails for storage reasons. They are not silent, though: a write
        that never lands reads downstream as "Last run: never" on every
        subsequent cycle, which is indistinguishable from a cron that
        never fired, so the reason goes to stderr.
        """
        try:
            with _own_or_joined_tx(self._get_conn()) as conn:
                conn.execute(
                    "INSERT INTO consolidation_log "
                    "(clusters_found, clusters_merged, memories_archived, "
                    " memories_created, access_decayed, importance_demoted, "
                    " details, phase_details) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (clusters_found, clusters_merged, memories_archived,
                     memories_created, access_decayed, importance_demoted,
                     details, phase_details),
                )
        except Exception as e:
            sys.stderr.write(f"Mnemos: consolidation_log write failed: {e}\n")
            sys.stderr.flush()

    # --- Tool usage logging ---

    def log_tool_usage(self, tool_name):
        """Insert one row recording an MCP tool call.

        Failures swallowed - tool_usage is diagnostics only, never a hard
        dependency of server correctness.
        """
        if not tool_name:
            return
        try:
            with _own_or_joined_tx(self._get_conn()) as conn:
                # called_at is set explicitly rather than relying on the column
                # default: tables created by pre-package deployments declare
                # called_at NOT NULL with no default, and relying on the default
                # there makes every insert fail (and get swallowed) silently.
                conn.execute(
                    "INSERT INTO tool_usage (tool_name, called_at) "
                    "VALUES (?, datetime('now', 'localtime'))",
                    (tool_name,),
                )
        except Exception:
            pass

    # --- Retrieval logging ---

    def log_retrieval(self, query, memory_ids, session_id=None):
        """Insert one row per returned memory for a search event.

        Called from Mnemos.search() when MNEMOS_RETRIEVAL_LOG=1. Failures
        are swallowed: logging is a best-effort side-channel, never a
        hard dependency of search correctness. The caller's search result
        is unaffected by logging outcomes.

        A query over RETRIEVAL_LOG_QUERY_CHARS is stored truncated, and only
        on the first row of its search; the other rows carry its key.
        """
        if not query or not memory_ids:
            return
        text, key = _log_query(query)
        try:
            with _own_or_joined_tx(self._get_conn()) as conn:
                conn.executemany(
                    "INSERT INTO retrieval_log (memory_id, query, session_id, namespace) "
                    "VALUES (?, ?, ?, ?)",
                    [(mid, key if i else text, session_id, self.namespace)
                     for i, mid in enumerate(memory_ids)],
                )
        except Exception:
            pass

    # --- Tag discovery ---

    def list_tags(self, namespace=None, project=None, min_count=1,
                  order_by="count", limit=500):
        """Aggregate unique tags from the tags CSV column via a recursive
        CTE that splits the CSV server-side. Scales better than the
        previous Python-side fetch-all-rows-and-split approach for large
        deployments; at modest sizes (<5K memories) the difference is
        negligible either way.

        Tags are stored as comma-separated strings. The CTE walks each
        row's `tags` column, emits one row per tag, trims whitespace,
        drops empties. GROUP BY counts and MIN(id) picks the smallest-id
        memory per tag as the example anchor.
        """
        conn = self._get_conn()
        ns = namespace or self.namespace
        where = "m.status = 'active' AND m.namespace = ? AND m.tags != ''"
        params: list = [ns]
        if project:
            where += " AND m.project = ?"
            params.append(project)

        order_sql = (
            'ORDER BY LOWER(tag) ASC'
            if order_by == "alpha"
            else 'ORDER BY "count" DESC, LOWER(tag) ASC'
        )

        try:
            rows = conn.execute(
                f"""
                WITH RECURSIVE split(mid, tag, rest) AS (
                    -- Seed: one row per memory, tag empty, rest = full tags CSV
                    -- appended with ',' so the final tag has a comma to split on.
                    SELECT m.id, '', m.tags || ','
                    FROM memories m
                    WHERE {where}

                    UNION ALL

                    -- Recur: carve off the next tag up to the first comma,
                    -- leave the remainder for the next iteration.
                    SELECT mid,
                           substr(rest, 1, instr(rest, ',') - 1),
                           substr(rest, instr(rest, ',') + 1)
                    FROM split
                    WHERE rest != '' AND instr(rest, ',') > 0
                )
                SELECT TRIM(tag)         AS tag,
                       COUNT(*)          AS "count",
                       MIN(mid)          AS example_id
                FROM split
                WHERE TRIM(tag) != ''
                GROUP BY TRIM(tag)
                HAVING COUNT(*) >= ?
                {order_sql}
                LIMIT ?
                """,
                params + [min_count, limit],
            ).fetchall()
        except sqlite3.OperationalError:
            # Recursive CTE depth limit or similar - fall back to Python-side
            # aggregation for safety. SQLite's default recursion limit is
            # high (1000), so this should only trip on pathological tag
            # strings.
            return self._list_tags_python_fallback(
                ns, project, min_count, order_by, limit,
            )
        return [dict(r) for r in rows]

    def _list_tags_python_fallback(self, namespace, project, min_count,
                                   order_by, limit):
        """Python-side fallback path, identical semantics to the CTE query."""
        conn = self._get_conn()
        where = "status = 'active' AND namespace = ? AND tags != ''"
        params = [namespace]
        if project:
            where += " AND project = ?"
            params.append(project)
        rows = conn.execute(
            f"SELECT id, tags FROM memories WHERE {where}", params,
        ).fetchall()
        counts = {}
        examples = {}
        for r in rows:
            for raw in (r["tags"] or "").split(","):
                tag = raw.strip()
                if not tag:
                    continue
                counts[tag] = counts.get(tag, 0) + 1
                if tag not in examples or r["id"] < examples[tag]:
                    examples[tag] = r["id"]
        items = [
            {"tag": t, "cnt": c, "example_id": examples[t]}
            for t, c in counts.items() if c >= min_count
        ]
        if order_by == "alpha":
            items.sort(key=lambda x: x["tag"].lower())
        else:
            items.sort(key=lambda x: (-x["cnt"], x["tag"].lower()))
        # Normalize key naming to match CTE output
        return [
            {"tag": it["tag"], "count": it["cnt"], "example_id": it["example_id"]}
            for it in items[:limit]
        ]

    # --- Snippet extraction (FTS5 snippet() built-in) ---

    def get_snippets(self, ids, query, chars=200):
        """Return FTS5-extracted snippets for memory IDs that match the query.

        Uses SQLite's built-in snippet() function which returns a window
        around the match with configurable token count. Memories that
        don't match the FTS query are absent from the result (caller
        should fall back to content head). snippet() stops at 64 tokens, so a
        larger budget is cut from the highlighted full text instead.
        """
        if not ids:
            return {}
        from ..query import clean_fts_query
        conn = self._get_conn()
        fts_query = clean_fts_query(query, mode="OR")
        if not fts_query:
            return {}
        # snippet() token count is approximate. ~6 chars/token average.
        tokens = max(8, min(_SNIPPET_MAX_TOKENS, chars // 6))
        wide = chars > _SNIPPET_MAX_TOKENS * 6
        opening, closing = (f"\x02{secrets.token_hex(8)}\x03" for _ in range(2))
        if wide:
            extract, args = "highlight(memories_fts, 0, ?, ?)", [opening, closing]
        else:
            # snippet() is quadratic in the number of matches, highlight() is not.
            extract = (f"CASE WHEN length(CAST(m.content AS BLOB)) > {_SNIPPET_MAX_TEXT} "
                       "THEN highlight(memories_fts, 0, ?, ?) "
                       f"ELSE snippet(memories_fts, 0, ?, ?, ' … ', {tokens}) END")
            args = [opening, closing] * 2
        ph = ",".join("?" for _ in ids)
        # A very long text is read from just before its first match.
        cap = _HIGHLIGHT_MAX_CHARS
        try:
            rows = conn.execute(
                f"""WITH hits AS MATERIALIZED (
                        SELECT fts.rowid AS id, {extract} AS h
                        FROM memories_fts fts
                        JOIN memories m ON m.id = fts.rowid
                        WHERE memories_fts MATCH ? AND fts.rowid IN ({ph})
                          AND m.namespace = ?),
                    spans AS (SELECT id, h, length(h) AS total, CASE WHEN length(h) <= ? THEN 1
                              ELSE max(1, instr(h, ?) - ?) END AS start FROM hits)
                    SELECT id, total, start, substr(h, start, ?) AS snip FROM spans""",
                [*args, fts_query, *ids, self.namespace, cap, opening, chars, cap],
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        out = {}
        for r in rows:
            if not r["snip"]:
                continue
            text, more = r["snip"], r["start"] + cap <= r["total"]
            if more:
                text = text[:-len(opening)]  # may end inside a marker
            body, marks = _parse_highlight(text, opening, closing)
            # 64 tokens can be any length when there is no whitespace.
            if wide or len(body) > 2 * chars:
                snip = _cut_highlighted(body, marks, chars)
            else:
                snip = _render_highlight(body, marks, 0, len(body))
            if r["start"] > 1 and not snip.startswith("… "):
                snip = "… " + snip
            if more and not snip.endswith(" …"):
                snip += " …"
            out[r["id"]] = snip
        return out

    # --- Oversized memory remediation (v10.8.0) ---

    def find_oversized_memories(
        self,
        namespace: str,
        min_size: int = 4000,
        max_size: Optional[int] = None,
        include_archived: bool = False,
        limit: Optional[int] = None,
    ) -> list:
        import re as _re
        conn = self._get_conn()
        clause = "length(content) > ?"
        params = [min_size]
        if max_size:
            clause += " AND length(content) <= ?"
            params.append(max_size)
        params.append(namespace)
        status_clause = (
            "status IN ('active','archived')" if include_archived
            else "status='active'"
        )
        rows = conn.execute(
            f"SELECT id FROM memories WHERE {status_clause} "
            f"AND consolidation_lock=0 AND {clause} AND namespace=? "
            f"ORDER BY length(content) DESC",
            params,
        ).fetchall()
        ids = [r["id"] for r in rows]
        # Idempotency: skip memories that already have split children, so a
        # re-run (e.g. with hard=True for the single-line residue) never
        # double-splits the already-atomized backlog.
        done = set()
        for r in conn.execute(
            "SELECT tags FROM memories "
            "WHERE tags LIKE '%split-from:#%' AND namespace=?",
            (namespace,),
        ):
            # findall, not search: a re-split child inherits its parent's
            # split-from:#grandparent, so a single match would mark the
            # grandparent done but never the immediate parent (infinite re-split).
            for gid in _re.findall(r"split-from:#(\d+)", r["tags"] or ""):
                done.add(int(gid))
        ids = [i for i in ids if i not in done]
        if limit:
            ids = ids[:limit]
        return ids

    # --- CML subject dedup ---

    def find_cml_subject_matches(
        self,
        namespace: str,
        project: str,
        pattern: str,
        limit: int = 5,
    ) -> list:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT id, content, project FROM memories "
            "WHERE status='active' AND namespace=? AND project=? "
            "AND content LIKE ? ESCAPE '\\' "
            "AND (valid_until IS NULL OR valid_until > date('now', 'localtime')) "
            "AND (valid_from IS NULL OR valid_from <= date('now', 'localtime')) LIMIT ?",
            (namespace, project, pattern, limit),
        ).fetchall()
        return [
            {"id": r["id"], "content": r["content"], "project": r["project"]}
            for r in rows
        ]

    # --- Retrieval log useful-loop (v10.17.0) ---

    def mark_retrieval_useful(self, memory_id: int) -> None:
        try:
            with _own_or_joined_tx(self._get_conn()) as conn:
                conn.execute(
                    "UPDATE retrieval_log SET useful = 1 "
                    "WHERE memory_id = ? AND useful IS NULL "
                    "AND retrieved_at >= datetime('now', 'localtime', '-24 hours')",
                    (memory_id,),
                )
        except Exception:
            pass

    # --- Retrieval feedback from citations (v10.43.0) ---
    #
    # memory_get after a search was the only usefulness signal, and agents
    # that answer straight from the search snippet never call get: on the
    # Epsilon store 363 of 11 902 logged retrievals carried a verdict after
    # seven months. A Stop hook that scans the reply for the ids it cited
    # closes the loop; these two writers are what it calls.

    @staticmethod
    def _since_or_default(since):
        return since or (datetime.now() - timedelta(hours=24)).strftime(
            "%Y-%m-%d %H:%M:%S")

    def mark_retrievals_cited(self, pairs, since=None):
        if not pairs:
            return 0
        since = self._since_or_default(since)
        with _own_or_joined_tx(self._get_conn()) as conn:
            n = 0
            for query, memory_id in pairs:
                match, args = _log_match(query)
                cur = conn.execute(
                    "UPDATE retrieval_log SET useful = 1 "
                    f"WHERE {match} AND memory_id = ? "
                    "AND (useful IS NULL OR useful = 0) AND retrieved_at >= ?",
                    (*args, int(memory_id), since),
                )
                n += cur.rowcount
        return n

    def mark_retrievals_uncited(self, queries, since=None):
        if not queries:
            return 0
        since = self._since_or_default(since)
        with _own_or_joined_tx(self._get_conn()) as conn:
            n = 0
            for query in set(queries):
                match, args = _log_match(query)
                cur = conn.execute(
                    "UPDATE retrieval_log SET useful = 0 "
                    f"WHERE {match} AND namespace = ? AND useful IS NULL AND retrieved_at >= ?",
                    (*args, self.namespace, since),
                )
                n += cur.rowcount
        return n

    def retrieval_report(self, days=30):
        """One search event = the rows sharing (query, retrieved_at); their
        insertion order is the rank. Recall@k and MRR are computed over
        events with at least one cited row, coverage over all events."""
        since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        conn = self._get_conn()
        rows = conn.execute(
            "WITH ev AS ("
            f"  SELECT {_LOG_KEY_SQL} AS query, retrieved_at, useful, "
            f"         ROW_NUMBER() OVER (PARTITION BY {_LOG_KEY_SQL}, retrieved_at ORDER BY id) AS rnk "
            "  FROM retrieval_log WHERE retrieved_at >= ? AND namespace = ?"
            ") "
            "SELECT COUNT(*) AS n, "
            "       SUM(useful IS NOT NULL) AS judged, "
            "       MIN(CASE WHEN useful = 1 THEN rnk END) AS first_hit "
            "FROM ev GROUP BY query, retrieved_at",
            (since, self.namespace),
        ).fetchall()
        events = len(rows)
        judged = [r for r in rows if r["judged"]]
        hits = [r["first_hit"] for r in rows if r["first_hit"] is not None]
        report = {
            "namespace": self.namespace,
            "days": days,
            "since": since,
            "events": events,
            "judged_events": len(judged),
            "cited_events": len(hits),
            "surfaced_not_cited_events": len(judged) - len(hits),
            "rows": int(sum(r["n"] for r in rows)),
        }
        if hits:
            for k in (1, 3, 5, 10):
                report[f"recall_at_{k}"] = round(sum(1 for h in hits if h <= k) / len(hits), 4)
            report["mrr"] = round(sum(1.0 / h for h in hits) / len(hits), 4)
        return report

    # --- Content-based memory search (used by bulk_rewrite) ---

    def find_memories_by_content(
        self,
        namespace: str,
        project: Optional[str] = None,
        tags: Optional[str] = None,
        contains: Optional[str] = None,
    ) -> list:
        conn = self._get_conn()
        where = "status = 'active' AND namespace = ?"
        params: list = [namespace]
        if project:
            where += " AND project = ?"
            params.append(project)
        if tags:
            # Word-boundary tag match: wrap both the stored tags CSV and the
            # search pattern with commas so the LIKE query only matches the
            # intended tag atom. Previous `LIKE '%foo%'` matched tags like
            # 'unnamed' when user asked for 'name' - substring leak.
            # Bytes, as for the content below; lower() folds ASCII like LIKE.
            where += (" AND instr(CAST(lower(',' || tags || ',') AS BLOB), "
                      "CAST(lower(?) AS BLOB)) > 0")
            params.append(f",{tags},")
        if contains:
            # Compared as bytes: SQLite's LIKE stops at a NUL, which rows
            # written before 10.47.0 may hold.
            where += " AND instr(CAST(content AS BLOB), CAST(? AS BLOB)) > 0"
            params.append(contains)
        rows = conn.execute(
            f"SELECT id, content FROM memories WHERE {where}", params,
        ).fetchall()
        return [{"id": r["id"], "content": r["content"]} for r in rows]

    # --- Briefing ---

    def get_briefing_memories(
        self,
        namespace: str,
        project: Optional[str] = None,
        limit: int = 30,
        valid_only: bool = True,
    ) -> list:
        conn = self._get_conn()
        where = "WHERE m.status = 'active' AND m.namespace = ?"
        params = [namespace]
        if project:
            where += " AND m.project = ?"
            params.append(project)
        if valid_only:
            where += (" AND (m.valid_until IS NULL OR m.valid_until > date('now', 'localtime'))"
                      " AND (m.valid_from IS NULL OR m.valid_from <= date('now', 'localtime'))")
        try:
            rows = conn.execute(
                f"SELECT id, project, content, importance, type "
                f"FROM memories m {where} "
                f"ORDER BY importance DESC, last_accessed DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        except Exception:
            return []
        return [
            {"id": r["id"], "project": r["project"], "content": r["content"],
             "importance": r["importance"], "type": r["type"]}
            for r in rows
        ]

    # --- Digest ---

    def get_digest_memories(
        self,
        namespace: str,
        days: int = 7,
        project: Optional[str] = None,
        limit: int = 100,
    ) -> list:
        conn = self._get_conn()
        where = (
            "WHERE status = 'active' AND namespace = ? "
            "AND julianday('now', 'localtime') - julianday(created_at) <= ?"
        )
        params = [namespace, days]
        if project:
            where += " AND project = ?"
            params.append(project)
        rows = conn.execute(
            f"SELECT id, project, content, created_at, importance "
            f"FROM memories {where} ORDER BY created_at DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Project map ---

    def get_project_map(self, namespace: str) -> list:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT project, subcategory, COUNT(*) as n "
            "FROM memories WHERE status='active' AND namespace=? "
            "GROUP BY project, subcategory ORDER BY project, n DESC",
            (namespace,),
        ).fetchall()
        return [
            {"project": r["project"], "subcategory": r["subcategory"], "n": r["n"]}
            for r in rows
        ]

    # --- Embedding backfill (used by embed_fill) ---

    def namespaces(self) -> list:
        """Every namespace that holds memories, archived ones included."""
        return [r[0] for r in self._get_conn().execute(
            "SELECT DISTINCT namespace FROM memories ORDER BY namespace").fetchall()]

    def get_memory_ids(self, namespace: str, status: str) -> list:
        return [r[0] for r in self._get_conn().execute(
            "SELECT id FROM memories WHERE namespace = ? AND status = ? ORDER BY id",
            (namespace, status)).fetchall()]

    def get_embed_inputs(self, ids: list, status: str) -> dict:
        """{id: fields the embedding text is made of}, whatever the namespace."""
        ph = ",".join("?" for _ in ids)
        return {r["id"]: dict(r) for r in self._get_conn().execute(
            f"SELECT id, project, content, tags, type, layer FROM memories "
            f"WHERE id IN ({ph}) AND status = ? ORDER BY id", [*ids, status]).fetchall()}

    def get_unembedded_memories(
        self,
        namespace: str,
        limit: Optional[int] = None,
    ) -> list:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT m.id, m.project, m.content, m.tags, m.type, m.layer "
            "FROM memories m WHERE m.status='active' AND m.namespace=? "
            "AND NOT EXISTS (SELECT 1 FROM embed_meta em "
            " WHERE em.source_db='memory' AND em.source_id=m.id) "
            "ORDER BY m.id",
            (namespace,),
        ).fetchall()
        if limit:
            rows = rows[:limit]
        return [
            {"id": r["id"], "project": r["project"], "content": r["content"],
             "tags": r["tags"], "type": r["type"], "layer": r["layer"]}
            for r in rows
        ]

    # --- Embedding coverage (used by embed_status) ---

    def get_embed_coverage(self, namespace: str) -> dict:
        from ..embed import text_hash as embed_text_hash, prep_memory_text
        conn = self._get_conn()
        active = conn.execute(
            "SELECT COUNT(*) FROM memories "
            "WHERE status='active' AND namespace=?",
            (namespace,),
        ).fetchone()[0]
        embedded = conn.execute(
            "SELECT COUNT(*) FROM embed_meta em "
            "JOIN memories m ON m.id = em.source_id "
            "WHERE em.source_db = 'memory' AND m.status='active' "
            "AND m.namespace=?",
            (namespace,),
        ).fetchone()[0]
        stale = 0
        unverified = 0
        rows = conn.execute(
            "SELECT m.project, m.content, m.tags, m.type, m.layer, "
            "em.text_hash FROM embed_meta em "
            "JOIN memories m ON m.id = em.source_id "
            "WHERE em.source_db = 'memory' AND m.status='active' "
            "AND m.namespace=?",
            (namespace,),
        ).fetchall()
        for r in rows:
            if not r["text_hash"]:
                unverified += 1
                continue
            current = embed_text_hash(prep_memory_text(
                r["project"], r["content"], r["tags"] or "",
                mem_type=r["type"] or "", layer=r["layer"] or "",
            ))
            stored = r["text_hash"]
            if current != stored and not current.startswith(stored):
                stale += 1
        return {
            "active": active,
            "embedded": embedded,
            "missing": active - embedded,
            "stale": stale,
            "unverified": unverified,
            "coverage": round(embedded / active, 4) if active else 0.0,
        }

    # --- Health check (used by doctor) ---

    def _back_up_before_opening(self, report):
        """Snapshot a store that is not open yet and that opening would
        change. Returns what will change."""
        if self._conn is not None or not os.path.exists(self.db_path):
            return []
        conn = self._connect_unmigrated()
        try:
            missing, outdated = self._schema_gaps(conn)
            if missing or outdated:
                dest = f"{self.db_path}.bak-pre-doctor-migrate-{time.strftime('%Y%m%d-%H%M%S')}"
                report["backup"] = self._snapshot(conn, dest)
        finally:
            conn.close()
        return missing + outdated

    def health_check(self, namespace: str, migrate: bool = False) -> dict:
        report = {
            "namespace": namespace,
            "checks": [],
            "issues": [],
            "migrations_applied": [],
        }

        def stop(issue):
            report["issues"].append(issue)
            report["status"] = "issues_detected"
            return report

        changes = []
        if migrate:
            try:
                changes = self._back_up_before_opening(report)
            except (sqlite3.Error, OSError) as e:
                return stop(f"Backup failed; nothing was migrated: {describe_db_error(e)}")
        try:
            conn = self._get_conn()
        except sqlite3.Error as e:
            if "backup" not in report:
                raise
            return stop(f"Migration failed: {describe_db_error(e)}")
        if changes:
            report["migrations_applied"].append(f"Updated the schema: {', '.join(changes)}")
        elif not migrate:
            outdated = [o for o in self._schema_gaps(conn)[1] if o not in {
                f"legacy trigger {name}" for name in self._LEGACY_FTS_TRIGGERS}]
            if outdated:
                report["issues"].append(
                    f"Schema needs an update: {', '.join(outdated)}. Run `mnemos doctor "
                    "--migrate` to back up the store and apply it")

        # --- Integrity check (FIRST, before any read that assumes a sane btree) ---
        # Catches page/btree corruption, e.g. from an unsafe file copy of a live
        # WAL-mode DB. Without this, doctor reported "healthy" on a malformed DB
        # and the damage only surfaced as a "database disk image is malformed"
        # blow-up at search time. quick_check is much faster than the full
        # integrity_check on a large corpus and still catches this class.
        try:
            ok, summary = _summarize_quick_check(
                conn.execute("PRAGMA quick_check").fetchall()
            )
            if ok:
                report["checks"].append("Integrity check passed (quick_check)")
            else:
                report["issues"].append(f"Integrity check FAILED: {summary}")
        except Exception as e:
            report["issues"].append(f"Integrity check error: {e}")

        # --- Schema drift detection ---
        cols = {r[1] for r in conn.execute(
            "PRAGMA table_info(memories)").fetchall()}
        required = {"id", "project", "content", "type", "layer",
                    "subcategory", "valid_from", "valid_until", "namespace"}
        missing_cols = required - cols
        if missing_cols:
            report["issues"].append(
                f"Missing columns in memories: {sorted(missing_cols)}")
        else:
            report["checks"].append("Schema is up to date (v10)")

        # --- Empty-store detection (v10.23.0) ---
        # "healthy" over 0 active memories is a vacuous green: in practice it
        # means MNEMOS_DB points at the wrong file or MNEMOS_NAMESPACE does
        # not match the data, and every downstream check passes on nothing
        # (2026-07-05: exactly that helped a false all-clear survive). A
        # brand-new store hits this once, which the wording allows for.
        try:
            active = conn.execute(
                "SELECT COUNT(*) FROM memories "
                "WHERE status = 'active' AND namespace = ?",
                (namespace,)).fetchone()[0]
            if active > 0:
                report["checks"].append(
                    f"Store populated: {active} active memories "
                    f"in namespace '{namespace}'")
            else:
                total = conn.execute(
                    "SELECT COUNT(*) FROM memories").fetchone()[0]
                if total == 0:
                    report["issues"].append(
                        "Store is empty: 0 memories in this database. "
                        "Expected only for a brand-new store; otherwise "
                        "MNEMOS_DB is probably pointing at the wrong file")
                else:
                    rows = conn.execute(
                        "SELECT namespace, COUNT(*) AS n FROM memories "
                        "GROUP BY namespace ORDER BY n DESC").fetchall()
                    listing = ", ".join(
                        f"'{r[0]}': {r[1]}" for r in rows)
                    report["issues"].append(
                        f"No active memories in namespace "
                        f"'{namespace}' but the database holds "
                        f"{total} memories ({listing}). Check "
                        "MNEMOS_NAMESPACE if these should be visible here")
        except Exception as e:
            report["issues"].append(f"Empty-store check failed: {e}")

        # --- Missing aux tables ---
        existing_tables = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        expected_aux = {"retrieval_log", "tool_usage",
                        "consolidation_log", "nyx_state"}
        missing_tables = expected_aux - existing_tables
        if missing_tables:
            report["issues"].append(
                f"Missing aux tables: {sorted(missing_tables)}")

        # --- Backup before migrations ---
        if migrate and (missing_cols or missing_tables) and "backup" not in report:
            src = self.db_path
            ts = time.strftime("%Y%m%d-%H%M%S")
            backup = f"{src}.bak-pre-doctor-migrate-{ts}"
            try:
                self.backup(backup)
                report["backup"] = backup
            except Exception as e:
                return stop(f"Backup failed; nothing was migrated: {describe_db_error(e)}")

        # --- Column migration ---
        if migrate and missing_cols:
            try:
                self.init_schema()
                post_cols = {r[1] for r in conn.execute(
                    "PRAGMA table_info(memories)").fetchall()}
                backfilled = sorted(missing_cols & post_cols)
                if backfilled:
                    report["migrations_applied"].append(
                        f"Backfilled columns: {backfilled}")
            except Exception as e:
                self.abandon_transaction()
                report["issues"].append(f"Column migration failed: {describe_db_error(e)}")

        # --- Table migration ---
        if migrate and missing_tables:
            try:
                self.init_schema()
                post_tables = {
                    r[0] for r in conn.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type='table'").fetchall()
                }
                created = sorted(missing_tables & post_tables)
                if created:
                    report["migrations_applied"].append(
                        f"Created aux tables: {created}")
            except Exception as e:
                self.abandon_transaction()
                report["issues"].append(f"Table migration failed: {describe_db_error(e)}")

        # --- FTS sanity ---
        legacy = self._legacy_fts_triggers(conn)
        if legacy:
            report["issues"].append(
                f"Legacy FTS triggers present: {legacy}; every write is indexed twice")
        problem = checked = None
        try:
            problem = self._fts_problem(conn)
            checked = True
        except sqlite3.OperationalError as e:
            report["issues"].append(f"FTS check could not run: {describe_db_error(e)}")
        if problem and migrate:
            try:
                if "backup" not in report:
                    dest = f"{self.db_path}.bak-pre-fts-rebuild-{time.strftime('%Y%m%d-%H%M%S')}"
                    report["backup"] = self.backup(dest) or dest
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
                conn.commit()
                problem = self._fts_problem(conn)
                if not problem:
                    report["migrations_applied"].append("Rebuilt FTS index")
            except Exception as e:
                self.abandon_transaction()
                report["issues"].append(f"FTS rebuild failed: {describe_db_error(e)}")
        if problem:
            report["issues"].append(
                f"FTS index out of sync with the memories table ({problem}); "
                "`mnemos doctor --migrate` rebuilds it")
        elif checked:
            report["checks"].append("FTS index matches the memories table (integrity-check)")

        # --- Re-check issues post-migration ---
        if migrate and report["migrations_applied"]:
            post_cols = {r[1] for r in conn.execute(
                "PRAGMA table_info(memories)").fetchall()}
            post_tables = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table'").fetchall()
            }
            resolved = []
            for issue in report["issues"]:
                if "Missing columns" in issue and not (required - post_cols):
                    continue
                if "Missing aux tables" in issue and \
                        not (expected_aux - post_tables):
                    continue
                resolved.append(issue)
            report["issues"] = resolved

        return report

    # --- Content/vector coherence (v10.19.0) ---

    def get_coherence_mismatches(self, namespace: str) -> dict:
        from ..embed import text_hash as embed_text_hash, prep_memory_text
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT m.id, m.project, m.content, m.tags, m.type, m.layer, "
            "e.text_hash FROM memories m JOIN embed_meta e "
            "ON e.source_db='memory' AND e.source_id = m.id "
            "WHERE m.status='active' AND m.namespace = ?",
            (namespace,),
        ).fetchall()
        mismatched = []
        checkable = 0
        for r in rows:
            if not r["text_hash"]:
                continue
            checkable += 1
            expect = embed_text_hash(prep_memory_text(
                r["project"], r["content"] or "", r["tags"] or "",
                mem_type=r["type"] or "", layer=r["layer"] or ""))
            if expect != r["text_hash"]:
                mismatched.append(r["id"])
        return {"checkable": checkable, "mismatched_ids": mismatched}

    def reembed_mismatched(self, namespace: str, mismatched_ids: list) -> int:
        # Same lazy ..embed import pattern as get_embed_coverage and
        # get_coherence_mismatches: the embed model is heavy, only load it
        # when a repair actually runs.
        from ..embed import embed, prep_memory_text, text_hash
        conn = self._get_conn()
        repaired = 0
        for mid in mismatched_ids:
            r = conn.execute(
                "SELECT project, content, tags, type, layer "
                "FROM memories WHERE id = ? AND namespace = ?",
                (mid, namespace)).fetchone()
            if r is None:
                continue
            text = prep_memory_text(
                r["project"], r["content"] or "", r["tags"] or "",
                mem_type=r["type"] or "", layer=r["layer"] or "")
            vecs = embed([text], prefix="passage")
            if vecs and vecs[0]:
                self._store_embedding(
                    mid, vecs[0], text_hash=text_hash(text))
                repaired += 1
        return repaired

    # --- Vector provenance ---

    def get_store_setting(self, key):
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT value FROM store_settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None
        except Exception:
            return None

    def set_store_setting(self, key, value):
        with _own_or_joined_tx(self._get_conn()) as conn:
            if value is None:
                conn.execute("DELETE FROM store_settings WHERE key = ?", (key,))
            else:
                conn.execute(
                    "INSERT INTO store_settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                    "updated_at = datetime('now', 'localtime')", (key, value))

    def get_arch_provenance_mismatch(self, current_model_id):
        """Count tier-2 vectors whose recorded model differs from current."""
        conn = self._get_conn()
        try:
            return conn.execute(
                "SELECT count(*) FROM embed_meta_arch WHERE model IS NOT NULL "
                "AND model != ?", (current_model_id,)).fetchone()[0]
        except Exception:
            return 0

    def iter_all_contents(self, namespace=None, with_lock=False):
        """(id, content, status) for active AND archived memories.

        Doctor's data-quality scans must see the archived tier too: a
        mojibake-damaged archived memory is still served by tier-2 recall.
        """
        conn = self._get_conn()
        ns = namespace or self.namespace
        cols = "id, content, status" + (
            ", coalesce(consolidation_lock,0) AS lock" if with_lock else "")
        rows = conn.execute(
            f"SELECT {cols} FROM memories WHERE namespace = ? "
            "AND status IN ('active','archived')", (ns,))
        if with_lock:
            return [(r["id"], r["content"], r["status"], bool(r["lock"]))
                    for r in rows]
        return [(r["id"], r["content"], r["status"]) for r in rows]

    def iter_active_contents(self, namespace=None):
        """(id, content) for every active memory; doctor's full-store scans."""
        conn = self._get_conn()
        ns = namespace or self.namespace
        return [(r["id"], r["content"]) for r in conn.execute(
            "SELECT id, content FROM memories WHERE namespace = ? AND status = 'active'",
            (ns,))]

    def sample_contents(self, namespace=None, limit=500):
        """Sample of active memory contents for the language-coverage scan."""
        conn = self._get_conn()
        ns = namespace or self.namespace
        return [r["content"] for r in conn.execute(
            "SELECT content FROM memories WHERE namespace = ? AND status = 'active' "
            "ORDER BY id DESC LIMIT ?", (ns, limit))]

    def get_vector_provenance(self) -> list:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT model, COUNT(*) AS n FROM embed_meta "
            "WHERE source_db = 'memory' GROUP BY model"
        ).fetchall()
        return [{"model": r["model"], "count": r["n"]} for r in rows]

    # --- Archive-side embedding lifecycle (v10.24.0) ---

    def check_archive_lifecycle(self, namespace: str, migrate: bool,
                                report: dict) -> None:
        """Check and optionally migrate archive-side embedding drift.

        Detects: UTC-dialect embed_meta tables, orphan tier-2 rows from
        pre-v10.24 hard deletes, and incomplete tier-2 archive index.
        Mutates `report` in place.
        """
        conn = self._get_conn()
        existing_tables = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        # Timestamp dialect: detected from the table DDL itself, so the
        # check is idempotent and needs no migration marker.
        dialect_tables = []
        for table in ("embed_meta", "embed_meta_arch"):
            if table not in existing_tables:
                continue
            ddl = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
            ).fetchone()
            if ddl and ddl[0] and "localtime" not in ddl[0]:
                dialect_tables.append(table)

        arch_orphans = []
        if "embed_meta_arch" in existing_tables:
            arch_orphans = conn.execute(
                "SELECT e.id, e.source_id FROM embed_meta_arch e "
                "LEFT JOIN memories m ON m.id = e.source_id "
                "WHERE m.id IS NULL"
            ).fetchall()

        # Backup before these migrations too (the early backup only
        # triggers on column/table drift).
        if migrate and (dialect_tables or arch_orphans) \
                and "backup" not in report and hasattr(self, "db_path"):
            import time as _time
            backup = (f"{self.db_path}"
                      f".bak-pre-doctor-migrate-{_time.strftime('%Y%m%d-%H%M%S')}")
            try:
                self.backup(backup)
                report["backup"] = backup
            except Exception as e:
                report["issues"].append(
                    f"Backup failed; skipping archive-lifecycle migrations: {e}")
                dialect_tables, arch_orphans = [], []

        if dialect_tables and migrate:
            with write_tx(conn):
                for table in dialect_tables:
                    conn.execute(f"ALTER TABLE {table} RENAME TO {table}_utc_old")
                    conn.execute(f"""
                        CREATE TABLE {table} (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            source_db TEXT NOT NULL,
                            source_id INTEGER NOT NULL,
                            text_hash TEXT,
                            model TEXT,
                            embedded_at TEXT DEFAULT (datetime('now', 'localtime')),
                            UNIQUE(source_db, source_id)
                        )""")
                    conn.execute(
                        f"INSERT INTO {table} (id, source_db, source_id, text_hash, model, embedded_at) "
                        f"SELECT id, source_db, source_id, text_hash, model, "
                        f"CASE WHEN embedded_at IS NULL THEN NULL "
                        f"ELSE datetime(embedded_at, 'localtime') END "
                        f"FROM {table}_utc_old")
                    conn.execute(f"DROP TABLE {table}_utc_old")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_meta_source "
                             "ON embed_meta(source_db, source_id)")
            report["migrations_applied"].append(
                f"Converted embedded_at to localtime and rebuilt with "
                f"localtime default: {dialect_tables}")
        elif dialect_tables:
            report["issues"].append(
                f"embedded_at stored in UTC dialect in {dialect_tables} "
                "while the memories table uses localtime; timestamps "
                "cross-compare wrong by the UTC offset. Run doctor "
                "--migrate to convert")

        if arch_orphans and migrate:
            arch_col = _arch_join_col(conn)
            with write_tx(conn):
                for row in arch_orphans:
                    conn.execute(
                        f"DELETE FROM embed_vec_arch WHERE {arch_col} = ?",
                        (row[0],))
                    conn.execute(
                        "DELETE FROM embed_meta_arch WHERE id = ?", (row[0],))
            report["migrations_applied"].append(
                f"Removed {len(arch_orphans)} orphan tier-2 embedding rows "
                "(memories hard-deleted before v10.24.0 left them behind)")
        elif arch_orphans:
            report["issues"].append(
                f"{len(arch_orphans)} orphan arch embedding rows whose "
                "memory no longer exists (pre-v10.24 hard-delete leak). "
                "Run doctor --migrate to clean")

        if "embed_meta_arch" in existing_tables:
            gaps = conn.execute(
                "SELECT COUNT(*) FROM memories m "
                "WHERE m.status = 'archived' AND m.namespace = ? "
                "AND NOT EXISTS (SELECT 1 FROM embed_meta_arch em "
                "WHERE em.source_db = 'memory' AND em.source_id = m.id)",
                (namespace,)).fetchone()[0]
            legacy = conn.execute(
                "SELECT COUNT(*) FROM memories m "
                "JOIN embed_meta_arch em ON em.source_db = 'memory' "
                "AND em.source_id = m.id "
                "WHERE m.status = 'archived' AND m.namespace = ? "
                "AND (em.text_hash IS NULL OR length(em.text_hash) < 64)",
                (namespace,)).fetchone()[0]
            if gaps or legacy:
                # Never auto-embedded here, same policy as active-side
                # coverage: embedding cost/time is caller-controlled.
                report["issues"].append(
                    f"Tier-2 archive index incomplete: {gaps} archived "
                    f"memories without a vector, {legacy} with a legacy "
                    "pre-canonical hash. Run `mnemos reindex-archived`")
            else:
                arch_n = conn.execute(
                    "SELECT COUNT(*) FROM embed_meta_arch "
                    "WHERE source_db = 'memory'").fetchone()[0]
                report["checks"].append(
                    f"Tier-2 archive index: complete ({arch_n} vectors)")

    # --- Helpers ---

    @staticmethod
    def _row_to_memory(row) -> Memory:
        return Memory(
            id=row["id"],
            namespace=row["namespace"],
            project=row["project"],
            content=row["content"],
            tags=row["tags"] or "",
            importance=row["importance"],
            status=row["status"],
            type=row["type"] or "fact",
            layer=row["layer"] or "semantic",
            verified=row["verified"] or 0,
            consolidation_lock=row["consolidation_lock"] or 0,
            subcategory=row["subcategory"],
            valid_from=row["valid_from"],
            valid_until=row["valid_until"],
            access_count=row["access_count"] or 0,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_accessed=row["last_accessed"],
            last_confirmed=row["last_confirmed"],
        )
