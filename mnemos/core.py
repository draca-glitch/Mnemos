"""
Mnemos core: orchestration for store/search/get/update hot-path plus
bulk_rewrite/list_tags maintenance operations.

This module contains the high-level retrieval pipeline:
  - 3-way dedup on store (FTS + CML + vector → cross-encoder rerank)
  - Hybrid search (FTS + vector → RRF merge → optional rerank)
  - Auto-widen on thin results
  - Contradiction detection
  - Dynamic importance bumping

The actual data persistence is delegated to a MnemosStore implementation,
making Mnemos backend-agnostic.
"""

import functools
import hashlib
import inspect
import json
import math
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from contextlib import nullcontext
from datetime import datetime, timedelta
from typing import Optional

from .storage.base import DryRunRefused, MnemosStore, Memory
from .storage.sqlite_store import (
    SQLiteStore, _summarize_quick_check, describe_db_error, new_op_id as _new_op_id)
from .embed import (
    embed, prep_memory_text, sees_whole as embedder_sees_whole, text_hash as embed_text_hash)
from .rerank import rerank, rrf_merge, sees_whole as reranker_sees_whole
from .query import fts_dedup
from . import nli
from .constants import (
    HYBRID_MIN_MEMORIES, IMPORTANCE_THRESHOLDS, VEC_DEDUP_MAX_DISTANCE,
    DEDUP_RERANK_THRESHOLD, CONTRADICTION_VEC_THRESHOLD,
    SERIES_EVOLVES_MAX_DISTANCE,
    CONTRADICTION_RERANK_MIN, CONTRADICTION_RERANK_HIGH,
    DEFAULT_NAMESPACE, DEFAULT_ENABLE_RERANK, DEFAULT_RETRIEVAL_LOG,
    DEFAULT_CONTRADICT_MODE, DEDUP_CONFIRM_DEFAULT,
    NLI_CONTRA_THRESHOLD, NLI_DEDUP_THRESHOLD, NLI_DEDUP_MAX_CANDIDATES,
    VALID_TYPES, VALID_LAYERS, VALID_STATUSES, CML_MODE, self_namespace,
    SELF_VIEWS_MAX, BULK_REWRITE_MAX_AFFECTED, BULK_REWRITE_TOKEN_TTL,
    BULK_REWRITE_TIMEOUT, BULK_REWRITE_MAX_REPLACEMENT, BULK_REWRITE_MAX_OUTPUT,
    BULK_REWRITE_MAX_PATTERN, BULK_REWRITE_MAX_REGEX,
    SEARCH_LIMIT_MAX, SEARCH_QUERY_MAX_CHARS, _env_int, SNIPPET_CHARS_MIN, SNIPPET_CHARS_MAX,
)


CML_TYPE_PREFIXES = ("D:", "C:", "F:", "L:", "P:", "W:", "R:")


_REGEX_CHILD = r"""
import json, re, sys
try:
    import resource
    limit = int(sys.argv[1])
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
except (ImportError, AttributeError, ValueError, OSError):
    pass  # no such limit on this platform
req = json.load(sys.stdin)
try:
    rx = re.compile(req["pattern"])
    repl, max_rows, room = req["replacement"], req["max_rows"], req["max_output"]
    refs = repl.count("\\")
    nul = chr(0)
    matched, changes = [], []
    over = None
    for mid, content in req["rows"]:
        content = content or ""
        if not rx.search(content):
            continue
        matched.append(mid)
        if over:
            continue
        # What rx.sub() does, piece by piece, so the size is known before it
        # is allocated.
        parts, at, size = [], 0, len(content)
        for m in rx.finditer(content):
            longest = max(m.end(i) - m.start(i) for i in range(rx.groups + 1))
            if size + len(repl) + refs * longest > room:
                over = "output"
                break
            piece = m.expand(repl).replace(nul, "")
            size += len(piece)
            parts += (content[at:m.start()], piece)
            at = m.end()
        if over:
            continue
        new = "".join(parts) + content[at:]
        if new != content:
            new = new.replace(nul, "")
            room -= len(new)
            changes.append([mid, new])
            if len(changes) > max_rows:
                over = "rows"
    json.dump({"matched": matched, "changes": [] if over else changes, "over": over}, sys.stdout)
except MemoryError:
    parts = changes = None
    json.dump({"error": "regex scan needs too much memory; narrow the pattern or the filters"},
              sys.stdout)
except Exception as e:
    json.dump({"error": "invalid regex: %s" % e}, sys.stdout)
"""


# Address space of the child on top of what its input needs.
_REGEX_CHILD_MEMORY = 512 * 1024 * 1024


def _regex_rewrite(pattern, replacement, rows, timeout,
                   max_rows=BULK_REWRITE_MAX_AFFECTED, max_output=BULK_REWRITE_MAX_OUTPUT):
    """Run a caller-supplied regex over rows in a child process.

    Python's re has no timeout and a signal-based bound only works on the
    main thread, while the shared HTTP server dispatches on worker threads.
    A child process can be killed from any thread. Returns
    {"matched": [ids], "changes": [[id, new_content]], "over": None} or
    {"error": ...}; `over` is "rows" or "output" when a limit was hit, and
    then no text is returned;
    raises TimeoutError when the scan exceeds `timeout` seconds."""
    payload = json.dumps({"pattern": pattern, "replacement": replacement,
                          "max_rows": max_rows, "max_output": max_output,
                          "rows": [[r["id"], r["content"]] for r in rows]})
    memory = _REGEX_CHILD_MEMORY + 16 * len(payload)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _REGEX_CHILD, str(memory)],
            input=payload.encode("ascii"), capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError("regex scan timed out") from None
    try:
        return json.loads(proc.stdout)
    except ValueError:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
        return {"error": "regex scan failed: " + (tail[0] if tail else f"exit {proc.returncode}")}


_ISO_VALUE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$")


def _check_iso(value, field):
    """None/"" -> None; an ISO date or date-time -> a date; else ValueError.

    Validity is compared day by day, so a time part cannot be honoured.
    valid_until with a time becomes the next day: the memory stays visible
    through the day named instead of vanishing at its start."""
    if value is None or value == "":
        return None
    if isinstance(value, str) and _ISO_VALUE_RE.match(value.strip()):
        try:
            moment = datetime.fromisoformat(value.strip())
            if field == "valid_until" and moment.time() != datetime.min.time():
                if moment.date() < datetime.max.date():
                    moment += timedelta(days=1)
            return moment.date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD) or null, got {value!r}")


def _valid_today(valid_from, valid_until, today):
    """Same rule as the valid_only search filter."""
    return ((valid_until is None or valid_until > today)
            and (valid_from is None or valid_from <= today))


def protection_reason(mem):
    """Why no automatic verdict may expire or archive this memory, or None.

    Shared by the dated-series evolution at store time and the Nyx phase 4
    judge. `mem` is a Memory or a row dict."""
    get = mem.get if isinstance(mem, dict) else lambda k, d=None: getattr(mem, k, d)
    if get("verified"):
        return "verified"
    if (5 if get("importance") is None else get("importance")) >= 9:
        return "importance>=9"
    if get("consolidation_lock"):
        return "consolidation-locked"
    if "evergreen" in (get("tags") or "").lower():
        return "evergreen"
    return None


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _corruption_hint(exc):
    """If exc looks like SQLite on-disk corruption, return an actionable hint,
    else None. Turns a raw 'database disk image is malformed' into guidance."""
    msg = str(exc).lower()
    if "malformed" in msg or "disk image" in msg or "not a database" in msg:
        return ("the database may be corrupted; run `mnemos doctor` to check "
                "and restore the latest `mnemos backup` snapshot if needed")
    return None


def _extract_cml_subject(content):
    """Extract subject from CML-formatted content (D:foo, F:bar, etc.)"""
    first_line = content.strip().split("\n")[0]
    for prefix in CML_TYPE_PREFIXES:
        if first_line.startswith(prefix):
            rest = first_line[len(prefix):].strip()
            subject = re.split(r'[→∵⚠@△✓✗∅;>\s]', rest)[0].strip()
            if subject:
                return prefix[0], subject
    return None, None


_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")


def _series_key(content):
    """(cml_type, key, date) for a dated CML first line, else None.

    A dated series is a run of memories that restate the same subject at
    successive dates ("D:TMG SWEEP 2026-10-14 ...", "D:TMG SWEEP 2026-10-21
    ..."). The key is every word before the first ISO date, digits included,
    case and punctuation ignored: a shorter prefix let a memory expire one
    about another subject that only starts the same. Lines with no
    date, or with the date before any subject word, are not a series.
    """
    first_line = content.strip().split("\n")[0]
    for prefix in CML_TYPE_PREFIXES:
        if not first_line.startswith(prefix):
            continue
        rest = first_line[len(prefix):].strip()
        m = _ISO_DATE_RE.search(rest)
        if not m:
            return None
        tokens = re.findall(r"\w+", rest[:m.start()])
        if len(tokens) < 2:
            return None
        key = " ".join(t.lower() for t in tokens)
        return prefix[0], key, m.group(1)
    return None


def _dry_run_changes_nothing(method):
    """Runs a method called with dry_run=True inside the store's dry_run()."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        if not signature.bind(self, *args, **kwargs).arguments.get("dry_run"):
            return method(self, *args, **kwargs)
        try:
            with self.store.dry_run():
                return method(self, *args, **kwargs)
        except DryRunRefused as e:
            return {"error": str(e), "dry_run": True}
    return run


class Mnemos:
    """Main Mnemos interface for store, search, get, update memories.

    By default uses SQLiteStore. Pass any MnemosStore implementation to use
    a different backend (Qdrant, Postgres, etc.).
    """

    def __init__(
        self,
        store: Optional[MnemosStore] = None,
        namespace: str = DEFAULT_NAMESPACE,
        enable_rerank: bool = DEFAULT_ENABLE_RERANK,
        enable_contradiction_detection: bool = True,
        enable_retrieval_log: bool = DEFAULT_RETRIEVAL_LOG,
    ):
        self.store = store or SQLiteStore(namespace=namespace)
        self.namespace = namespace
        self.enable_rerank = enable_rerank
        self.enable_contradiction_detection = enable_contradiction_detection
        self.enable_retrieval_log = enable_retrieval_log
        self._self_views: "OrderedDict[str, Mnemos]" = OrderedDict()
        self._views_lock = threading.Lock()
        self._rewrite_tokens: "OrderedDict[str, dict]" = OrderedDict()
        self._tokens_lock = threading.Lock()

    def self_view(self, agent: str) -> "Mnemos":
        """The same store seen through an agent's self namespace
        (self:<agent>, v10.42.0): memories the agent keeps about itself,
        separate from the user's. Same settings, same database, one sibling
        store handle per agent; the least recently used handles beyond
        MNEMOS_SELF_VIEWS_MAX are closed."""
        ns = self_namespace(agent)
        if ns == self.namespace:
            return self
        with self._views_lock:
            view = self._self_views.get(ns)
            if view is not None:
                self._self_views.move_to_end(ns)
                return view
            view = Mnemos(
                store=self.store.for_namespace(ns),
                namespace=ns,
                enable_rerank=self.enable_rerank,
                enable_contradiction_detection=self.enable_contradiction_detection,
                enable_retrieval_log=self.enable_retrieval_log,
            )
            self._self_views[ns] = view
            while len(self._self_views) > SELF_VIEWS_MAX:
                _, old = self._self_views.popitem(last=False)
                old.close()
        return view

    # --- Store ---

    _lang_warned = False
    _confirm_downgrade_logged = False

    def _maybe_warn_language(self, content, result):
        if Mnemos._lang_warned:
            return
        try:
            from .language import non_english_share, is_english_only
            from .embed import effective_model
            from . import constants as _c
            if non_english_share(content) <= 0.005:
                return
            enc_en = is_english_only(effective_model())
            rr_en = (is_english_only(_c.RERANKER_MODEL)
                     if self.enable_rerank else False)
            if not (enc_en or rr_en):
                return
            Mnemos._lang_warned = True
            if enc_en and self.store.count_active(self.namespace) > 200:
                # An established store is doctor's job; warning on every
                # foreign quote in a mature English store would be noise.
                # The reranker-only case has no age exemption: it is exactly
                # the post-default-flip trap (multilingual store pinned to
                # its embedder, English reranker arriving via the default)
                # and the fix is one env var, not a re-embed.
                return
            if enc_en and rr_en:
                result["warning"] = (
                    "this memory contains non-English content but the "
                    "configured embedder and reranker are English-only; "
                    "non-English retrieval will be degraded. If this store "
                    "will hold non-English content, switch tiers NOW while "
                    "re-embedding is cheap: see the model-tier table in "
                    "docs/usage.md, then run `mnemos reembed`."
                )
            elif rr_en:
                result["warning"] = (
                    "this memory contains non-English content and the "
                    "configured reranker is English-only (the embedder is "
                    "multilingual). Non-English scoring is degraded; run "
                    "`mnemos settings set reranker_model "
                    "jinaai/jina-reranker-v2-base-multilingual` so the store "
                    "itself declares it, reaching every launch context. No "
                    "re-embed needed."
                )
            else:
                result["warning"] = (
                    "this memory contains non-English content and the "
                    "configured embedder is English-only. See the model-tier "
                    "table in docs/usage.md; migrating requires "
                    "`mnemos reembed`."
                )
            import sys
            print("Mnemos: " + result["warning"], file=sys.stderr)
        except Exception:
            pass

    def store_memory(self, project, content, tags="", importance=5,
                     mem_type="fact", layer="semantic", verified=False,
                     subcategory=None, valid_from=None, valid_until=None,
                     consolidation_lock=False,
                     skip_dedup=False, _no_split=False, _split_family=()) -> dict:
        """Store a new memory with full pipeline: dedup → embed → store → contradiction check."""
        if not project or not content:
            return {"error": "project and content are required"}
        try:
            valid_from = _check_iso(valid_from, "valid_from")
            valid_until = _check_iso(valid_until, "valid_until")
        except ValueError as e:
            return {"error": str(e)}
        # Strip NUL bytes from content and tags. SQLite tolerates them fine
        # but downstream consumers (jq, shell scripts, some strict JSON
        # parsers) truncate or reject at NUL. Silent data loss in recipients
        # is worse than a noisy mutation here.
        if content and "\x00" in content:
            content = content.replace("\x00", "")
        if tags and "\x00" in tags:
            tags = tags.replace("\x00", "")

        # v10.4.0: opt-in cemelify-on-import. When MNEMOS_CEMELIFY_ON_IMPORT=1,
        # rewrite raw content into CML before persistence. Falls back silently
        # to the original content on any LLM failure (this flag must never
        # turn LLM into a hard dependency). Skipped when the caller opts into
        # consolidation_lock (prose-protection convention).
        import os as _os
        if _os.environ.get("MNEMOS_CEMELIFY_ON_IMPORT") == "1" and not consolidation_lock:
            try:
                from .cemelify import cemelify as _cemelify
                content = _cemelify(content) or content
            except Exception:
                pass

        if mem_type not in VALID_TYPES:
            mem_type = "fact"
        if layer not in VALID_LAYERS:
            layer = "semantic"
        importance = max(1, min(10, int(importance)))

        # Size-guard (v10.8.0): split oversized content into atomic sibling
        # memories, losslessly and without an LLM, so no single memory balloons
        # past the threshold. Skipped for consolidation_lock (intentional whole
        # prose) and when the caller already split (an un-splittable single line).
        # Normalize single-line prefix-chained CML (';'-joined facts) to one
        # fact per line before the size guard. Mechanical, loss-guarded, no LLM;
        # a blob it cannot safely explode is returned unchanged.
        from .splitter import split_enabled, needs_split, explode_cml_chain
        if not _no_split:
            content = explode_cml_chain(content)
        if (not _no_split and not consolidation_lock and split_enabled()
                and needs_split(content)):
            return self._store_split(
                project, content, tags, importance, mem_type, layer,
                verified, subcategory, valid_from, valid_until,
            )

        # Dedup check
        cached_embedding = None
        if not skip_dedup:
            dupe, cached_embedding = self._unified_dedup(
                content, project, tags, mem_type=mem_type, layer=layer
            )
            if dupe:
                return dupe

        # Embed if not already. The hash is of the canonical embed text and
        # travels with the vector so staleness stays detectable; it applies
        # equally to dedup-cached embeddings, which embed the same text.
        canonical_text = prep_memory_text(project, content, tags, mem_type=mem_type, layer=layer)
        if cached_embedding is None:
            embeddings = embed([canonical_text], prefix="passage")
            if embeddings and embeddings[0]:
                cached_embedding = embeddings[0]

        # Build Memory and persist
        memory = Memory(
            namespace=self.namespace,
            project=project,
            content=content,
            tags=tags or "",
            importance=importance,
            type=mem_type,
            layer=layer,
            verified=1 if verified else 0,
            subcategory=subcategory,
            valid_from=valid_from,
            valid_until=valid_until,
            consolidation_lock=1 if consolidation_lock else 0,
        )
        mid = self.store.store_memory(
            memory, embedding=cached_embedding,
            text_hash=embed_text_hash(canonical_text) if cached_embedding else None,
        )

        result = {
            "id": mid, "status": "stored", "project": project,
            "importance": importance, "type": mem_type, "layer": layer,
            "embedded": cached_embedding is not None,
        }
        if cached_embedding is None and getattr(self.store, "supports_vec", lambda: False)():
            result["warning"] = (
                "embedding failed; memory stored FTS-only and invisible to "
                "vector search until backfilled, run `mnemos embed-fill`"
            )

        # Early language warning. The tier default is English-only models,
        # and the wrong moment to discover that is after importing a thousand
        # foreign-language memories: doctor catches it eventually, but at
        # store #N for small N a re-embed is free. Once per process, young
        # stores only, and only when the configured models are English-only.
        self._maybe_warn_language(content, result)

        if subcategory:
            result["subcategory"] = subcategory
        if valid_from:
            result["valid_from"] = valid_from
        if valid_until:
            result["valid_until"] = valid_until

        # Contradiction detection (Tier 1-3 pipeline, MNEMOS_CONTRADICT_MODE
        # selects rerank|llm|vec|off; see _detect_contradictions). Only
        # returns warnings for classifications that need caller attention:
        # contradicts, refines, evolves. Silent `relates` links are
        # persisted but not surfaced.
        if self.enable_contradiction_detection and cached_embedding:
            contradictions = self._detect_contradictions(mid, content, project, cached_embedding)
            if contradictions:
                result["contradictions"] = contradictions
                # Summarize by classification so callers can tell at a glance
                # whether it's a real contradict vs a refines/evolves hint.
                counts = {}
                for c in contradictions:
                    cls = c.get("classification", "contradicts")
                    counts[cls] = counts.get(cls, 0) + 1
                parts = ", ".join(f"{n} {cls}" for cls, n in counts.items())
                result["contradiction_warning"] = (
                    f"⚠ relationship flag(s) detected: {parts}. Review conflicting memories."
                )

        # Dated-series evolution (v10.43.0): a newer entry of the same
        # dated series supersedes the older one for default search.
        if cached_embedding:
            evolved = self._detect_series_evolution(
                mid, content, project, cached_embedding,
                subcategory=subcategory, valid_from=valid_from,
                valid_until=valid_until, exclude=_split_family)
            if evolved:
                result["evolved"] = evolved
                ids = ", ".join(f"#{e['id']}" for e in evolved)
                result["evolved_note"] = (
                    f"older entries of the same dated series ({ids}) got "
                    "valid_until=today and an evolves link; clear with "
                    "memory_update(id, valid_until=null) if that is wrong."
                )

        return result

    def _store_split(self, project, content, tags, importance, mem_type, layer,
                     verified, subcategory, valid_from, valid_until):
        """Store oversized content as atomic sibling memories, losslessly.

        Splits content with the mechanical line splitter (no LLM, no fact
        loss), stores each chunk through the normal single-store path so each
        child is embedded and FTS-indexed correctly, then chains the children
        with 'related' links into a traceable cluster. Returns a summary with
        all child ids. Phase 1 layers a hub plus parent/child links on top.
        """
        from .splitter import split_content, split_is_lossless, explode_cml_lines
        chunks = split_content(content)
        # Never risk losing a fact: if the mechanical split is not provably
        # lossless (or did not actually split), store the original whole.
        if len(chunks) <= 1 or not split_is_lossless(content, chunks):
            return self.store_memory(
                project, content, tags=tags, importance=importance,
                mem_type=mem_type, layer=layer, verified=verified,
                subcategory=subcategory, valid_from=valid_from,
                valid_until=valid_until, skip_dedup=True, _no_split=True,
            )
        base = ",".join(
            t for t in (tags or "").split(",")
            if t and not t.startswith(("split-from:#", "split-part:"))
        )
        n = len(chunks)
        ids = []
        evolved = []
        for i, ch in enumerate(chunks):
            # The size splitter is line-preserving, so a packed
            # multi-statement line lands verbatim in its child; explode it
            # here because _no_split below skips the store-path exploder.
            ch = explode_cml_lines(ch)
            extra = f"split-part:{i + 1}/{n},nyx-split"
            child_tags = f"{base},{extra}" if base else extra
            res = self.store_memory(
                project, ch, tags=child_tags, importance=importance,
                mem_type=mem_type, layer=layer, verified=verified,
                subcategory=subcategory, valid_from=valid_from,
                valid_until=valid_until, skip_dedup=True, _no_split=True,
                _split_family=ids,
            )
            if res.get("id"):
                ids.append(res["id"])
            evolved += res.get("evolved", [])
        # Chain siblings with 'related' links so the cluster is walkable without
        # an O(n^2) mesh. Phase 1 replaces this with a hub plus parent/child.
        for a, b in zip(ids, ids[1:]):
            self.store.store_link(a, b, "related", strength=0.6)
        return {
            "status": "stored-split", "ids": ids, "parts": len(ids),
            "project": project, "importance": importance, "type": mem_type,
            "layer": layer, **({"evolved": evolved} if evolved else {}),
        }

    @_dry_run_changes_nothing
    def remediate_oversized(self, min_size=4000, max_size=None, dry_run=False, limit=None,
                            include_archived=False, hard=False):
        """Split existing oversized active memories into atomic sibling memories.

        For each active, non-consolidation_lock memory in this namespace whose
        content exceeds min_size (and is at most max_size when given): split it
        losslessly with the mechanical splitter, store the chunks as atomic
        siblings inheriting project/type/layer/importance/subcategory/valid_*/
        verified, tag each child split-from:#<orig>, chain them with 'related'
        links, re-point the original's links onto the first child, then archive
        the original and move its vector to the tier-2 archived index. All
        mutations go through store APIs so FTS and vec stay consistent. Returns
        a summary dict. Reuses the same splitter as the live store path.
        """
        if not self.store.supports_maintenance:
            return {"error": "remediate-oversized requires the SQLite backend"}
        from .splitter import (split_content, split_is_lossless,
                               split_preserves_all_sentences, explode_cml_lines)

        ids = self.store.find_oversized_memories(
            self.namespace, min_size, max_size=max_size,
            include_archived=include_archived, limit=limit,
        )
        if not ids:
            return {
                "scanned": 0, "split": 0, "children_created": 0,
                "archived": 0, "skipped_unsplittable": 0, "errors": 0,
                "dry_run": dry_run, "min_size": min_size, "max_size": max_size,
            }

        summary = {
            "scanned": len(ids), "split": 0, "children_created": 0,
            "archived": 0, "skipped_unsplittable": 0, "errors": 0,
            "dry_run": dry_run, "min_size": min_size, "max_size": max_size,
        }

        prev_contra = self.enable_contradiction_detection
        self.enable_contradiction_detection = False  # bulk: skip per-child LLM checks
        try:
            for oid in ids:
                try:
                    mem = self.store.get_memory(oid, increment_access=False)
                    if not mem:
                        continue
                    chunks = split_content(mem.content, hard=hard)
                    gate = split_preserves_all_sentences if hard else split_is_lossless
                    if len(chunks) <= 1 or not gate(mem.content, chunks):
                        summary["skipped_unsplittable"] += 1
                        continue
                    if dry_run:
                        summary["split"] += 1
                        summary["children_created"] += len(chunks)
                        continue
                    base = ",".join(
                        t for t in (mem.tags or "").split(",")
                        if t and not t.startswith(("split-from:#", "split-part:"))
                    )
                    marker = f"split-from:#{oid}"
                    n = len(chunks)
                    child_ids = []
                    for i, ch in enumerate(chunks):
                        # Same per-line explode as _store_split: children
                        # inherit packed lines verbatim and are stored with
                        # _no_split, so this is their only atomization pass.
                        ch = explode_cml_lines(ch)
                        parts = [base, f"split-part:{i + 1}/{n}", marker, "nyx-split"]
                        ctags = ",".join(t for t in parts if t)
                        res = self.store_memory(
                            mem.project, ch, tags=ctags, importance=mem.importance,
                            mem_type=mem.type, layer=mem.layer,
                            verified=bool(mem.verified), subcategory=mem.subcategory,
                            valid_from=mem.valid_from, valid_until=mem.valid_until,
                            skip_dedup=True, _no_split=True,
                            _split_family=[oid, *child_ids],
                        )
                        if res.get("id"):
                            child_ids.append(res["id"])
                    if not child_ids:
                        summary["errors"] += 1
                        continue
                    for a, b in zip(child_ids, child_ids[1:]):
                        self.store.store_link(a, b, "related", strength=0.6)
                    # Re-point the original's links onto the first child so the
                    # graph stays connected after the parent is archived.
                    for l in self.store.get_links([oid], include_audit=True).get(oid, []):
                        other = l.get("linked_id")
                        if other and other != oid and other not in child_ids:
                            source, target = child_ids[0], other
                            if l.get("direction") == "incoming":
                                source, target = other, child_ids[0]
                            self.store.store_link(
                                source, target,
                                l.get("relation", "related"),
                                l.get("strength", 0.5),
                            )
                    if mem.status == "active":
                        self.store.delete_memory(oid, hard=False)
                        if hasattr(self.store, "move_embedding_to_archive"):
                            try:
                                self.store.move_embedding_to_archive(oid)
                            except Exception:
                                pass
                    else:
                        # Archived original (tier-2): keep it as the lineage
                        # anchor; archive the children too so active search is
                        # unaffected and tier-2 gains sharp per-topic vectors.
                        for cid in child_ids:
                            self.store.delete_memory(cid, hard=False)
                            if hasattr(self.store, "move_embedding_to_archive"):
                                try:
                                    self.store.move_embedding_to_archive(cid)
                                except Exception:
                                    pass
                    summary["split"] += 1
                    summary["children_created"] += len(child_ids)
                    summary["archived"] += 1
                except Exception:
                    summary["errors"] += 1
        finally:
            self.enable_contradiction_detection = prev_contra
        return summary

    def _detect_series_evolution(self, new_id, content, project, embedding,
                                 subcategory=None, valid_from=None,
                                 valid_until=None, exclude=()):
        """Expire the older members of a dated series the new memory extends.

        Seven months of retrieval data on the Epsilon store showed newer
        entries of a dated series ("D:TMG SWEEP <date>") displacing older
        ones in search while both stayed active and unlinked, and the
        contradiction tier never sees them because a later sweep does not
        contradict an earlier one. Nyx phase 4 only judges pairs its
        contradiction finder flags, so nothing recorded the succession.

        Gate: the new memory is itself valid today (an entry stored expired
        or not yet valid never expires another), same project, subcategory
        and namespace, same CML type, same series key, the new date strictly
        later, and a vector distance under
        SERIES_EVOLVES_MAX_DISTANCE so a stranger that happens to share a
        key is left alone. `exclude` holds the other parts of the same split
        text, which state their facts together. Vector distance alone cannot do this job:
        consecutive sweeps measure 0.37 to 0.43 apart on e5-large, the same
        band as unrelated same-topic pairs.

        Effect mirrors phase 4 EVOLVED: link older -> newer `evolves`, set
        the older memory's valid_until to today, in one transaction with the
        memory_history rows that let undo reverse both.
        A verified, importance>=9, consolidation-locked or evergreen memory
        gets the link only: protection_reason is the guard phase 4 uses for
        both EVOLVED and SUPERSEDED.
        """
        key = _series_key(content)
        if key is None:
            return []
        today = datetime.now().strftime("%Y-%m-%d")
        if not _valid_today(valid_from, valid_until, today):
            return []
        cml_type, series, new_date = key
        try:
            near = {
                sid: dist for sid, dist in self.store.search_vec(
                    embedding, project=project, limit=20)
                if sid != new_id and sid not in exclude and dist < SERIES_EVOLVES_MAX_DISTANCE
            }
        except Exception:
            return []
        if not near:
            return []
        memories = self.store.get_memories_by_ids(list(near))
        op_id = _new_op_id()
        evolved = []
        for mid, mem in memories.items():
            if mem.project != project or (mem.subcategory or None) != (subcategory or None):
                continue
            old_key = _series_key(mem.content or "")
            if old_key is None or old_key[0] != cml_type or old_key[1] != series:
                continue
            if old_key[2] >= new_date:
                continue
            entry = {"id": mid, "date": old_key[2], "link": "evolves",
                     "distance": round(float(near[mid]), 4)}
            guard = protection_reason(mem)
            undoable = getattr(self.store, "supports_history", False)
            if guard or not undoable:
                if not self.store.store_link(mid, new_id, "evolves", 0.7):
                    continue
            if guard:
                entry["valid_until"] = None
                entry["guard"] = f"{guard}: link only"
            else:
                if undoable:
                    try:
                        self.store.apply_memory_changes(
                            [{"id": mid, "fields": {"valid_until": today}}], op_id,
                            "series-evolves", links={mid: ([], [[mid, new_id, "evolves", 0.7]])})
                    except ValueError:
                        continue  # deleted since the search
                else:
                    self._store_update(mid, {"valid_until": today}, op_id, "series-evolves")
                entry["valid_until"] = today
                entry["op_id"] = op_id
            evolved.append(entry)
        return evolved

    def _cml_subject_matches(self, cml_type, subject, project, limit=5):
        """Memories of this project that open with the same CML prefix and
        subject, written "F:subject" or "F: subject". The subject is matched
        as it stands: its "_" and "%" are no wildcards."""
        literal = re.sub(r"([\\%_])", r"\\\1", subject)
        rows = []
        for gap in ("", " "):
            if len(rows) < limit:
                rows += self.store.find_cml_subject_matches(
                    self.namespace, project, f"{cml_type}:{gap}{literal}%",
                    limit=limit - len(rows))
        return rows

    def _unified_dedup(self, content, project, tags, mem_type="", layer=""):
        """3-way dedup: FTS + CML + vec → cross-encoder rerank → confidence."""
        candidates = {}

        # 1) FTS keyword overlap
        fts_hits = fts_dedup(self.store, content)
        for d in fts_hits:
            mid = d["id"]
            candidates[mid] = {
                "id": mid, "content": d["content"], "project": d.get("project", ""),
                "methods": {"fts"}, "fts_similarity": d["similarity"],
            }

        # 2) CML subject conflict. Same CML prefix (D:/C:/F:/L:/P:/W:/R:)
        # and same subject token in the same project is a strong dedup
        # signal that FTS can miss when the subject is a short, rare token
        # (FTS5 tokenizers drop 1-2 char words, and BM25 under-weights
        # very short queries). Only runs on SQLite-backed stores since
        # we need a content LIKE scan; other backends simply
        # skip this tier and rely on FTS + vector.
        cml_type, subject = _extract_cml_subject(content)
        if cml_type and subject and CML_MODE != "off":
            try:
                rows = self._cml_subject_matches(cml_type, subject, project)
                for row in rows:
                    mid = row["id"]
                    if mid in candidates:
                        candidates[mid]["methods"].add("cml")
                    else:
                        candidates[mid] = {
                            "id": mid, "content": row["content"],
                            "project": row["project"], "methods": {"cml"},
                        }
            except Exception:
                pass

        # 3) Vector similarity
        text = prep_memory_text(project, content, tags or "", mem_type=mem_type, layer=layer)
        embedding = None
        if text.strip():
            embeddings = embed([text], prefix="passage")
            if embeddings and embeddings[0]:
                embedding = embeddings[0]
                vec_results = self.store.search_vec(embedding, limit=5)
                for source_id, distance in vec_results:
                    if distance < VEC_DEDUP_MAX_DISTANCE * 1.5:
                        if source_id in candidates:
                            candidates[source_id]["methods"].add("vec")
                            candidates[source_id]["vec_distance"] = distance
                        else:
                            mems = self.store.get_memories_by_ids([source_id])
                            if source_id in mems:
                                m = mems[source_id]
                                candidates[source_id] = {
                                    "id": source_id, "content": m.content,
                                    "project": m.project, "methods": {"vec"},
                                    "vec_distance": distance,
                                }

        if not candidates:
            return None, embedding

        # NLI confirm tier (MNEMOS_DEDUP_CONFIRM=nli): bidirectional
        # entailment is the duplicate question asked directly - each side
        # must entail the other. Replaces the cross-encoder confidence
        # score, which measures topicality and over-blocks structurally
        # similar but distinct facts. When NLI says "not a duplicate" that
        # verdict is final (no fall-through to the coarser scorers); when
        # the runtime is unavailable the legacy path below takes over.
        import os as _os
        from .constants import rerank_confirm_calibrated
        confirm_mode = _os.environ.get(
            "MNEMOS_DEDUP_CONFIRM", DEDUP_CONFIRM_DEFAULT).lower()
        if (confirm_mode == "rerank" and self.enable_rerank
                and not rerank_confirm_calibrated()):
            # The sigmoid thresholds below were tuned on jina-v2's logit
            # scale. On uncalibrated rerankers (measured on gte-modernbert:
            # identical and merely-related pairs OVERLAP, unrelated pairs
            # cross the threshold) the tier does not separate duplicates
            # from neighbors at any cutoff, so prefer NLI when available
            # and the vec-distance tier otherwise. An explicit
            # MNEMOS_DEDUP_CONFIRM=rerank is honored only for calibrated
            # models; this branch handles the DEFAULT, which most installs
            # run.
            confirm_mode = "nli" if nli.is_available() else "vec"
            if not Mnemos._confirm_downgrade_logged:
                Mnemos._confirm_downgrade_logged = True
                import sys as _sys
                print("Mnemos: dedup confirm tier '" + confirm_mode + "' "
                      "(the rerank tier's thresholds are not calibrated for "
                      "the configured reranker)", file=_sys.stderr)
        if confirm_mode == "nli" and nli.is_available():
            ranked_cands = sorted(
                candidates.values(),
                key=lambda c: c.get("vec_distance", float("inf")))
            best_cand, best_score = None, None
            for cand in ranked_cands[:NLI_DEDUP_MAX_CANDIDATES]:
                s = nli.bidirectional_entailment(content, cand["content"])
                if s is None:
                    continue
                if best_score is None or s > best_score:
                    best_cand, best_score = cand, s
            if best_score is not None:
                if best_score < NLI_DEDUP_THRESHOLD:
                    return None, embedding
                best_cand["methods"].add("nli")
                methods = sorted(best_cand["methods"])
                return {
                    "existing_id": best_cand["id"],
                    "confidence": round(best_score, 4),
                    "methods": methods,
                    "existing_content": best_cand["content"][:200],
                    "warning": (f"Likely duplicate ({', '.join(methods)}, "
                                f"confidence {best_score:.0%})"),
                    "hint": f"Consider updating #{best_cand['id']} instead",
                }, embedding

        # Score the best candidate. Prefer the cross-encoder; without it, fall
        # back to the actual vector distance rather than a blanket score. The old
        # fallback assigned a flat 0.75 to any coarse (FTS/CML/vec) match, which
        # is above the dedup threshold, so EVERY coarse match was flagged a
        # duplicate and the store was blocked, distinct or not (silent data loss).
        # Neither scorer may call a pair duplicate that its model saw cut off:
        # the tails can differ. Identical texts are duplicates at any length.
        def same_text(other):
            return other.strip() == content.strip()

        score = None
        best_id = None
        if self.enable_rerank and confirm_mode != "vec":
            try:
                docs = [{"text": c["content"], "id": c["id"]} for c in candidates.values()]
                ranked = rerank(content, docs)
                # rerank() hands the documents back unscored when it fails.
                raw = ranked[0].get("_rerank_score")
            except Exception:
                raw = None  # reranker unavailable; use the vec-distance fallback
            if raw is not None:
                for doc in ranked:
                    score = _sigmoid(doc["_rerank_score"])
                    if score < DEDUP_RERANK_THRESHOLD:
                        return None, embedding
                    other = candidates[doc["id"]]["content"]
                    if same_text(other) or reranker_sees_whole(content, other):
                        best_id = doc["id"]
                        break
                else:
                    return None, embedding
        if score is None:
            # No usable reranker: block only on a strong vector signal, scaled so
            # the dedup threshold is reached exactly at VEC_DEDUP_MAX_DISTANCE.
            # Candidates matched only by FTS/CML (no vec distance) are not a
            # confident duplicate without the cross-encoder, so they do not block.
            near = sorted((c for c in candidates.values()
                           if c.get("vec_distance", float("inf")) < VEC_DEDUP_MAX_DISTANCE),
                          key=lambda c: c["vec_distance"])
            stored = self.store.get_memories_by_ids([c["id"] for c in near])
            for c in near:
                mem = stored.get(c["id"])
                if same_text(c["content"]) or (mem and embedder_sees_whole(
                        text, prep_memory_text(mem.project, mem.content, mem.tags or "",
                                               mem_type=mem.type, layer=mem.layer))):
                    best_id = c["id"]
                    break
            else:
                return None, embedding
            score = 1.0 - candidates[best_id]["vec_distance"] * (
                1.0 - DEDUP_RERANK_THRESHOLD) / VEC_DEDUP_MAX_DISTANCE

        cand = candidates[best_id]
        methods = sorted(cand["methods"])
        return {
            "existing_id": best_id,
            "confidence": round(score, 4),
            "methods": methods,
            "existing_content": cand["content"][:200],
            "warning": f"Likely duplicate ({', '.join(methods)}, confidence {score:.0%})",
            "hint": f"Consider updating #{best_id} instead",
        }, embedding

    # Valid classifications returned by the Tier-3 LLM classifier, plus
    # their treatment: whether to emit a warning to the caller and which
    # link type to persist. `relates` is the v10.3.0 addition that kills
    # the false-positive noise from same-topic-complementary pairs.
    _CONTRADICTION_CLASSES = {
        # classification  → (link_type, warn)
        "contradicts":      ("contradicts",  True),
        "refines":          ("refines",       True),
        "evolves":          ("evolves",       True),
        "relates":          ("relates",       False),  # silent link
        "unrelated":        (None,            False),  # no link
    }

    def _detect_contradictions(self, new_id, content, project, embedding):
        """Find topically similar memories and classify the relationship.

        Three-tier pipeline (v10.3.0, 2026-04-16). Previous single-threshold
        design flagged any same-topic pair as a contradiction because the
        cross-encoder scores topical overlap, not semantic conflict. The
        new scheme introduces a `relates` link type for moderate-score
        pairs (silent, no warning) and reserves `contradicts` for pairs
        that either score above CONTRADICTION_RERANK_HIGH or are
        explicitly classified as contradictory by an LLM.

        Tiers:
          1. Vec gate (L2 < CONTRADICTION_VEC_THRESHOLD, same-project filter)
          2. Cross-encoder rerank (drops vec-candidates below MIN threshold)
          3. Classification:
             - mode='vec'    → all vec-gated = contradicts (pre-v10.3 behavior)
             - mode='rerank' → score >= HIGH = contradicts, MIN..HIGH = relates
             - mode='llm'    → LLM classifies all rerank survivors into one of
                               {contradicts, refines, evolves, relates, unrelated}

        Mode is set via MNEMOS_CONTRADICT_MODE env (default 'rerank').
        """
        import os
        from .constants import rerank_confirm_calibrated
        mode = os.environ.get(
            "MNEMOS_CONTRADICT_MODE", DEFAULT_CONTRADICT_MODE,
        ).lower()
        if mode == "off":
            return []
        if mode == "rerank" and not rerank_confirm_calibrated():
            # Same logit-scale problem as the dedup tier: the contradiction
            # bands were tuned on jina-v2. Prefer NLI; without it, fall back
            # to the vec band alone (link candidates, no rerank refinement).
            mode = "nli" if nli.is_available() else "vec"

        # Tier 1: vec gate
        vec_results = self.store.search_vec(embedding, limit=10)
        if not vec_results:
            return []
        candidate_ids = [
            sid for sid, dist in vec_results
            if sid != new_id and dist < CONTRADICTION_VEC_THRESHOLD
        ]
        if not candidate_ids:
            return []
        memories = self.store.get_memories_by_ids(candidate_ids)
        # Same-project filter (contradictions almost always live within a
        # project; cross-project topical overlap is mostly complementary)
        memories = {
            mid: m for mid, m in memories.items() if m.project == project
        }
        if not memories:
            return []

        # NLI mode: ask the contradiction question directly. Max-direction
        # P(contradiction) over both premise/hypothesis orders (real
        # contradictions score asymmetrically), warn + link only at the
        # high-precision threshold. No relates band: the WEAVE phase owns
        # topical linking, and the reranker's topicality signal is exactly
        # what this mode exists to remove.
        if mode == "nli":
            if not nli.is_available():
                import sys as _sys
                print("mnemos: MNEMOS_CONTRADICT_MODE=nli but transformers/"
                      "torch unavailable; skipping contradiction check "
                      "(install mnemos[nli])", file=_sys.stderr)
                return []
            warnings = []
            for mid, mem in memories.items():
                p = nli.p_contradiction(content, mem.content)
                if p is None or p < NLI_CONTRA_THRESHOLD:
                    continue
                self.store.store_link(new_id, mid, "contradicts", round(p, 4))
                warnings.append(self._contradiction_warning(
                    mid, mem, p, "contradicts",
                ))
            return warnings

        # Tier 1-only mode: treat every vec-gated candidate as contradicts.
        # This is the honest path for users who explicitly opt out of
        # rerank: pick mode=vec. The `rerank` and `llm` modes require
        # the cross-encoder by design - it's the component that makes
        # the `relates` silent-link refinement possible. If a caller
        # sets mode=rerank with MNEMOS_ENABLE_RERANK=0 we let rerank()
        # fail (it will throw or return empty), and `_detect_contradictions`
        # returns []. That's their choice to cripple the pipeline.
        if mode == "vec":
            warnings = []
            for mid, mem in memories.items():
                self.store.store_link(new_id, mid, "contradicts", 0.5)
                warnings.append(self._contradiction_warning(
                    mid, mem, 0.5, "contradicts",
                ))
            return warnings

        # Tier 2: cross-encoder rerank (canonical for modes rerank and llm)
        try:
            docs = [{"text": m.content, "id": mid} for mid, m in memories.items()]
            ranked = rerank(content, docs)
        except Exception:
            return []
        # rerank() degrades by returning the docs unscored. Scoring those
        # with the sigmoid default would put EVERY candidate at exactly 0.5,
        # inside the `relates` band, mass-writing spurious links on any
        # reranker hiccup. No scores = no classification basis = bail.
        if not any("_rerank_score" in d for d in ranked):
            return []

        llm_available = False
        if mode == "llm":
            try:
                from .consolidation.llm import is_configured as _llm_ok
                llm_available = _llm_ok()
            except Exception:
                llm_available = False

        warnings = []
        for hit in ranked:
            score = _sigmoid(hit.get("_rerank_score", 0))
            if score < CONTRADICTION_RERANK_MIN:
                continue  # not even topically similar
            hit_id = hit["id"]
            mem = memories.get(hit_id)
            if not mem:
                continue

            # Tier 3: classify
            classification = self._classify_relationship(
                content, mem.content, score, mode, llm_available,
            )
            link_type, warn = self._CONTRADICTION_CLASSES.get(
                classification, ("relates", False),
            )

            # Persist link (skipped for `unrelated`). `evolves` reads
            # source -> target as "A developed into B", so the older memory
            # is the source; phase 4's staleness guard treats an outgoing
            # evolves link as "this one is outdated" and would otherwise
            # have retired the new memory instead of the old one.
            if link_type == "evolves":
                self.store.store_link(hit_id, new_id, link_type, round(score, 4))
            elif link_type is not None:
                self.store.store_link(new_id, hit_id, link_type, round(score, 4))

            # Emit warning only for classifications that need caller attention
            if warn:
                warnings.append(self._contradiction_warning(
                    hit_id, mem, score, classification,
                ))
        return warnings

    def _classify_relationship(self, new_content, existing_content, score,
                               mode, llm_available):
        """Return one of: contradicts / refines / evolves / relates / unrelated.

        Rerank-only mode uses the score as a crude proxy: HIGH score =
        contradicts (same topic + strong match could be disagreement), MIN..HIGH
        score = relates (same topic, complementary). LLM mode replaces the
        rerank-score heuristic at Tier 3 with an actual semantic call.
        """
        if mode == "llm" and llm_available:
            try:
                from .consolidation.llm import chat
                msgs = [
                    {"role": "system", "content": (
                        "Classify the relationship between two memory entries. "
                        "Reply with exactly one word from: contradicts, refines, "
                        "evolves, relates, unrelated.\n\n"
                        "contradicts: explicit conflict (A says X, B says not-X on same subject).\n"
                        "refines: B refines/expands/corrects a fact in A (same subject, added detail, no conflict).\n"
                        "evolves: B is a temporally-later update of A's fact (A was true then, B is true now).\n"
                        "relates: same topic but complementary, no conflict, no temporal progression.\n"
                        "unrelated: different topics despite surface similarity."
                    )},
                    {"role": "user", "content": (
                        f"Entry A:\n{(existing_content or '')[:600]}\n\n"
                        f"Entry B (new):\n{(new_content or '')[:600]}\n\n"
                        "Classification:"
                    )},
                ]
                response = chat(msgs, temperature=0.0)  # roof from llm_max_tokens(); 16 starved a reasoning model
                if response:
                    # Be defensive about whitespace-only or punctuation-only
                    # responses: .split()[0] would IndexError on "" / "\n".
                    words = response.strip().lower().split()
                    word = words[0].strip(".,:;!?") if words else ""
                    if word and word in self._CONTRADICTION_CLASSES:
                        return word
            except Exception:
                pass
            # LLM failed → fall through to rerank heuristic

        # Rerank-score heuristic (also the default when mode='rerank')
        if score >= CONTRADICTION_RERANK_HIGH:
            return "contradicts"
        return "relates"

    @staticmethod
    def _contradiction_warning(hit_id, mem, score, classification):
        link_type = Mnemos._CONTRADICTION_CLASSES.get(classification, ("relates", False))[0]
        return {
            "conflicting_id": hit_id,
            "conflicting_content": (mem.content or "")[:200],
            "conflicting_project": mem.project,
            "similarity": round(score, 4),
            "classification": classification,
            "suggested_action": f"link:{link_type}" if link_type else "no_action",
        }

    # --- Search ---

    def search(self, *args, **kwargs):
        """Public search entry: delegates to _search_impl and converts a raw
        SQLite corruption error into an actionable `mnemos doctor` hint (the
        failure mode that surfaced opaquely at search time on 2026-06-27)."""
        try:
            return self._search_impl(*args, **kwargs)
        except sqlite3.DatabaseError as e:
            hint = _corruption_hint(e)
            if hint:
                raise sqlite3.DatabaseError(f"{e}; {hint}") from e
            raise

    def _search_impl(self, query, project=None, subcategory=None, layer=None,
               type_filter=None, status="active", valid_only=True,
               search_mode=None, limit=20, auto_widen=True,
               expand_merged=False, snippet_chars=None,
               include_linked=False, linked_depth=1,
               include_audit_links=False) -> dict:
        # Clamp linked_depth at entry: negative values would make the
        # BFS guard `if dist >= linked_depth` trivially true after the
        # root, silently disabling all link expansion. The MCP tool
        # schema caps at 1..3 but direct Python callers can pass any
        # int. Same defensive posture as snippet_chars / limit.
        if include_linked:
            linked_depth = max(1, min(int(linked_depth or 1), 3))
        """Hybrid retrieval: FTS5 + vector search + RRF merge + optional rerank.

        When `expand_merged=True`, results that were created by the Nyx
        cycle (consolidated super-memories) are enriched with their original
        source memories under a `merged_from` key, filtered to exclude any
        sources marked as superseded via `valid_until`. This is the
        "tier-2 recall" pattern: gist memory in the result, episodic detail
        available on demand.
        """
        if not query:
            return {"error": "query is required"}
        try:
            limit = max(1, min(int(limit), SEARCH_LIMIT_MAX))
            if snippet_chars:
                snippet_chars = max(SNIPPET_CHARS_MIN,
                                    min(int(snippet_chars), SNIPPET_CHARS_MAX))
        except (TypeError, ValueError):
            return {"error": "limit and snippet_chars must be integers"}

        full_query = query
        query = query[:SEARCH_QUERY_MAX_CHARS]

        if not search_mode:
            count = self.store.count_active()
            search_mode = "hybrid" if count >= HYBRID_MIN_MEMORIES else "fts"

        # FTS search
        fts_ids = []
        if search_mode in ("fts", "hybrid"):
            fts_ids = self.store.search_fts(
                query, project=project, subcategory=subcategory,
                layer=layer, type_filter=type_filter, status=status,
                valid_only=valid_only, limit=limit * 2,
            )

        # Vector search
        vec_ids = []
        query_embedding = None
        if search_mode in ("vec", "hybrid") and self.store.supports_vec():
            embeddings = embed([query], prefix="query")
            if embeddings and embeddings[0]:
                query_embedding = embeddings[0]
                vec_results = self.store.search_vec(
                    query_embedding, project=project, subcategory=subcategory,
                    layer=layer, type_filter=type_filter, status=status,
                    valid_only=valid_only, limit=limit * 2,
                )
                vec_ids = [r[0] for r in vec_results]

        # Merge.
        # For hybrid mode we fetch a wider pool from RRF so the cross-encoder
        # reranker (applied below) actually has candidates to reorder.
        rerank_pool = max(limit * 3, 20)
        if search_mode == "hybrid" and fts_ids and vec_ids:
            merged_ids = rrf_merge(fts_ids, vec_ids)[:rerank_pool]
        elif search_mode == "hybrid" and vec_ids:
            # FTS found nothing but the vector side did (typical for
            # cross-lingual queries where no token overlaps). Without this
            # branch the vec hits were computed and then thrown away.
            merged_ids = vec_ids[:rerank_pool]
        elif search_mode == "vec":
            merged_ids = vec_ids[:limit]
        else:
            merged_ids = fts_ids[:limit]

        # Auto-widen on thin results
        widened = False
        if auto_widen and project and len(merged_ids) < 3:
            widen_fts = self.store.search_fts(
                query, project=None, subcategory=subcategory,
                layer=layer, type_filter=type_filter, status=status,
                valid_only=valid_only, limit=10,
            )
            extra = [mid for mid in widen_fts if mid not in merged_ids][: 3 - len(merged_ids)]
            if extra:
                merged_ids.extend(extra)
                widened = True

        # Fetch full memories (wider pool if rerank will run)
        memories = self.store.get_memories_by_ids(merged_ids)

        # Cross-encoder reranking (default on for hybrid).
        # Skipped on tiny result sets where reordering cannot help.
        if (search_mode == "hybrid" and self.enable_rerank
                and len(merged_ids) >= 4):
            try:
                docs = [
                    {"id": mid, "text": memories[mid].content}
                    for mid in merged_ids
                    if mid in memories
                ]
                ranked = rerank(query, docs)
                merged_ids = [d["id"] for d in ranked][:limit]
            except Exception:
                merged_ids = merged_ids[:limit]
        else:
            merged_ids = merged_ids[:limit]

        results = [memories[mid].to_dict() for mid in merged_ids if mid in memories]

        # Attach links
        link_map = {}
        if merged_ids:
            link_map = self.store.get_links(merged_ids, include_audit=include_audit_links)
            for r in results:
                if r["id"] in link_map:
                    r["links"] = link_map[r["id"]]

        # Snippet extraction: replace full content with a query-matched window.
        # Caller opts in with snippet_chars; default (None) keeps full content
        # for backward compatibility. Memories that don't match the FTS query
        # (pure vec hits) fall back to a sentence scored by query-word
        # overlap, then to a head slice if no sentence scores above zero.
        # The `snippet` flag on a result indicates its content was
        # actually modified, not merely that snippet_chars was requested.
        if snippet_chars and snippet_chars > 0:
            try:
                snippet_map = self.store.get_snippets(
                    merged_ids, query, chars=snippet_chars
                )
            except Exception:
                snippet_map = {}
            for r in results:
                mid = r["id"]
                if mid in snippet_map and snippet_map[mid]:
                    r["content"] = snippet_map[mid]
                    r["snippet"] = True
                elif r.get("content") and len(r["content"]) > snippet_chars:
                    # Vec-only hit (no FTS match). Pick the best sentence by
                    # query-word overlap, else fall back to head slice.
                    r["content"] = self._vec_fallback_snippet(
                        r["content"], query, snippet_chars,
                    )
                    r["snippet"] = True
                # else: content is already short enough, no modification
                # - `snippet` flag is not set

        # Linked memory expansion: fold linked memories as summaries into
        # each result. BFS traversal up to `linked_depth` hops, with cycle
        # detection (visited set) and a total-nodes cap to prevent graph
        # explosion. Each summary carries `distance` = hops from the
        # originating result so callers can tell immediate links apart
        # from transitive ones.
        if include_linked and link_map:
            today = datetime.now().date().isoformat()
            linked_cache = dict(memories)
            # Cap total linked nodes surfaced per result to keep response
            # sizes bounded. Graph blowup at depth=3 in a well-linked
            # store can easily reach hundreds; this cap keeps responses
            # usable while preserving the spirit of "see the graph."
            MAX_LINKED_PER_RESULT = 30
            already_in_results = {r["id"] for r in results}

            for r in results:
                visited = {r["id"]}
                frontier = [(r["id"], 0)]  # (node_id, distance-from-root)
                collected = []  # [{id, project, relation, strength, distance, content}]
                local_link_cache = dict(link_map)  # will expand as we BFS

                while frontier and len(collected) < MAX_LINKED_PER_RESULT:
                    node_id, dist = frontier.pop(0)
                    if dist >= linked_depth:
                        continue
                    # For nodes beyond the initial result set, we haven't
                    # fetched their links yet - fetch lazily on first visit
                    if node_id not in local_link_cache:
                        try:
                            newlinks = self.store.get_links(
                                [node_id], include_audit=include_audit_links)
                            local_link_cache.update(newlinks)
                        except Exception:
                            local_link_cache[node_id] = []
                    node_links = local_link_cache.get(node_id, [])
                    missing = {link["linked_id"] for link in node_links} - linked_cache.keys()
                    fetched = self.store.get_memories_by_ids(list(missing)) if missing else {}
                    linked_cache.update({mid: fetched.get(mid) for mid in missing})
                    for link in node_links:
                        lid = link["linked_id"]
                        if lid in visited:
                            continue
                        visited.add(lid)
                        # Skip linking to something already in the top-level
                        # result set - callers already have it, don't double
                        if lid in already_in_results:
                            continue
                        linked = linked_cache.get(lid)
                        if linked is None or linked.status != "active":
                            continue
                        if valid_only and (
                            (linked.valid_until is not None and linked.valid_until <= today)
                            or (linked.valid_from is not None and linked.valid_from > today)
                        ):
                            continue
                        collected.append({
                            "id": lid,
                            "relation": link["relation"],
                            "strength": link["strength"],
                            **{key: link[key] for key in
                               ("source_id", "target_id", "direction") if key in link},
                            "distance": dist + 1,  # hops from root
                            "_via": node_id,       # which node reached it
                        })
                        frontier.append((lid, dist + 1))
                        if len(collected) >= MAX_LINKED_PER_RESULT:
                            break

                # Bodies were fetched in batches before traversal so invalid
                # nodes cannot serve as bridges to otherwise valid content.
                if collected:
                    summaries = []
                    for c in collected:
                        mem = linked_cache.get(c["id"])
                        if not mem:
                            continue
                        # Search results are status-filtered; the link graph
                        # is not. Without this guard, archived content
                        # resurfaces in summaries of active results.
                        if mem.status != "active":
                            continue
                        summary = {
                            "id": c["id"],
                            "project": mem.project,
                            "relation": c["relation"],
                            "strength": c["strength"],
                            **{key: c[key] for key in
                               ("source_id", "target_id", "direction") if key in c},
                            "distance": c["distance"],
                            "content": (mem.content or "")[:200],
                        }
                        # Only include `via` for depth > 1 to avoid clutter
                        # on the common depth=1 path
                        if c["distance"] > 1:
                            summary["via"] = c["_via"]
                        summaries.append(summary)
                    if summaries:
                        r["linked_memories"] = summaries

        # Tier-2 recall: expand consolidated memories to their source originals
        tier2_recall = None
        if expand_merged:
            surfaced = {r["id"] for r in results if "id" in r}
            for r in results:
                try:
                    sources = self.store.get_merged_sources(r["id"], valid_only=True)
                except Exception:
                    sources = []
                if sources:
                    r["merged_from"] = [s.to_dict() for s in sources]
                    surfaced.update(s.id for s in sources)
            # v10.7.0: also KNN the archived index directly so an archived
            # original is reachable even when its consolidated parent did not
            # rank in primary search. The lineage join above can only surface
            # originals whose parent already ranked; this can't.
            if query_embedding is not None:
                try:
                    arch_hits = self.store.search_vec_archived(
                        query_embedding, project=project, subcategory=subcategory,
                        layer=layer, type_filter=type_filter, valid_only=valid_only,
                        limit=limit,
                    )
                except Exception:
                    arch_hits = []
                dist_by_id = {sid: dist for sid, dist in arch_hits}
                fresh = [sid for sid, _ in arch_hits if sid not in surfaced]
                if fresh:
                    mems = self.store.get_memories_by_ids(fresh)
                    tier2_recall = []
                    for sid in fresh:  # preserve distance order
                        mem = mems.get(sid)
                        if mem is None:
                            continue
                        d = mem.to_dict()
                        d["vec_distance"] = round(float(dist_by_id[sid]), 4)
                        tier2_recall.append(d)

        # Opt-in retrieval logging: best-effort side channel, never affects
        # the returned result. Logs (query, memory_id) per returned hit so
        # callers can later mine real-query distribution for benchmarks,
        # quality analysis, and autoimprove cycles.
        if self.enable_retrieval_log and results:
            try:
                self.store.log_retrieval(
                    query=full_query,
                    memory_ids=[r["id"] for r in results if "id" in r],
                )
            except Exception:
                pass

        response = {
            "count": len(results),
            "search_mode": search_mode,
            "results": results,
        }
        if len(full_query) > len(query):
            response["query_truncated"] = (
                f"only the first {len(query)} of {len(full_query)} characters were searched")
        if widened:
            response["widened"] = True
        if expand_merged:
            response["expand_merged"] = True
        if tier2_recall:
            response["tier2_recall"] = tier2_recall
        if snippet_chars:
            response["snippet_chars"] = snippet_chars
        if include_linked:
            response["include_linked"] = True
        return response

    # --- Get / Update / Delete ---

    def get(self, mid: int) -> dict:
        memory = self.store.get_memory(mid, increment_access=True)
        if not memory:
            return {"error": f"Memory #{mid} not found"}

        # Dynamic importance bumping
        new_count = memory.access_count
        new_importance = memory.importance
        for threshold, min_imp in IMPORTANCE_THRESHOLDS:
            if new_count >= threshold and memory.importance < min_imp:
                new_importance = min_imp
                break
        if new_importance != memory.importance:
            self.store.raise_importance(mid, new_importance)
            memory.importance = new_importance

        # Useful-loop (v10.17.0): drilling into a memory shortly after a
        # search surfaced it is the zero-friction usefulness signal. Marks
        # only rows the retrieval logger wrote, so it is inert when
        # retrieval logging is off.
        if self.enable_retrieval_log:
            self.store.mark_retrieval_useful(mid)

        return memory.to_dict()

    # --- Retrieval feedback (v10.43.0) ---

    def mark_cited(self, pairs, since=None, uncited_zero=False) -> dict:
        """Record which retrievals the caller actually used.

        `pairs` are (query, memory_id) tuples: the query string exactly as
        it was passed to search, and a memory the reply went on to cite.
        With uncited_zero=True the remaining unjudged rows of those queries
        are set to 0 (surfaced, not cited), which makes precision as well
        as recall computable from the log. `since` bounds the rows touched
        (default: the last 24 hours). Inert when retrieval logging is off.
        """
        if not self.enable_retrieval_log:
            return {"cited": 0, "uncited": 0, "retrieval_log": "off"}
        cited = self.store.mark_retrievals_cited(list(pairs), since=since)
        uncited = 0
        if uncited_zero:
            uncited = self.store.mark_retrievals_uncited(
                [q for q, _ in pairs], since=since)
        return {"cited": cited, "uncited": uncited}

    def retrieval_report(self, days: int = 30) -> dict:
        """Recall@k and MRR of real searches, from the retrieval log."""
        return self.store.retrieval_report(days=days)

    # Columns update() writes. Anything else is refused, so the response
    # never claims a field that was silently dropped.
    UPDATE_FIELDS = frozenset(SQLiteStore._UPDATABLE_COLUMNS)

    @staticmethod
    def _validate_update(fields):
        """Normalize/validate update fields in place; returns an error or None."""
        unknown = sorted(set(fields) - Mnemos.UPDATE_FIELDS)
        if unknown:
            return f"unknown or read-only fields: {unknown}"
        if "status" in fields and fields["status"] not in VALID_STATUSES:
            return f"status must be one of {sorted(VALID_STATUSES)}"
        if "type" in fields and fields["type"] not in VALID_TYPES:
            return f"type must be one of {sorted(VALID_TYPES)}"
        if "layer" in fields and fields["layer"] not in VALID_LAYERS:
            return f"layer must be one of {sorted(VALID_LAYERS)}"
        if "importance" in fields:
            try:
                fields["importance"] = max(1, min(10, int(fields["importance"])))
            except (TypeError, ValueError):
                return "importance must be an integer 1-10"
        for key in ("content", "tags"):
            if isinstance(fields.get(key), str) and "\x00" in fields[key]:
                fields[key] = fields[key].replace("\x00", "")
        try:
            for key in ("valid_from", "valid_until"):
                if key in fields:
                    fields[key] = _check_iso(fields[key], key)
        except ValueError as e:
            return str(e)
        return None

    def _store_update(self, mid, fields, op_id, operation, embedding=None, text_hash=None):
        if getattr(self.store, "supports_history", False):
            return self.store.update_memory(mid, fields, embedding=embedding,
                                            text_hash=text_hash,
                                            history=(op_id, operation))
        return self.store.update_memory(mid, fields, embedding=embedding, text_hash=text_hash)

    def update(self, mid: int, **fields) -> dict:
        # Reading is access, not evidence that a fact remains true. A content
        # correction or a verified flag from the caller is: they looked at it.
        # Mechanical edits pass confirmed=False.
        confirmed = fields.pop("confirmed", None)
        error = self._validate_update(fields)
        if error:
            return {"error": error}
        if confirmed is None:
            confirmed = "content" in fields or bool(fields.get("verified"))
        if confirmed:
            fields["last_confirmed"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not fields:
            return {"error": "no fields to update"}

        # Normalize boolean-ish fields the DB stores as 0/1 integers
        for bool_field in ("consolidation_lock", "verified"):
            if bool_field in fields:
                fields[bool_field] = 1 if fields[bool_field] else 0

        # Keep every field used by prep_memory_text in this invalidation set.
        text_changed = any(k in fields for k in ("project", "content", "tags", "type", "layer"))
        needs_embed = text_changed or (
            "status" in fields and hasattr(self.store, "vector_ready_for")
            and not self.store.vector_ready_for(mid, fields["status"]))
        embedding = None
        thash = None
        if needs_embed:
            current = self.store.get_memory(mid, increment_access=False)
            if not current:
                return {"error": f"Memory #{mid} not found"}
            merged = {**current.to_dict(), **fields}
            text = prep_memory_text(
                merged.get("project", ""),
                merged.get("content", ""),
                merged.get("tags", ""),
                mem_type=merged.get("type", ""),
                layer=merged.get("layer", ""),
            )
            embeddings = embed([text], prefix="passage")
            if embeddings and embeddings[0]:
                embedding = embeddings[0]
                thash = embed_text_hash(text)

        op_id = _new_op_id()
        ok = self._store_update(mid, fields, op_id, "update",
                                embedding=embedding, text_hash=thash)
        if not ok:
            return {"error": f"Memory #{mid} not found"}
        result = {"id": mid, "status": "updated", "fields": sorted(fields)}
        if getattr(self.store, "supports_history", False):
            result["op_id"] = op_id
        if needs_embed:
            # A failed re-embed leaves the OLD vector in place; the caller
            # must be able to see that, and the stale text_hash makes it
            # repairable by embed-status/sync tooling.
            result["embedded"] = embedding is not None
            if embedding is None:
                result["warning"] = (
                    "content changed but re-embedding failed; vector is stale "
                    "until the next embed sync"
                ) if text_changed else (
                    "status changed but the memory has no vector for its new "
                    "state and embedding failed; run `mnemos embed-fill` "
                    "(active) or `mnemos reindex-archived` (archived)"
                )
        return result

    def delete(self, mid: int, hard: bool = False) -> dict:
        ok = self.store.delete_memory(mid, hard=hard)
        if not ok:
            return {"error": f"Memory #{mid} not found"}
        return {"id": mid, "status": "deleted" if hard else "archived"}

    def stats(self) -> dict:
        return self.store.stats()

    # Stop words for query-token extraction when scoring vec-only snippet
    # fallback. Tiny list - we want to keep "python", "vec", etc. but drop
    # noise like "the", "is", "and". Not a full stopword lexicon on purpose:
    # this runs inline per-hit, cost matters more than perfect recall.
    _SNIPPET_STOPWORDS = frozenset([
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "and", "or", "but", "if", "of", "in", "on", "to", "for",
        "with", "at", "by", "from", "as", "this", "that", "these",
        "those", "i", "you", "we", "they", "it", "its",
        "how", "what", "when", "where", "why", "who",
        "do", "does", "did", "can", "could", "should", "would",
    ])

    @classmethod
    def _vec_fallback_snippet(cls, content: str, query: str, chars: int) -> str:
        """Pick the best sentence in `content` by query-word overlap.

        Used when a search hit matched via vec similarity but NOT FTS, so
        the FTS `snippet()` call returned nothing useful. Splitting into
        sentences and scoring by substantive-word overlap is cheap (no
        extra embedding calls) and usually beats a head slice: even when
        the query terms aren't lexically identical to the content, common
        informative words often overlap enough to identify the best
        sentence.

        Falls back to head slice when no sentence scores above zero
        (e.g., query terms are semantically present but lexically absent).
        """
        if not content or not content.strip():
            # Defensive: whitespace-only content would produce "" + " …"
            # fragment, which is cosmetic junk. Early return is honest.
            return ""
        if chars <= 0:
            # Negative / zero budgets: return empty rather than Python's
            # content[:negative] semantics that truncate from the end.
            return ""
        # Extract substantive query words (lowercased, stopwords dropped,
        # length >= 3 to skip short tokens that add noise).
        import re
        q_tokens = {
            t for t in re.findall(r"\w+", query.lower())
            if len(t) >= 3 and t not in cls._SNIPPET_STOPWORDS
        }
        if not q_tokens:
            return content[:chars] + (" …" if len(content) > chars else "")

        # Sentence split on . ! ? (preserve sentence content; skip split
        # inside abbreviations via a simple heuristic: require space after
        # the punctuation). Good enough for CML / prose content.
        sentences = re.split(r"(?<=[.!?])\s+", content.strip())
        if not sentences:
            return content[:chars] + " …"

        best_sentence = sentences[0]
        best_score = 0
        for s in sentences:
            s_tokens = set(re.findall(r"\w+", s.lower()))
            score = len(q_tokens & s_tokens)
            if score > best_score:
                best_score = score
                best_sentence = s

        if best_score == 0:
            # No token overlap anywhere; return head slice
            return content[:chars] + " …"

        # Truncate the winning sentence if it's still too long, or pad
        # with adjacent context up to the budget.
        if len(best_sentence) <= chars:
            return best_sentence
        return best_sentence[:chars] + " …"

    @staticmethod
    def _match_snippet(text: str, anchor: str, chars: int = 120) -> str:
        """Extract a window of approximately `chars` centered on the first
        occurrence of `anchor` in `text`. Falls back to head slice if the
        anchor isn't present (anchor text may have been replaced away).
        """
        if not text:
            return ""
        idx = text.find(anchor) if anchor else -1
        if idx < 0:
            return text[:chars] + (" …" if len(text) > chars else "")
        half = max(chars // 2, 40)
        start = max(0, idx - half)
        end = min(len(text), idx + len(anchor) + half)
        prefix = "… " if start > 0 else ""
        suffix = " …" if end < len(text) else ""
        return prefix + text[start:end] + suffix

    def bulk_rewrite(self, pattern: str, replacement: str,
                     project: Optional[str] = None,
                     tags: Optional[str] = None,
                     dry_run: bool = True,
                     max_affected: int = 50,
                     use_regex: bool = False,
                     preview_chars: int = 120,
                     confirm_token: Optional[str] = None,
                     allow_blank: bool = False) -> dict:
        """Find-and-replace across memories with a preview-then-commit flow.

        Safety invariants:
          - a write needs the confirm_token returned by a dry run of the SAME
            arguments; the token is single-use, expires after
            MNEMOS_BULK_REWRITE_TOKEN_TTL seconds (default 600) and is bound
            to the namespace, the arguments and the exact rows previewed
          - max_affected is clamped to 1..500; above it nothing is written
          - the pattern (10,000 characters, a regex 2,000), the replacement
            (10,000) and the rewritten texts
            together (8,000,000) are capped, before the texts are built
          - a result that blanks a whole memory is refused unless allow_blank
          - the previous content of every row goes to memory_history and the
            whole rewrite is one transaction; undo(op_id) reverses it
          - namespace-scoped, active-only, re-embeds every modified memory
          - a regex runs in a child process bounded by
            MNEMOS_BULK_REWRITE_TIMEOUT seconds (default 10)

        Returns dict with keys: matched, affected, changes, dry_run, and
        confirm_token (dry run) or op_id (write), or error. Each change has
        {id, before, after, diff_chars}: snippets around the match site.
        """
        def fail(msg):
            return {"error": msg, "matched": 0, "affected": 0, "changes": [],
                    "dry_run": dry_run}

        if not pattern or not isinstance(pattern, str):
            return fail("pattern is required")
        longest = BULK_REWRITE_MAX_REGEX if use_regex else BULK_REWRITE_MAX_PATTERN
        if len(pattern) > longest:
            return fail(f"pattern is {len(pattern)} characters, the maximum is {longest}")
        if not isinstance(replacement, str):
            return fail("replacement must be a string")
        if len(replacement) > BULK_REWRITE_MAX_REPLACEMENT:
            return fail(f"replacement is {len(replacement)} characters, the maximum is "
                        f"{BULK_REWRITE_MAX_REPLACEMENT}")
        if not self.store.supports_maintenance:
            return fail("bulk_rewrite only supported on SQLite-based stores")
        try:
            max_affected = max(1, min(int(max_affected), BULK_REWRITE_MAX_AFFECTED))
            preview_chars = max(40, min(int(preview_chars), 500))
        except (TypeError, ValueError):
            return fail("max_affected and preview_chars must be integers")

        try:
            with self.store.dry_run() if dry_run else nullcontext():
                rows = self.store.find_memories_by_content(
                    self.namespace, project=project, tags=tags,
                    contains=None if use_regex else pattern,
                )
        except DryRunRefused as e:
            return fail(str(e))
        old_by_id = {r["id"]: r["content"] or "" for r in rows}

        def too_many(count, matched):
            return {**fail(f"Would modify {count} memories, exceeds "
                           f"max_affected={max_affected} (hard maximum "
                           f"{BULK_REWRITE_MAX_AFFECTED}). Tighten filters or "
                           "raise max_affected explicitly."), "matched": matched}

        def too_large(matched):
            return {**fail("the rewritten texts would exceed "
                           f"{BULK_REWRITE_MAX_OUTPUT} characters in total; shorten the "
                           "replacement or tighten the filters"), "matched": matched}

        if use_regex:
            try:
                scan = _regex_rewrite(pattern, replacement, rows, _env_int(
                    "MNEMOS_BULK_REWRITE_TIMEOUT", BULK_REWRITE_TIMEOUT, 1, 600),
                    max_rows=max_affected, max_output=BULK_REWRITE_MAX_OUTPUT)
            except TimeoutError:
                return fail("regex scan timed out (catastrophic backtracking?); "
                            "simplify the pattern")
            if "error" in scan:
                return fail(scan["error"])
            matched = len(scan["matched"])
            if scan["over"] == "rows":
                return too_many(f"up to {matched}", matched)
            if scan["over"]:
                return too_large(matched)
            new_by_id = {mid: new for mid, new in scan["changes"]}
        else:
            replacement = replacement.replace("\x00", "")
            counts = {mid: n for mid, c in old_by_id.items() if (n := c.count(pattern))}
            matched = len(counts)
            if pattern == replacement:
                counts = {}
            if len(counts) > max_affected:
                return too_many(len(counts), matched)
            growth = len(replacement) - len(pattern)
            if sum(len(old_by_id[mid]) + n * growth
                   for mid, n in counts.items()) > BULK_REWRITE_MAX_OUTPUT:
                return too_large(matched)
            new_by_id = {mid: old_by_id[mid].replace(pattern, replacement).replace("\x00", "")
                         for mid in counts}

        ids = sorted(new_by_id)
        blanked = [mid for mid in ids if not new_by_id[mid].strip()]
        if blanked and not allow_blank:
            return {**fail(f"the rewrite would leave {len(blanked)} memories empty "
                           f"(ids {blanked[:20]}); pass allow_blank=true if that is "
                           "really intended"), "matched": matched}

        changes = [{
            "id": mid,
            "before": self._match_snippet(old_by_id[mid], "" if use_regex else pattern,
                                          preview_chars),
            "after": self._match_snippet(new_by_id[mid], replacement.replace("\x00", ""),
                                         preview_chars),
            "diff_chars": len(new_by_id[mid]) - len(old_by_id[mid]),
        } for mid in ids]
        binding = hashlib.sha256(json.dumps(
            [self.namespace, pattern, replacement, project or None, tags or None,
             bool(use_regex), bool(allow_blank)]).encode()).hexdigest()
        rows_digest = hashlib.sha256(json.dumps(
            [[mid, old_by_id[mid]] for mid in ids]).encode()).hexdigest()
        result = {"matched": matched, "affected": len(ids), "changes": changes,
                  "dry_run": bool(dry_run)}

        if dry_run:
            if ids:
                result["confirm_token"] = self._issue_rewrite_token(binding, rows_digest)
                result["confirm_expires_in"] = BULK_REWRITE_TOKEN_TTL
            return result

        grant = self._take_rewrite_token(confirm_token)
        if grant is None:
            return fail("a write needs the confirm_token of a dry run of the same "
                        "arguments made in the last "
                        f"{BULK_REWRITE_TOKEN_TTL} s; tokens are single-use")
        if grant["binding"] != binding:
            return fail("arguments differ from the dry run that issued this token; "
                        "dry-run again")
        if grant["rows"] != rows_digest:
            return fail("the matched memories changed since the dry run; dry-run again")
        if not ids:
            result["affected"] = 0
            return result

        mems = self.store.get_memories_by_ids(ids)
        texts = [prep_memory_text(mems[mid].project, new_by_id[mid], mems[mid].tags,
                                  mem_type=mems[mid].type, layer=mems[mid].layer)
                 for mid in ids]
        vectors = embed(texts, prefix="passage") or []
        op_id = _new_op_id()
        try:
            written = self.store.apply_memory_changes([{
                "id": mid,
                "fields": {"content": new_by_id[mid]},
                "expect": {"content": old_by_id[mid]},
                "embedding": vectors[i] if i < len(vectors) and vectors[i] else None,
                "text_hash": embed_text_hash(texts[i]) if i < len(vectors) else None,
            } for i, mid in enumerate(ids)], op_id, "bulk_rewrite")
        except ValueError as e:
            return fail(f"{e}; nothing was written, dry-run again")
        result["affected"] = written
        result["op_id"] = op_id
        result["undo"] = f"mnemos undo {op_id}"
        if len(vectors) != len(ids):
            result["warning"] = ("content changed but re-embedding failed; vectors "
                                 "are stale until the next embed sync")
        return result

    def _issue_rewrite_token(self, binding, rows_digest):
        token = secrets.token_urlsafe(24)
        now = time.monotonic()
        with self._tokens_lock:
            for key in [k for k, v in self._rewrite_tokens.items() if v["expires"] < now]:
                del self._rewrite_tokens[key]
            self._rewrite_tokens[token] = {"binding": binding, "rows": rows_digest,
                                           "expires": now + BULK_REWRITE_TOKEN_TTL}
            while len(self._rewrite_tokens) > 64:
                self._rewrite_tokens.popitem(last=False)
        return token

    def _take_rewrite_token(self, token):
        if not isinstance(token, str) or not token:
            return None
        with self._tokens_lock:
            grant = self._rewrite_tokens.pop(token, None)
        if grant is None or grant["expires"] < time.monotonic():
            return None
        return grant

    # --- History / undo (v10.45.0) ---

    def history(self, op_id: Optional[str] = None, memory_id: Optional[int] = None,
                limit: int = 200) -> list:
        """Recorded previous values, newest first, in this namespace."""
        if not getattr(self.store, "supports_history", False):
            return []
        return self.store.get_history(op_id=op_id, memory_id=memory_id, limit=limit)

    def undo(self, op_id: str, force: bool = False) -> dict:
        """Restore the values an operation (update, bulk_rewrite,
        series-evolves, a Nyx merge, verdict or access decay, or an earlier
        undo) overwrote, in one transaction. Undoing a merge restores the
        sources with their links and archives the merged memory; the cycle
        does not merge the same sources again. Undoing a verdict replaces its
        link with contradiction-cleared, so the pair is not judged again.

        Refused when a touched field no longer holds the value the operation
        wrote, i.e. something changed it since, unless force=True. The undo
        is itself recorded and can be undone with the op_id it returns."""
        if not getattr(self.store, "supports_history", False):
            return {"error": "this store keeps no history"}
        if not isinstance(op_id, str) or not op_id.strip():
            return {"error": "undo needs an operation id (see `mnemos history`)"}
        rows = self.store.get_history(op_id=op_id, limit=1000000)
        if not rows:
            return {"error": f"no history for operation {op_id!r} in namespace {self.namespace!r}"}
        per, links = {}, {}
        for r in reversed(rows):
            if r["field"] == "links":
                before, after = (json.loads(r[k] or "[]") for k in ("old_value", "new_value"))
                if r["operation"] in ("nyx-superseded", "nyx-evolved"):
                    before += [[s, t, "contradiction-cleared", 0.1] for s, t, *_ in after]
                links[r["memory_id"]] = (after, before)
                continue
            fields = per.setdefault(r["memory_id"], {})
            if r["field"] in fields:
                fields[r["field"]] = (fields[r["field"]][0], r["new_value"])
            else:
                fields[r["field"]] = (r["old_value"], r["new_value"])
        if rows[0]["operation"] == "nyx-merge" and not force:
            edited = [mid for mid, fields in per.items()
                      if fields.get("status", ("",))[0] == "archived"
                      and any(h["field"] == "content" and h["id"] > rows[0]["id"]
                              for h in self.store.get_history(memory_id=mid, limit=1000000))]
            if edited:
                return {"error": f"merged memories {edited} were edited since the merge and would "
                                 "be archived with the edit; nothing was restored (force=True "
                                 "overrides)"}
        mems = self.store.get_memories_by_ids(list(per))
        missing = sorted(set(per) - set(mems))
        if missing:
            return {"error": f"memories {missing} no longer exist in this namespace"}
        changes, texts = [], []
        for mid, fields in per.items():
            restore = {f: old for f, (old, _new) in fields.items()}
            change = {"id": mid, "fields": restore}
            if not force:
                change["expect"] = {f: new for f, (_old, new) in fields.items()}
            if (any(f in restore for f in ("project", "content", "tags", "type", "layer"))
                    or ("status" in restore
                        and not self.store.vector_ready_for(mid, restore["status"]))):
                merged = {**mems[mid].to_dict(), **restore}
                texts.append((len(changes), prep_memory_text(
                    merged.get("project", ""), merged.get("content", ""),
                    merged.get("tags", ""), mem_type=merged.get("type", ""),
                    layer=merged.get("layer", ""))))
            changes.append(change)
        vectors = embed([t for _, t in texts], prefix="passage") if texts else []
        for (i, text), vec in zip(texts, vectors):
            if vec:
                changes[i]["embedding"] = vec
                changes[i]["text_hash"] = embed_text_hash(text)
        new_op = _new_op_id()
        try:
            written = self.store.apply_memory_changes(changes, new_op, f"undo:{op_id}",
                                                      links=links)
        except ValueError as e:
            return {"error": f"{e}; nothing was restored (force=True overrides)"}
        result = {"undone": op_id, "op_id": new_op, "memories": written,
                  "ids": sorted(per)}
        if texts and len(vectors) != len(texts):
            result["warning"] = ("content restored but re-embedding failed; vectors "
                                 "are stale until the next embed sync")
        return result

    def list_tags(self, project=None, min_count=1, order_by="count",
                  limit=500) -> list:
        """List unique tags across active memories with usage counts.

        Useful for discovering existing tagging conventions before
        creating new tags, preventing tag drift ("authoritative" vs
        "canonical" vs "verified" for the same concept).
        """
        return self.store.list_tags(
            namespace=self.namespace, project=project,
            min_count=min_count, order_by=order_by, limit=limit,
        )

    # --- Briefing / digest / map / health ---

    @staticmethod
    def _briefing_line(content: str, max_chars: int = 160) -> str:
        """Truncate a memory's first line for briefing with a natural boundary
        and an ellipsis marker.

        Prefers sentence-ending punctuation ('. ', '! ', '? ') over clause
        boundaries ('; ', ', ') over word boundaries, and always appends
        ' …' when truncation occurred. Previously, raw [:180] slicing left
        fragments like '... we don\\'t' that read as mid-sentence even when
        they happened to land on a word boundary.
        """
        line = (content or "").split("\n")[0].strip()
        if len(line) <= max_chars:
            return line
        cut = line[:max_chars]
        min_cut = max_chars // 3
        for sep in (". ", "! ", "? "):
            pos = cut.rfind(sep)
            if pos > min_cut:
                return cut[:pos + 1] + " …"
        for sep in ("; ", ", "):
            pos = cut.rfind(sep)
            if pos > min_cut:
                return cut[:pos] + " …"
        pos = cut.rfind(" ")
        if pos > min_cut:
            return cut[:pos] + " …"
        return cut + "…"

    def briefing(self, project: Optional[str] = None, budget_chars: int = 1300,
                 valid_only: bool = True) -> str:
        """Compact session-start briefing of top memories by importance + recency.

        Returns a markdown string fitting roughly `budget_chars` characters.
        Designed to be injected into AI session context (~370 tokens at default).
        Per-entry truncation uses sentence-aware boundaries with an ellipsis
        marker so lines that got cut off read cleanly rather than dangling
        mid-sentence. Only currently valid memories by default, like search;
        valid_only=False includes expired and not-yet-valid ones.
        """
        rows = self.store.get_briefing_memories(
            self.namespace, project=project, limit=30, valid_only=valid_only)

        lines = []
        used = 0
        header = f"# Mnemos briefing ({self.namespace})\n\n"
        used += len(header)
        for r in rows:
            line = f"- [{r['project']}] {self._briefing_line(r['content'])}\n"
            if used + len(line) > budget_chars:
                break
            lines.append(line)
            used += len(line)
        return header + "".join(lines)

    def digest(self, days: int = 7, project: Optional[str] = None) -> list:
        """Recent memories from the last N days."""
        return self.store.get_digest_memories(
            self.namespace, days=days, project=project, limit=100)

    def map(self) -> dict:
        """Compact topic index: count by project/subcategory."""
        rows = self.store.get_project_map(self.namespace)
        result = {}
        for r in rows:
            project, sub, n = r["project"], r["subcategory"], r["n"]
            if project not in result:
                result[project] = {"total": 0, "subcategories": {}}
            result[project]["total"] += n
            if sub:
                result[project]["subcategories"][sub] = n
        return result

    def reindex_archived(self, batch_size: int = 128, rebuild: bool = False,
                         all_namespaces: bool = False) -> dict:
        """Backfill the tier-2 archived vector index (v10.7.0).

        Embeds every archived memory that has no vector in embed_vec_arch yet
        and stores it in the archived index, so tier-2 recall (expand_merged)
        can reach originals that consolidation archived and stripped of their
        primary-index vectors. Idempotent: re-running only embeds what is still
        missing.

        rebuild=True re-embeds every archived memory of this namespace instead,
        recreating the index first when its width changed (see
        _rebuild_vectors for what that means for other namespaces). Backfill alone cannot repair a model or
        dimension switch: after one, every archived row still HAS a vector,
        just in the wrong geometry, so there is nothing "missing" to fill.
        `mnemos reembed` does the same for both indexes.
        """
        if rebuild and self.store.supports_maintenance:
            from .embed import probe
            problem = probe()
            if problem:
                return {"error": f"nothing was changed: {problem}"}
            result = self._rebuild_vectors(("archived",), batch_size, all_namespaces)
            if "error" not in result:
                result["archived_index_size"] = self.store.archived_embed_count()
            return result
        if not hasattr(self.store, "archived_missing_embeddings"):
            return {"error": "tier-2 index only supported on SQLite-based stores"}
        missing = self.store.archived_missing_embeddings(namespace=self.namespace)
        # Legacy pass (v10.24.0): rows whose tier-2 meta carries a pre-v10.6
        # truncated hash were also embedded under a pre-canonical formula, so
        # they get re-embedded, not just re-hashed.
        legacy = (self.store.archived_legacy_hash_rows(namespace=self.namespace)
                  if hasattr(self.store, "archived_legacy_hash_rows") else [])
        pending = len(missing)
        done = legacy_done = 0
        for batch_src, is_legacy in ((missing, False), (legacy, True)):
            for i in range(0, len(batch_src), batch_size):
                batch = batch_src[i:i + batch_size]
                texts = [
                    prep_memory_text(m.project, m.content, m.tags or "",
                                     mem_type=m.type, layer=m.layer)
                    for m in batch
                ]
                vecs = embed(texts, prefix="passage")
                for m, text, v in zip(batch, texts, vecs):
                    if v:
                        self.store._store_archived_embedding(m.id, v, embed_text_hash(text))
                        if is_legacy:
                            legacy_done += 1
                        else:
                            done += 1
        return {
            "archived_pending_before": pending,
            "embedded_now": done,
            "legacy_pending_before": len(legacy),
            "legacy_reembedded": legacy_done,
            "archived_index_size": self.store.archived_embed_count(),
        }

    @_dry_run_changes_nothing
    def embed_fill(self, limit: Optional[int] = None, dry_run: bool = False) -> dict:
        """Backfill vectors for active memories that have none.

        The store path deliberately keeps a memory when embedding fails
        (availability over consistency), which used to be a one-way door:
        reindex-archived only covers the tier-2 index and doctor pointed at
        this command before it existed. Missing vectors here are exactly the
        rows embed_status reports as `missing`.
        """
        if not self.store.supports_maintenance:
            return {"error": "embed-fill requires a SQLite-based store"}
        rows = self.store.get_unembedded_memories(
            self.namespace, limit=limit)
        filled = failed = 0
        for r in rows:
            if dry_run:
                continue
            text = prep_memory_text(
                r["project"], r["content"], r["tags"] or "",
                mem_type=r["type"] or "", layer=r["layer"] or "",
            )
            vecs = embed([text], prefix="passage")
            if vecs and vecs[0]:
                self.store._store_embedding(
                    r["id"], vecs[0], text_hash=embed_text_hash(text))
                filled += 1
            else:
                failed += 1
        return {"missing": len(rows), "filled": filled, "failed": failed,
                "dry_run": dry_run}

    @_dry_run_changes_nothing
    def reembed(self, batch_size: int = 64, backup: bool = True,
                dry_run: bool = False, all_namespaces: bool = False) -> dict:
        """Re-embed this namespace, active and archived, under the current model.

        embed-fill only covers rows with NO vector, so it cannot repair a model
        or dimension change: the existing vectors are present, just produced by
        a different encoder. That is the case this exists for. Vectors are
        replaced in place; when the width changed the vec0 tables are recreated,
        search is FTS-only until they are refilled, and a store with several
        namespaces needs all_namespaces=True. Takes a backup first unless told
        not to.
        """
        if not self.store.supports_maintenance:
            return {"error": "reembed requires a SQLite-based store"}
        # EFFECTIVE config on both sides, never the raw constants: the store
        # may be pinned (v10.30.0), and dropping the index at the constants'
        # width while embed() fills at the pinned width would empty the index
        # and then have every insert rejected. Field-review catch, v10.33.0.
        # Consequence: a bare `mnemos reembed` on a pinned store rebuilds IN
        # PLACE under the pinned model; to migrate, export MNEMOS_EMBED_MODEL
        # and MNEMOS_EMBED_DIMS explicitly (env outranks the pin).
        from .embed import effective_model, effective_dims

        current = self.store.get_vec_dims()
        result = {"model": effective_model(), "target_dims": effective_dims(),
                  "previous_dims": current, "dry_run": dry_run}
        if dry_run:
            others = [n for n in self.store.namespaces() if n != self.namespace]
            result["would_reembed"] = sum(
                self.store.count_active(n)
                for n in [self.namespace] + (others if all_namespaces else []))
            if (others and not all_namespaces
                    and effective_dims() not in (None, current)):
                result["warning"] = ("the width changes and the store holds other namespaces: "
                                     "the run is refused without --all-namespaces")
            return result

        # Refuse before anything is dropped: with a model fastembed cannot
        # load, embed() returns [] and the reset below would leave the store
        # without a single vector.
        from .embed import probe
        problem = probe()
        if problem:
            result["error"] = f"nothing was changed: {problem}"
            return result

        result.update(self._rebuild_vectors(
            ("active", "archived"), batch_size, all_namespaces, backup=backup))
        return result

    def _rebuild_vectors(self, tiers, batch_size, all_namespaces, backup=False) -> dict:
        """Re-embed the given index tiers under the effective model.

        Both vec0 tables are shared by every namespace. At an unchanged width
        each vector is replaced in place, for this namespace only unless
        all_namespaces. A width change can only be made by recreating the
        table, which drops every namespace's vectors, so with several
        namespaces in the store it is refused unless all of them are refilled.
        """
        from .embed import effective_dims
        dims = effective_dims()
        width = {"active": self.store.get_vec_dims, "archived": self.store.get_arch_vec_dims}
        reset = {"active": self.store.reset_vec_index, "archived": self.store.reset_arch_vec_index}
        recreate = [t for t in tiers if width[t]() != dims]
        others = [n for n in self.store.namespaces() if n != self.namespace]
        if recreate and others and not all_namespaces:
            return {"error": (
                f"nothing was changed: the {' and '.join(recreate)} index must be recreated at "
                f"{dims} dimensions, which drops the vectors of every namespace, and this store "
                f"also holds {len(others)} other namespace(s): {', '.join(others)}. "
                "Run again with --all-namespaces to rebuild all of them.")}

        result = {}
        if backup:
            dest = f"{self.store.db_path}.pre-reembed-{time.strftime('%Y%m%d-%H%M%S')}"
            result["backup"] = self.store.backup(dest)
        for tier in recreate:
            reset[tier](dims)

        namespaces = [self.namespace] + (others if all_namespaces else [])
        result["namespaces"] = namespaces
        for tier in tiers:
            done = failed = 0
            for namespace in namespaces:
                # One store object throughout: opening another one adopts its
                # embedder settings from the half-rebuilt index.
                put = (self.store._store_embedding if tier == "active"
                       else self.store._store_archived_embedding)
                ids = self.store.get_memory_ids(namespace, tier)
                for i in range(0, len(ids), batch_size):
                    batch = ids[i:i + batch_size]
                    rows = self.store.get_embed_inputs(batch, tier)
                    texts = {mid: prep_memory_text(
                        r["project"], r["content"], r["tags"] or "",
                        mem_type=r["type"], layer=r["layer"]) for mid, r in rows.items()}
                    vecs = dict(zip(texts, embed(list(texts.values()), prefix="passage") or []))
                    # A memory edited or archived meanwhile got its vector from
                    # that write; this one belongs to the old text.
                    now = self.store.get_embed_inputs(batch, tier)
                    for mid, text in texts.items():
                        if now.get(mid) != rows[mid]:
                            continue
                        if vecs.get(mid):
                            put(mid, vecs[mid], text_hash=embed_text_hash(text))
                            done += 1
                        else:
                            failed += 1
            key = "reembedded" if tier == "active" else "archived_reembedded"
            result[key] = done
            result["failed"] = result.get("failed", 0) + failed
        if result["failed"]:
            result["failed_note"] = (
                "memories that failed keep their previous vector if they had one, possibly from "
                "another model; run this again, embed-fill only covers those without a vector")
        if others and not all_namespaces:
            from .embed import embed_model_id
            foreign = sum(r["count"] for r in self.store.get_vector_provenance()
                          if r["model"] and r["model"] != embed_model_id())
            if foreign:
                result["warning"] = (
                    f"{foreign} vectors in other namespaces were made by another model; "
                    "run with --all-namespaces after a model change")
        return result

    def embed_status(self) -> dict:
        """Embedding coverage report."""
        if not self.store.supports_maintenance:
            return {"error": "embed status only supported on SQLite-based stores"}
        return self.store.get_embed_coverage(self.namespace)

    def doctor(self, migrate: bool = False) -> dict:
        """_doctor() on the store as it is. Without migrate nothing on disk
        changes: a store with an older schema is reported and not migrated."""
        if migrate or not self.store.supports_maintenance:
            return self._doctor(migrate)
        try:
            with self.store.dry_run():
                return self._doctor(False)
        except DryRunRefused as e:
            issue = (f"The store has an older schema and lacks {', '.join(e.missing)}. Nothing was "
                     "changed and no other check ran. Run `mnemos doctor --migrate` to back it up "
                     "and migrate it") if e.missing else (
                f"There is no store at {self.store.db_path}; nothing was created. MNEMOS_DB is "
                "probably pointing at the wrong file, unless this is a brand-new store")
        except sqlite3.OperationalError as e:
            if describe_db_error(e) == str(e):
                raise
            issue = f"Health check failed: {describe_db_error(e)}"
        return {"namespace": self.namespace, "checks": [], "issues": [issue],
                "migrations_applied": [], "status": "issues_detected"}

    def _doctor(self, migrate) -> dict:
        """Health check + optional self-repair. Sanity-checks the store and
        reports issues; when `migrate=True`, safely applies migrations for
        detected schema drift with an automatic pre-migration DB backup.

        Migrations are safe and reversible:
          - Missing columns in `memories` → ALTER TABLE ADD COLUMN with
            documented defaults (idempotent, triggered by init_schema
            backfill in v10.3.4+, doctor --migrate just re-runs it)
          - Missing `namespace` index → CREATE INDEX
          - Missing `retrieval_log` / `tool_usage` / `consolidation_log` /
            `nyx_state` tables → CREATE TABLE from current schema
        Never drops data. Backup path is returned in the report so callers
        can roll back.
        """
        if not self.store.supports_maintenance:
            return {"error": "doctor only supported on SQLite-based stores"}
        report = {"namespace": self.namespace, "checks": [], "issues": [],
                  "migrations_applied": []}

        def step_failed(step, e):
            self.store.abandon_transaction()
            report["issues"].append(f"{step}: {describe_db_error(e)}")

        try:
            report = self.store.health_check(self.namespace, migrate=migrate)
        except sqlite3.OperationalError as e:
            if describe_db_error(e) == str(e):
                self.store.abandon_transaction()
                raise
            step_failed("Health check failed", e)
            report["status"] = "issues_detected"
            return report
        if "status" in report:
            return report

        # --- Embedding coverage ---
        # Guarded: embed_status queries embed_meta columns, and schema drift
        # there (the exact condition doctor exists to diagnose) must surface
        # as a reported issue, not kill the whole health check.
        try:
            cov = self.embed_status()
        except Exception as e:
            step_failed("Embedding coverage check failed", e)
            cov = {"missing": 0, "embedded": "unknown"}
        if cov.get("missing", 0) > 0:
            report["issues"].append(
                f"{cov['missing']} active memories without embeddings ({cov['coverage']:.0%} coverage)"
            )
            # Note: doctor --migrate does NOT auto-embed missing memories;
            # embedding cost/time is caller-controlled. Document as pending.
            if migrate:
                report["checks"].append(
                    "Embedding backfill skipped (runtime cost; use `mnemos embed-fill` "
                    "or call store_memory on affected rows to trigger re-embed)"
                )
        else:
            report["checks"].append(f"Embeddings: 100% coverage ({cov.get('embedded', 0)} vectors)")

        # --- Content/vector coherence (v10.19.0) ---
        # _store_embedding records text_hash "so staleness is detectable
        # later"; this is the later. Re-deriving each active memory's
        # embed-text hash from current content catches silent divergence:
        # content mutated without a re-embed (direct SQL writes bypassing
        # the API, or a write-path bug), which retrieval cannot see and
        # which no other check covers. Near-total mismatch means the
        # embed-text FORMAT changed between versions, not row corruption,
        # and is reported as such.
        try:
            coherence = self.store.get_coherence_mismatches(self.namespace)
            checkable = coherence["checkable"]
            mismatched = coherence["mismatched_ids"]
            if not mismatched:
                report["checks"].append(
                    f"Content/vector coherence: {checkable} active memories verified")
            elif checkable >= 20 and len(mismatched) > checkable * 0.9:
                # Ratio semantics need a population; on tiny stores a single
                # tampered row is 100% and must be treated as tampering.
                report["issues"].append(
                    f"Content/vector coherence: {len(mismatched)}/{checkable} "
                    "mismatched. Near-total mismatch means the embed-text "
                    "format changed across versions; re-embed the store "
                    "rather than treating rows as corrupted")
            else:
                report["issues"].append(
                    f"Content/vector coherence: {len(mismatched)} active "
                    f"memories whose content no longer matches their stored "
                    f"embedding (ids {mismatched[:10]}"
                    f"{'...' if len(mismatched) > 10 else ''}): content was "
                    "changed without a re-embed")
                if migrate:
                    repaired = self.store.reembed_mismatched(
                        self.namespace, mismatched)
                    report["migrations_applied"].append(
                        f"re-embedded {repaired}/{len(mismatched)} "
                        "hash-mismatched memories")
        except Exception as e:
            step_failed("Coherence check failed", e)

        # --- Vector model provenance ---
        # A different-dims model fails loudly at insert; a same-dims swap is
        # the dangerous case: old and new vectors coexist and every KNN
        # comparison is silently meaningless. NULL model rows predate
        # provenance tracking and are reported as a check, not an issue.
        try:
            from .embed import embed_model_id
            current = embed_model_id()
            rows = self.store.get_vector_provenance()
            foreign = [(r["model"], r["count"]) for r in rows
                       if r["model"] and r["model"] != current]
            untracked = sum(r["count"] for r in rows if not r["model"])
            if foreign:
                report["issues"].append(
                    "Mixed vector provenance: "
                    + ", ".join(f"{n} vectors from '{m}'" for m, n in foreign)
                    + f" alongside current model '{current}'. "
                    "Same-index vectors from different models make KNN "
                    "results meaningless; rebuild with `mnemos reembed` "
                    "(embed-fill only covers rows that have no vector at all)."
                )
            elif untracked:
                report["checks"].append(
                    f"Vector provenance: {untracked} vectors predate model "
                    "tracking (assumed current model)"
                )
            else:
                report["checks"].append("Vector provenance: consistent")
        except Exception as e:
            step_failed("Provenance check failed", e)

        # --- Store-pinned embedder ---
        # Adoption is deliberately quiet at runtime but must be visible here,
        # otherwise "why is this store not using the model I configured" has
        # no answer anywhere.
        try:
            adopted = getattr(self.store, "_embed_adoption", None) or {}
            if adopted:
                msg = ("Embedder pinned to this store's existing vectors: "
                       + ", ".join(f"{k} {old} -> {new}"
                                   for k, (old, new) in adopted.items()))
                msg += (". A bare `mnemos reembed` rebuilds IN PLACE under "
                        "the pinned model; to migrate to the default, export "
                        "MNEMOS_EMBED_MODEL and MNEMOS_EMBED_DIMS explicitly "
                        "and then run `mnemos reembed`.")
                report["checks"].append(msg)
        except Exception as e:
            step_failed("Embedder pinning check failed", e)

        # --- Mojibake (UTF-8 decoded as Latin-1 at ingestion) ---
        # Damaged operators are invisible to the CML map (it looks for the
        # real characters) and embed as meaningless tokens on every model.
        # Repair is the deterministic codec inverse, applied only when the
        # round-trip is provably clean, and only under --migrate, which is
        # doctor's existing consent gate for data-touching fixes. A repair
        # changes the canonical embed text, so the memory is re-embedded in
        # the same step.
        try:
            from .language import has_mojibake, repair_mojibake
            rows = self.store.iter_all_contents(self.namespace,
                                                 with_lock=True)
            damaged = [(mid, c, status, lock) for mid, c, status, lock in rows
                       if has_mojibake(c)]
            locked = [t for t in damaged if t[3]]
            damaged = [t for t in damaged if not t[3]]
            if locked:
                # A memory can QUOTE mojibake to document it, and repairing
                # the quote rewrites the evidence into a self-negating
                # memory (field case). consolidation_lock is the existing
                # "do not machine-rewrite this" bit, and repair honors it.
                report["checks"].append(
                    f"Mojibake in {len(locked)} consolidation-locked "
                    "memories (" + ", ".join(f"#{t[0]}" for t in locked[:5])
                    + "); left untouched. Locked memories are assumed to "
                    "quote the damage deliberately.")
            if damaged:
                if not migrate:
                    report["issues"].append(
                        f"{len(damaged)} memories contain mojibake "
                        "(UTF-8 decoded as Latin-1 at ingestion; ids "
                        + ", ".join(f"#{m}" for m, *_ in damaged[:8])
                        + ("..." if len(damaged) > 8 else "")
                        + "). CML operators inside them are invisible to the "
                        "operator map. Run `mnemos doctor --migrate` to apply "
                        "the reversible codec repair and re-embed them.")
                else:
                    fixed = failed = 0
                    for mid, c, _status, _lock in damaged:
                        repaired, changed = repair_mojibake(c)
                        if not changed:
                            failed += 1
                            continue
                        self.update(mid, content=repaired)
                        fixed += 1
                    report["migrations_applied"].append(
                        f"repaired mojibake in {fixed} memories"
                        + (f" ({failed} did not round-trip cleanly and were "
                           "left for manual review)" if failed else ""))
        except Exception as e:
            step_failed("Mojibake check failed", e)

        # --- Store-declared reranker ---
        try:
            adopted_rr = getattr(self.store, "_reranker_adoption", None)
            if adopted_rr:
                report["checks"].append(
                    f"Reranker: store declares '{adopted_rr[1]}' "
                    f"(default would be '{adopted_rr[0]}'); adopted. "
                    "Explicit MNEMOS_RERANKER_MODEL env overrides.")
        except Exception as e:
            step_failed("Reranker declaration check failed", e)

        # --- Language coverage ---
        # An English-only model pair on a non-English store fails silently:
        # nothing errors, retrieval is just quietly mediocre. Same failure
        # shape as a dimension mismatch, same treatment: detect and say so.
        try:
            from .language import scan_contents, is_english_only
            from .embed import effective_model
            from . import constants as _c
            enc_en = is_english_only(effective_model())
            # Rerank disabled means there IS no reranker arm: it cannot be
            # "English-only", it is absent, and only the embedder matters.
            rr_en = (is_english_only(_c.RERANKER_MODEL)
                     if _c.DEFAULT_ENABLE_RERANK else False)
            if enc_en or rr_en:
                affected, total = scan_contents(
                    self.store.sample_contents(self.namespace))
                if total and affected / total > 0.10:
                    both = enc_en and rr_en
                    # Reranker-only used to be a check; promoted to an issue
                    # because it is the exact shape the v10.33.0 default flip
                    # creates on multilingual deployments, and the fix is one
                    # env var.
                    report["issues"].append(
                        f"Language coverage: {affected} of {total} sampled "
                        "memories contain non-English content, but "
                        + (f"both the embedder ({effective_model()}) and the "
                           f"reranker ({_c.RERANKER_MODEL}) are "
                           if both else
                           (f"the embedder ({effective_model()}) is " if enc_en
                            else f"the reranker ({_c.RERANKER_MODEL}) is "))
                        + "English-only. "
                        + ("Non-English retrieval will be degraded on every "
                           "path; use the multilingual tier "
                           "(intfloat/multilingual-e5-large + "
                           "jinaai/jina-reranker-v2-base-multilingual) or the "
                           "mixed tier (English embedder + multilingual "
                           "reranker)." if both else
                           ("Non-English scoring is degraded; run "
                            "`mnemos settings set reranker_model "
                            "jinaai/jina-reranker-v2-base-multilingual` "
                            "so the store itself declares it, reaching every "
                            "launch context (no re-embed needed)." if rr_en else
                            "FTS and the multilingual reranker still cover "
                            "it; workable for a mixed store, not for a "
                            "predominantly non-English one."))
                    )
                else:
                    report["checks"].append(
                        f"Language coverage: {affected}/{total} sampled "
                        "memories non-English; English-only models are fine "
                        "for this store")
        except Exception as e:
            step_failed("Language coverage check failed", e)

        # --- Vector dimensions ---
        # The index width is fixed at creation. If the configured model no
        # longer matches it, every insert is rejected and the store quietly
        # stops gaining vectors while old ones still answer queries.
        try:
            from .embed import effective_dims, effective_model
            stored_dims = self.store.get_vec_dims()
            if stored_dims is None:
                report["checks"].append("Vector index: not created yet")
            elif stored_dims != effective_dims():
                report["issues"].append(
                    f"Vector dimension mismatch: embed_vec is {stored_dims}-wide "
                    f"but {effective_model()} produces {effective_dims()}-dim "
                    "vectors. New vectors are being rejected on insert. Run "
                    "`mnemos reembed` to rebuild the index at the effective "
                    "width, or set MNEMOS_EMBED_DIMS back to "
                    f"{stored_dims} to keep the existing one."
                )
            else:
                report["checks"].append(
                    f"Vector dimensions: {stored_dims} (matches {effective_model()})")

            # Tier-2 archived index width. reembed rebuilds only the ACTIVE
            # index; a tier switch strands the archived vectors at the old
            # width, expand_merged quietly returns nothing for them, and the
            # completeness check below never noticed because it only counts
            # missing rows. Field-reported from the first real tier switch.
            arch_dims = self.store.get_arch_vec_dims()
            if arch_dims is not None and stored_dims is not None                     and arch_dims != stored_dims:
                report["issues"].append(
                    f"Archived vector index is {arch_dims}-wide but the active "
                    f"index is {stored_dims}-wide: tier-2 recall "
                    "(expand_merged) cannot use the archived vectors. Run "
                    "`mnemos reembed` (rebuilds both tiers since v10.34.1)."
                )
            # Width alone misses the dangerous case: a normalization or
            # same-width model change leaves the geometry identical-looking
            # while every archived vector is stale, and counting vectors
            # reports the index "complete". Compare PROVENANCE. Field-
            # reported after archived recall degraded under a green check.
            from .embed import embed_model_id
            arch_foreign = self.store.get_arch_provenance_mismatch(
                embed_model_id())
            if arch_foreign:
                report["issues"].append(
                    f"Archived vector provenance: {arch_foreign} tier-2 "
                    "vectors were built as something other than the current "
                    f"'{embed_model_id()}'. Tier-2 recall is silently "
                    "degraded for them. Run `mnemos reembed` (rebuilds both "
                    "tiers since v10.34.1)."
                )
        except Exception as e:
            step_failed("Dimension check failed", e)

        # --- Archive-side embedding lifecycle (v10.24.0) ---
        # The 2026-07-07 forensic audit found three archive-side drifts the
        # active-side checks never see: embed_meta tables created before the
        # localtime DDL keep a UTC embedded_at default (synchronous embeds
        # then look hours older than their memory's creation), hard deletes
        # used to leave tier-2 rows behind, and consolidation used to archive
        # memories without moving their vectors into the tier-2 index.
        try:
            self.store.check_archive_lifecycle(self.namespace, migrate, report)
        except Exception as e:
            step_failed("Archive-lifecycle check failed", e)

        report["status"] = "healthy" if not report["issues"] else "issues_detected"
        return report

    # CWD → (project, subcategory) heuristic used by prime(). Empty by
    # default; applications with known repo layouts should subclass and
    # override, or pass `cwd_map` at call time. Without this, a bare
    # CWD signal produces a vec query that matches random memories
    # across all projects.
    CWD_PROJECT_MAP: list = []

    @classmethod
    def _resolve_cwd_context(cls, cwd: Optional[str],
                             cwd_map: "Optional[list]" = None):
        """Map a working directory to (project, subcategory, tokens).

        `cwd_map` is a list of (path_prefix, project, subcategory) tuples.
        First matching prefix wins, so more-specific paths should come
        first. Returns (None, None, []) if no mapping matches.
        """
        if not cwd:
            return None, None, []
        mapping = cwd_map if cwd_map is not None else cls.CWD_PROJECT_MAP
        for prefix, proj, subcat in mapping:
            if cwd.startswith(prefix):
                tokens = [proj]
                if subcat:
                    tokens.append(subcat)
                return proj, subcat, tokens
        return None, None, []

    def prime(self, context: str, project: Optional[str] = None,
              limit: int = 5, cwd: Optional[str] = None,
              cwd_map: "Optional[list]" = None) -> list:
        """Surface memories likely relevant to a context string.

        Used by session hooks to inject relevant memories at startup or
        on first user prompt. Lightweight wrapper around hybrid search.

        When `cwd` is provided, the CWD is resolved via `cwd_map` (or
        the class-level `CWD_PROJECT_MAP`) to an inferred project and
        subcategory. The inferred project becomes the exclusive filter
        for results (unless the caller passed an explicit `project`
        that takes precedence), and the project/subcat tokens are
        prepended to the vec query so the semantic anchor is stronger
        than path-token bleed alone.
        """
        # CWD heuristic: infer project/subcategory from the working directory
        cwd_project, _cwd_subcat, cwd_tokens = self._resolve_cwd_context(cwd, cwd_map)
        effective_project = project or cwd_project

        # Augment the context string with CWD-derived tokens if any
        if cwd_tokens:
            augmented = " ".join(cwd_tokens) + (" " + context if context else "")
        else:
            augmented = context

        if not augmented:
            return []
        result = self.search(
            augmented, project=effective_project, limit=limit, search_mode="hybrid",
        )
        return result.get("results", [])

    def consolidate(self, execute: bool = False,
                    phases: "set[int] | None" = None,
                    surge: bool = False,
                    project: "str | None" = None) -> dict:
        """Run the Nyx cycle consolidation. Requires LLM for phases 1-4.

        Phase 5 (Bookkeeping) always runs without LLM. See
        mnemos.consolidation.llm for environment variable configuration.
        """
        from .consolidation import run_nyx_cycle
        return run_nyx_cycle(
            self.store, execute=execute, phases=phases,
            surge=surge, project=project,
        )

    def close(self):
        for view in self._self_views.values():
            view.close()
        self._self_views.clear()
        self.store.close()
