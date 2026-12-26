"""
Nyx Cycle phases for memory consolidation v2.

Six phases modeled after brain sleep consolidation:
  Phase 1: Triage. classify new memories, estimate budget
  Phase 2: Dedup. two-tier merge (tight + topic)
  Phase 3: Weave. cross-category connection detection
  Phase 4: Contradict. temporal evolution detection
  Phase 5: Synthesize. generate novel cross-domain insights
  Phase 6: Bookkeep. decay, cleanup, logging

All phases use whichever LLM is configured via mnemos.consolidation.llm
(any OpenAI-compatible endpoint). Originals are archived, never deleted.
Safety guards preserved.

Dependencies: mnemos.constants, mnemos.embed, mnemos.consolidation.llm,
mnemos.consolidation.prompts
"""

import json
import os
import re
import struct
import time
from collections import defaultdict

import numpy as np

from .prompts import (
    MERGE_SYSTEM, MERGE_SYSTEM_PROSE,
    WEAVE_SYSTEM, CONTRADICT_SYSTEM,
    SYNTHESIS_SYSTEM, SYNTHESIS_SYSTEM_PROSE, TRIAGE_SYSTEM,
)
from ..embed import (embed as fastembed_embed_raw, text_hash, prep_memory_text,
                     embed_model_id)
from ..splitter import (
    split_content, split_is_lossless, needs_split, split_enabled,
    explode_cml_chain,
)
from ..constants import (
    SKIP_IMPORTANCE, MAX_CLUSTER_SIZE,
    FASTEMBED_MODEL, FASTEMBED_DIMS, CML_MODE,
    DEFAULT_NAMESPACE,
    CONTRADICT_MIN_SIM, CONTRADICT_MAX_SIM,
    CONTRADICT_MIN_SIM_EXPLICIT, CONTRADICT_SIM_PERCENTILE,
    CONTRADICT_MIN_CANDIDATES,
    NYX_CONTRADICT_FINDER_DEFAULT, NLI_FINDER_THRESHOLD, NLI_FINDER_MAX_PAIRS,
    TIGHT_THRESHOLD, TOPIC_THRESHOLD, WEAVE_MIN_SIMILARITY, WEAVE_TOP_K,
    NYX_PACKET_SIZE, NORMAL_MAX_CALLS, SURGE_MAX_CALLS, SURGE_THRESHOLD,
    SYNTHESIS_MAX_TOKENS, llm_max_tokens,
    MERGE_ENGINE_DEFAULT, CLUSTER_GATE_DEFAULT, CLUSTER_GATE_TAU,
    CLUSTER_GATE_MAX_LINES, CANDIDACY_DEFAULT, CANDIDACY_TOP_K,
    WEAVE_NOVELTY_TAU, WEAVE_STORE_INSIGHTS, WEAVE_MAX_INSIGHTS,
)
from .mechanical import mechanical_merge_cluster
from .. import nli
from ..core import protection_reason
from ..storage.sqlite_store import (
    move_embedding_to_archive_conn, new_op_id, record_history_conn, write_tx as _write_tx,
    _own_or_joined_tx,
)

# Relations that record what a memory became. They outlive the archiving of
# an endpoint: for an archived memory they are the audit trail.
LINEAGE_RELATIONS = frozenset({"superseded_by", "evolves", "merged_into", "merged-into"})


def _active_namespace():
    """Fallback for direct callers that name no namespace, same resolution as
    the MCP server and CLI. The cycle itself passes its store's namespace:
    `mnemos --self` reads another one than the environment names."""
    return os.environ.get("MNEMOS_NAMESPACE", DEFAULT_NAMESPACE)


def _namespace_of(mem_by_id):
    """The namespace a snapshot was read from."""
    return next((m["namespace"] for m in mem_by_id.values() if m.get("namespace")),
                None) or _active_namespace()


class _Skipped(Exception):
    """A consolidation write that must not happen; carries the reason."""


def _read_row(conn, mid):
    cur = conn.execute("SELECT * FROM memories WHERE id = ?", (mid,))
    row = cur.fetchone()
    return dict(zip([d[0] for d in cur.description], row)) if row else None


_DECISION_FIELDS = ("content", "updated_at")
# updated_at has one-second resolution, so a full snapshot (one that carries
# it) is compared on everything a merge or a verdict depends on.
_SNAPSHOT_FIELDS = _DECISION_FIELDS + (
    "project", "tags", "importance", "verified", "consolidation_lock", "subcategory",
    "type", "valid_from", "valid_until")


def _changed_since(row, snapshot):
    """True when a memory is not the one the snapshot was taken of: gone,
    archived, or edited. Phases 2 and 4 decide on texts read minutes earlier."""
    if row is None or row["status"] != "active":
        return True
    fields = _SNAPSHOT_FIELDS if "updated_at" in snapshot else _DECISION_FIELDS
    return any(k in snapshot and row[k] != snapshot[k] for k in fields)


def _validity_window(mem):
    return mem.get("valid_from") or None, mem.get("valid_until") or None


def _is_current(mem):
    """Same rule as the valid_only search filter."""
    valid_from, valid_until = _validity_window(mem)
    today = time.strftime("%Y-%m-%d")
    return ((valid_until is None or valid_until > today)
            and (valid_from is None or valid_from <= today))


def _merge_prompt():
    """Pick the prose or CML merge prompt based on MNEMOS_CML_MODE."""
    return MERGE_SYSTEM_PROSE if CML_MODE == "off" else MERGE_SYSTEM


def _synthesis_prompt():
    """Pick the prose or CML synthesis prompt based on MNEMOS_CML_MODE."""
    return SYNTHESIS_SYSTEM_PROSE if CML_MODE == "off" else SYNTHESIS_SYSTEM
from .llm import opus_chat, is_configured as llm_is_configured


def fastembed_embed(texts, prefix="passage"):
    """Backwards-compat adapter for the Nyx phase code."""
    if prefix == "search_query":
        prefix = "query"
    return fastembed_embed_raw(texts, prefix=prefix)


def _vec_join_col(conn):
    """Detect whether embed_vec uses 'id' (explicit PK) or 'rowid' (implicit)."""
    import sqlite3 as _sq
    try:
        conn.execute("SELECT id FROM embed_vec LIMIT 0").fetchone()
        return "id"
    except _sq.OperationalError:
        return "rowid"


def archive_memory(conn, mid, tag_suffix=None, history=None):
    """Archive a memory and move its vector into the tier-2 index.

    The single correct way for consolidation to archive: the raw
    status-UPDATE-only path leaked vectors (archived memories invisible to
    tier-2 recall until reindex-archived; 51 gaps found in prod 2026-07-07).
    Joins the caller's transaction; an error in the vector move propagates so
    the caller can roll back. history=(op_id, operation) records the previous
    status and tags in memory_history.
    """
    before = _read_row(conn, mid) if history else None
    if tag_suffix:
        conn.execute(
            "UPDATE memories SET status = 'archived', "
            "updated_at = datetime('now', 'localtime'), "
            "tags = tags || ',' || ? WHERE id = ?",
            (tag_suffix, mid),
        )
    else:
        conn.execute(
            "UPDATE memories SET status = 'archived', "
            "updated_at = datetime('now', 'localtime') WHERE id = ?",
            (mid,),
        )
    move_embedding_to_archive_conn(conn, mid, source_key="memory")
    if before:
        after = _read_row(conn, mid)
        record_history_conn(conn, history[0], history[1], before["namespace"], mid,
                            {k: (before[k], after[k]) for k in ("status", "tags")})


def store_embeddings(conn, tuples, model=None):
    """Bulk-insert embeddings via the SQLite vec extension."""
    import struct as _struct
    join_col = _vec_join_col(conn)
    for source_db, source_id, thash, embedding in tuples:
        # Remove existing embedding for this source_id
        existing = conn.execute(
            "SELECT id FROM embed_meta WHERE source_db = ? AND source_id = ?",
            (source_db, source_id),
        ).fetchone()
        if existing:
            conn.execute(f"DELETE FROM embed_vec WHERE {join_col} = ?", (existing[0],))
            conn.execute(
                "DELETE FROM embed_meta WHERE source_db = ? AND source_id = ?",
                (source_db, source_id),
            )
        cur = conn.execute(
            "INSERT INTO embed_vec(embedding) VALUES (?)",
            (_struct.pack(f"{len(embedding)}f", *embedding),),
        )
        vec_id = cur.lastrowid
        conn.execute(
            "INSERT INTO embed_meta (id, source_db, source_id, text_hash, model) "
            "VALUES (?, ?, ?, ?, ?)",
            (vec_id, source_db, source_id, thash, model),
        )


# All Nyx tunables live in ..constants (single settings surface, v10.15.1):
# TIGHT_THRESHOLD, TOPIC_THRESHOLD, WEAVE_MIN_SIMILARITY, WEAVE_TOP_K,
# NYX_PACKET_SIZE, NORMAL_MAX_CALLS, SURGE_MAX_CALLS, SURGE_THRESHOLD,
# CONTRADICT_MIN_SIM, CONTRADICT_MAX_SIM.


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# =============================================================================
# Shared helpers
# =============================================================================

def load_embeddings(conn, project=None, namespace=None):
    """Load active memory embeddings. Returns (all_embeddings, mergeable_embeddings, mem_by_id).

    Namespace-scoped (v10.20.0): the write side has been namespace-correct
    since v10.6.0, but reads saw every namespace in the DB file, so on a
    multi-tenant deployment Nyx could cluster tenant A's memories with
    tenant B's and archive both under the current namespace. Defaults to
    the active namespace, same resolution as every write path.
    """
    if namespace is None:
        namespace = _active_namespace()
    where = "status = 'active' AND namespace = ?"
    params = [namespace]
    if project:
        where += " AND project = ?"
        params.append(project)

    memories = conn.execute(
        f"SELECT * FROM memories WHERE {where} ORDER BY id", params
    ).fetchall()
    mem_by_id = {m["id"]: dict(m) for m in memories}
    active_ids = set(mem_by_id.keys())

    # Filter out evergreen, high-importance, decision-type, and consolidation-locked
    # from merging. Decisions are authoritative records; merging blends and compresses
    # them (lossy) then archives the originals, so they are woven (linked) but never
    # merged, per the small-memories-that-link design. They stay in all_embeddings so
    # weave/contradict still reach them.
    skip_ids = set()
    for mid, m in mem_by_id.items():
        if m.get("importance", 5) >= SKIP_IMPORTANCE:
            skip_ids.add(mid)
        tags = m.get("tags", "") or ""
        if "evergreen" in tags.lower():
            skip_ids.add(mid)
        if m.get("consolidation_lock"):
            skip_ids.add(mid)
        if m.get("type") == "decision":
            skip_ids.add(mid)
        # A merged memory is current; an expired or future source would come
        # back as a current fact.
        if not _is_current(m):
            skip_ids.add(mid)

    # Load embeddings from vec tables
    meta_rows = conn.execute(
        "SELECT id, source_id FROM embed_meta WHERE source_db = 'memory'"
    ).fetchall()

    embeddings = {}
    # embed_vec may be rowid-keyed (fresh sqlite_store schema) or carry an explicit
    # 'id' PK (legacy v7/v8 DBs). Detect which, exactly as store_embeddings does;
    # hardcoding 'id' crashes ("no such column: id") on every fresh install.
    join_col = _vec_join_col(conn)
    for meta_id, source_id in meta_rows:
        if source_id not in active_ids:
            continue
        row = conn.execute(
            f"SELECT embedding FROM embed_vec WHERE {join_col} = ?", (meta_id,)
        ).fetchone()
        if row and row[0]:
            blob = row[0]
            n_floats = len(blob) // 4
            vec = np.array(struct.unpack(f"{n_floats}f", blob), dtype=np.float32)
            embeddings[source_id] = vec

    # Separate: mergeable (excludes skip_ids) vs all (for weaving/synthesis)
    mergeable = {k: v for k, v in embeddings.items() if k not in skip_ids}

    if skip_ids:
        skipped_with_embeds = len([s for s in skip_ids if s in embeddings])
        log(f"Loaded {len(embeddings)} embeddings ({len(mergeable)} mergeable, "
            f"{skipped_with_embeds} protected)")

    return embeddings, mergeable, mem_by_id


def _is_nyx_generated(mem):
    """Check if a memory was generated by the Nyx cycle."""
    tags = (mem.get("tags") or "").lower()
    return any(t in tags for t in ("synthesized", "nyx-cycle", "bridge"))


def cosine_similarity_matrix(embeddings):
    """Compute pairwise cosine similarity matrix."""
    ids = sorted(embeddings.keys())
    if len(ids) < 2:
        return ids, np.array([])

    matrix = np.stack([embeddings[i] for i in ids])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized = matrix / norms
    sim_matrix = normalized @ normalized.T
    return ids, sim_matrix


def mutual_topk_adjacency(sim_matrix, k):
    """Rank-based pair candidacy: adj[i][j] iff j is in i's top-k nearest
    neighbors AND i is in j's. Immune to the compressed e5 cosine space,
    where absolute thresholds are noise (measured 2026-07-03: 45% of all
    active-pair similarities cleared 0.78).
    """
    n = len(sim_matrix)
    topk = []
    for i in range(n):
        order = sorted((j for j in range(n) if j != i),
                       key=lambda j: sim_matrix[i][j], reverse=True)
        topk.append(set(order[:k]))
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j in topk[i] and i in topk[j]:
                adj[i][j] = adj[j][i] = True
    return adj


def nli_cluster_gate(cluster, mem_by_id, tau=None):
    """Phase-2 admission gate: a member stays only when it shares at least
    one line-level bidirectional-entailment fact with another member.

    Validated on the 2026-07-03 production clusters (weave-bench
    gate_replay): both cosine-built noise clusters dissolve entirely, so
    merges only fire on genuine restatements. Returns the admitted ids;
    fewer than 2 means the cluster dissolves. Gate off or NLI unavailable
    passes the cluster through unchanged (loud log).
    """
    if tau is None:
        tau = CLUSTER_GATE_TAU
    gate_mode = os.environ.get(
        "MNEMOS_CLUSTER_GATE", CLUSTER_GATE_DEFAULT).lower()
    if gate_mode == "off":
        return list(cluster)
    if not nli.is_available():
        log("  Cluster gate: NLI unavailable, passing cluster ungated")
        return list(cluster)

    def head(mid):
        content = mem_by_id.get(mid, {}).get("content", "") or ""
        lines = [ln.strip() for ln in explode_cml_chain(content).split("\n")
                 if ln.strip() and not ln.strip().startswith("---")]
        return "\n".join(lines[:CLUSTER_GATE_MAX_LINES])

    texts = {mid: head(mid) for mid in cluster}
    shares = {mid: False for mid in cluster}
    members = list(cluster)
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            if shares[a] and shares[b]:
                continue
            score = nli.line_max_duplicate(texts[a], texts[b])
            if score is not None and score >= tau:
                shares[a] = shares[b] = True
    return [mid for mid in members if shares[mid]]


def undone_merge_pairs(conn, namespace):
    """Pairs of memories whose merge was undone. The rejection stands: the
    next cycle would otherwise find the same cluster and merge it again."""
    ops = defaultdict(set)
    for op_id, mid in conn.execute(
            "SELECT m.op_id, m.memory_id FROM memory_history m "
            "WHERE m.namespace = ? AND m.operation = 'nyx-merge' AND m.field = 'status' "
            "AND m.new_value = 'archived' AND EXISTS (SELECT 1 FROM memory_history u "
            "WHERE u.namespace = m.namespace AND u.operation = 'undo:' || m.op_id)",
            (namespace,)).fetchall():
        ops[op_id].add(mid)
    return {(a, b) for members in ops.values() for a in members for b in members if a < b}


def find_clusters(ids, sim_matrix, threshold, mem_by_id, max_clusters=50,
                  enforce_project_boundary=True, candidacy=None, top_k=None,
                  excluded_pairs=frozenset()):
    """Complete-linkage agglomerative clustering.

    candidacy 'mutual-topk' (default) builds pair candidacy from mutual
    top-k neighbor rank instead of the absolute threshold; a 0.5 cosine
    floor only guards degenerate cases. candidacy 'threshold' is the
    legacy absolute-cutoff behavior. Returns list of [memory_id, ...]
    clusters.
    """
    n = len(ids)
    if n < 2:
        return []

    if candidacy is None:
        candidacy = os.environ.get(
            "MNEMOS_CANDIDACY", CANDIDACY_DEFAULT).lower()
    mutual = None
    if candidacy == "mutual-topk":
        mutual = mutual_topk_adjacency(
            sim_matrix, top_k if top_k is not None else CANDIDACY_TOP_K)
        threshold = 0.5  # sanity floor only; rank decides candidacy

    # Build adjacency
    adj = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i][j] >= threshold:
                if mutual is not None and not mutual[i][j]:
                    continue
                if (ids[i], ids[j]) in excluded_pairs:
                    continue
                if enforce_project_boundary and mem_by_id:
                    pi = mem_by_id.get(ids[i], {}).get("project")
                    pj = mem_by_id.get(ids[j], {}).get("project")
                    if pi != pj:
                        continue
                if mem_by_id and (_validity_window(mem_by_id.get(ids[i], {}))
                                  != _validity_window(mem_by_id.get(ids[j], {}))):
                    continue
                adj[i][j] = adj[j][i] = True

    # Greedy complete-linkage clique finding
    used = set()
    clusters = []

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i][j]:
                pairs.append((sim_matrix[i][j], i, j))
    pairs.sort(reverse=True)

    for _, seed_i, seed_j in pairs:
        if seed_i in used or seed_j in used:
            continue

        cluster = {seed_i, seed_j}
        for k in range(n):
            if k in used or k in cluster:
                continue
            if len(cluster) >= MAX_CLUSTER_SIZE:
                break
            if all(adj[k][m] for m in cluster):
                cluster.add(k)

        if len(cluster) >= 2:
            cluster_ids = sorted(ids[i] for i in cluster)
            # Skip clusters that are entirely nyx-generated or consolidated (anti-churn)
            if mem_by_id:
                has_original = any(
                    not _is_nyx_generated(mem_by_id.get(mid, {}))
                    and "consolidated" not in (mem_by_id.get(mid, {}).get("tags", "") or "")
                    for mid in cluster_ids
                )
                if not has_original:
                    continue
            clusters.append(cluster_ids)
            used.update(cluster)

    clusters = sorted(clusters, key=lambda c: c[0])
    return clusters[:max_clusters]


_NUMBER_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d+(?:[.,:]\d+)*")
_LABELLED_NUMBER_RE = re.compile(
    r"([^\W\d_]{2,})[\s:=]+(\d{4}-\d{2}-\d{2}|\d+(?:[.,:]\d+)*)")
# A capitalised word that does not open a sentence, line or CML prefix.
_NAME_RE = re.compile(r"(?<=[^\W_] )[^\W\d_a-z][^\W\d_]{2,}|(?<=, )[^\W\d_a-z][^\W\d_]{2,}")
_POLARITY_RE = re.compile(
    r"\b(?:not|never|no|none|without|cannot|only|always|must|inte|aldrig|ej|ingen|inget|inga|"
    r"utan|endast|alltid|måste)\b|n't\b|[✗∅]", re.IGNORECASE)
_CONTENT_WORD_RE = re.compile(r"[^\W\d_]{4,}")
_MERGE_MIN_WORD_COVERAGE = 0.6


def _merge_reply_problem(reply, a, b, prompt_body):
    """Why an LLM merge reply cannot replace its two sources, or None.

    Numbers, names and words that turn a statement around (never, only,
    always) must all be in the reply, none may be new, a number may not move
    to another label, and most of the sources' words must be there. The check
    is lexical: it does not prove the merge right, and it refuses some good
    ones. A refused reply costs length only, the caller concatenates."""
    def numbers(text):
        return set(_NUMBER_RE.findall(text))

    def names(text):
        return {n.lower() for n in _NAME_RE.findall(text)}

    def words(text):
        return set(re.findall(r"[^\W\d_]+", text.lower()))

    def polarity(text):
        return {p.lower() for p in _POLARITY_RE.findall(text)}

    sources = f"{a}\n{b}"
    lost = sorted(numbers(sources) - numbers(reply)) + sorted(names(sources) - words(reply))
    if lost:
        return f"dropped {lost[:5]}"
    added = (sorted(numbers(reply) - numbers(prompt_body))
             + sorted(names(reply) - words(prompt_body)))
    if added:
        return f"added {added[:5]}"
    if polarity(sources) != polarity(reply):
        return f"changed {sorted(polarity(sources) ^ polarity(reply))[:5]}"

    def labelled(text):
        out = defaultdict(set)
        for label, number in _LABELLED_NUMBER_RE.findall(text.lower()):
            out[label].add(number)
        return out

    was, now = labelled(sources), labelled(reply)
    moved = sorted(label for label in now if label in was and not now[label] <= was[label])
    if moved:
        return f"changed the number after {moved[:5]}"
    known = {w.lower() for w in _CONTENT_WORD_RE.findall(sources)}
    if known:
        coverage = len(known & {w.lower() for w in _CONTENT_WORD_RE.findall(reply)}) / len(known)
        if coverage < _MERGE_MIN_WORD_COVERAGE:
            return f"covers {coverage:.0%} of the sources' words"
    return None


def merge_cluster(cluster_ids, mem_by_id):
    """LLM-merge a cluster into a single CML super-memory.

    Clusters of size 2 run a single merge call. Clusters of size 3+ use
    hierarchical pairwise merging: each step merges two inputs into one
    output, which participates as an input at the next level. The LLM
    never sees more than two memories at once, so the "output roughly the
    size of one input" intuition holds even for deep clusters; compounding
    compression at each level is mitigated by MERGE_SYSTEM's size-scaling
    language (no arbitrary-size truncation, growth with cluster size is
    expected).
    """
    items = []
    for mid in cluster_ids:
        mem = mem_by_id[mid]
        created = mem.get("created_at", "unknown")[:7]
        items.append({
            "id": mid,
            "source_ids": [mid],  # provenance: original ids that fed into this content
            "project": mem["project"],
            "content": mem["content"],
            "header": (f"--- Memory #{mid} [{mem['project']}] ({created}) "
                       f"tags:{mem.get('tags', '')} imp:{mem.get('importance', 5)} ---"),
        })

    if len(items) < 2:
        return items[0]["content"] if items else None

    def _src_summary(srcs):
        # Summarize source ids compactly: "#1, #2, #3" or "#1...#42 (N=8)" when long
        if len(srcs) <= 4:
            return ", ".join(f"#{s}" for s in srcs)
        return f"#{srcs[0]}...#{srcs[-1]} (N={len(srcs)})"

    level = 0
    current = items
    while len(current) > 1:
        next_level = []
        i = 0
        while i + 1 < len(current):
            a, b = current[i], current[i + 1]
            total_chars = len(a["content"]) + len(b["content"])
            target = int(total_chars * 0.8)
            # Synthesize a header that names provenance even at deeper levels
            a_header = a.get("header") or f"--- Merged from {_src_summary(a['source_ids'])} ---"
            b_header = b.get("header") or f"--- Merged from {_src_summary(b['source_ids'])} ---"
            body = (
                f"{a_header}\n{a['content']}\n\n"
                f"{b_header}\n{b['content']}"
            )
            user_msg = (
                f"The two memories below total {total_chars} characters. Your output should be "
                f"roughly {target} characters (±20%): preserve every specific (names, numbers, "
                f"dates, paths, amounts, decisions, preferences). Only remove content that is "
                f"genuine overlap between the two memories (same fact stated twice).\n\n"
                f"Merge these 2 related memories into one {'prose paragraph' if CML_MODE == 'off' else 'CML block'}:\n\n{body}"
            )
            merged = opus_chat(
                [
                    {"role": "system", "content": _merge_prompt()},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=max(llm_max_tokens("MERGE"), total_chars),
                temperature=0.3,
                phase="MERGE",
            )
            if merged:
                merged = re.sub(r"^```\w*\n?", "", merged)
                merged = re.sub(r"\n?```$", "", merged).strip()
                problem = _merge_reply_problem(merged, a["content"], b["content"], body)
                if problem:
                    log(f"  Warning: LLM merge reply rejected for L{level} pair "
                        f"(sources={a['source_ids']} + {b['source_ids']}): {problem}; "
                        "falling back to raw concatenation")
                    merged = a["content"] + "\n---\n" + b["content"]
            else:
                # LLM call failed (returned None/empty). Fall back to raw
                # concatenation so nothing is lost, but LOG IT so debugging
                # doesn't have to guess why a merged memory is suddenly
                # twice the expected size. Previously this was silent; a
                # persistent LLM outage would inflate merged memories
                # without any operator signal.
                log(f"  Warning: LLM merge call returned empty for L{level} "
                    f"pair (sources={a['source_ids']} + {b['source_ids']}); "
                    f"falling back to raw concatenation (content will be "
                    f"~{len(a['content']) + len(b['content'])} chars)")
                merged = a["content"] + "\n---\n" + b["content"]
            combined_sources = a["source_ids"] + b["source_ids"]
            next_level.append({
                "id": f"L{level}_{i//2}",
                "source_ids": combined_sources,
                "project": a["project"],
                "content": merged,
            })
            i += 2
        if i < len(current):
            next_level.append(current[i])  # odd one out, carry forward
        current = next_level
        level += 1
    return current[0]["content"]


# Hard bound on a merged/split memory's tag string. Before this existed, the
# tag amplifier (union at merge x full copy to every split sibling, compounding
# nightly) produced 275-char memories carrying 6KB of tags on a field store;
# the v10.8.0 size guard measured content only and never saw them. The budget
# is a backstop -- filter_chunk_tags' relevance rule is the real fix.
TAG_BUDGET = 1024

_TAG_TERM_RE = re.compile(r"[a-z0-9åäö]{3,}")


def _tag_supported(tag, content_lower):
    """A text supports a tag when the tag appears in it verbatim, or every
    term of the tag (alphanumeric runs of 3+ chars) does."""
    low = tag.lower()
    if low in content_lower:
        return True
    terms = _TAG_TERM_RE.findall(low)
    return bool(terms) and all(t in content_lower for t in terms)


def _is_protective_tag(tag):
    """Tags that restrict what may happen to a memory. Losing one in a merge
    makes the merged memory less protected than its source was."""
    low = tag.lower()
    return "private" in low or "evergreen" in low


def filter_chunk_tags(chunk, all_tags, universal, budget=TAG_BUDGET):
    """The tags one merged memory (or split sibling) may carry.

    A tag survives when the chunk's own content supports it, or when EVERY
    source in the cluster carried it (a universal tag describes the whole
    cluster -- STRICTLY-PRIVATE, project markers -- and content-support alone
    would strip those, which for privacy markers is a regression, not tidying).
    A protective tag (private, evergreen) on ANY source always survives, the
    budget included.
    A union without this rule is the tag amplifier: merge N memories, split
    into k siblings, and every sibling claims all N topics while holding 1/k
    of the content -- compounding each cycle as unions merge with unions.

    Deterministic budget: universal tags first, then alphabetical, stop when
    the joined string would exceed `budget`.
    """
    content_lower = chunk.lower()
    kept = {t for t in all_tags
            if t in universal or _is_protective_tag(t) or _tag_supported(t, content_lower)}
    out, used = [], 0
    for t in sorted(kept, key=lambda t: (not _is_protective_tag(t), t not in universal, t)):
        cost = len(t) + (1 if out else 0)
        if used + cost > budget and not _is_protective_tag(t):
            break
        out.append(t)
        used += cost
    return sorted(out)


def _merge_refusal(sources):
    """Why these memories may not be merged, or None. The phase-2 candidate
    selection applies the same rules; this is the last check before a write."""
    if len({m.get("namespace") for m in sources}) > 1:
        return "sources from different namespaces"
    if any(m.get("status", "active") != "active" for m in sources):
        return "a source is no longer active"
    if any(not _is_current(m) for m in sources):
        return "a source is expired or not yet valid"
    if len({_validity_window(m) for m in sources}) > 1:
        return "sources have different validity windows"
    return None


def _repoint_links(conn, cluster_ids, new_id):
    """Move the sources' links to the merged memory.

    Links inside the cluster have nothing left to connect, and a
    contradiction-cleared verdict was given on a source's text, not on the
    merged one, so neither is carried over. Lineage relations also stay on the
    archived source as the audit trail. Returns (before, after), the links as
    [source, target, relation, strength], for memory_history."""
    before, after = [], []
    members = set(cluster_ids)
    for mid in cluster_ids:
        rows = [list(r) for r in conn.execute(
            "SELECT source_id, target_id, relation_type, strength FROM memory_links "
            "WHERE source_id = ? OR target_id = ?", (mid, mid)).fetchall()]
        before += [r for r in rows if r not in before]
        for source, target, relation, strength in rows:
            other = target if source == mid else source
            if other in members or relation == "contradiction-cleared":
                continue
            ends = (new_id, target) if source == mid else (source, new_id)
            after.append([*ends, relation, strength])
            conn.execute(
                "INSERT OR IGNORE INTO memory_links "
                "(source_id, target_id, relation_type, strength) VALUES (?, ?, ?, ?)",
                (*ends, relation, strength))
            if relation in LINEAGE_RELATIONS:
                after.append([source, target, relation, strength])
            else:
                conn.execute(
                    "DELETE FROM memory_links WHERE source_id = ? AND target_id = ? "
                    "AND relation_type = ?", (source, target, relation))
    return before, after


def apply_merge(conn, cluster_ids, merged_content, mem_by_id, namespace=None):
    """Store merged memory, archive originals. Returns new memory ID, or None
    when nothing was written.

    All-or-nothing: the merged rows, their vectors, the archived sources with
    their vectors, the links, the lineage row and the memory_history rows
    commit together, and any error rolls all of it back. The sources are
    re-read inside the write transaction; if one changed since the caller's
    snapshot the merge is skipped. `mnemos undo OP_ID` reverses a merge.
    """
    sources = [mem_by_id[mid] for mid in cluster_ids]
    projects = [m["project"] for m in sources]
    project = max(set(projects), key=projects.count)

    src_tag_sets = [{t.strip() for t in (m.get("tags") or "").split(",") if t.strip()}
                    for m in sources]
    all_tags = set().union(*src_tag_sets) if src_tag_sets else set()
    universal = set.intersection(*src_tag_sets) if src_tag_sets else set()

    max_importance = max(m.get("importance", 5) for m in sources)
    inherit_lock = 1 if any(m.get("consolidation_lock") for m in sources) else 0
    # One unverified line would ride into a verified memory otherwise.
    inherit_verified = 1 if all(m.get("verified") for m in sources) else 0
    subcategories = {m.get("subcategory") or None for m in sources}
    subcategory = subcategories.pop() if len(subcategories) == 1 else None
    valid_from, valid_until = _validity_window(sources[0])

    types = [m.get("type") or "fact" for m in sources]
    non_fact = [t for t in types if t != "fact"]
    inherit_type = non_fact[0] if non_fact else "fact"

    confirmed_dates = [m.get("last_confirmed") for m in sources if m.get("last_confirmed")]
    inherit_confirmed = max(confirmed_dates) if confirmed_dates else None

    try:
        # Size-guard (v10.8.0): never emit an oversized merged memory. Split
        # losslessly into atomic siblings (no LLM, no fact loss); the primary
        # (first) id is returned so the caller's lineage contract is unchanged,
        # the rest are chained with 'related' links. consolidation_lock
        # clusters are kept whole.
        # The local merge LLM often ignores the one-fact-per-line instruction
        # and chains distinct facts on one line with ';'. Normalize that to one
        # fact per line mechanically (loss-guarded, no LLM) before the size
        # guard, so merged CML stays atomic and splittable.
        merged_content = explode_cml_chain(merged_content)
        chunks = [merged_content]
        if split_enabled() and not inherit_lock and needs_split(merged_content):
            cand = split_content(merged_content)
            if len(cand) > 1 and split_is_lossless(merged_content, cand):
                chunks = cand

        # Embedded before the transaction opens, so the write lock is not
        # held across a model load.
        n = len(chunks)
        prepared = []
        for i, ch in enumerate(chunks):
            # Each chunk carries only the tags its own content supports plus
            # the cluster-universal and protective ones -- never the raw union
            # (see filter_chunk_tags for what the union did to field stores).
            kept = filter_chunk_tags(ch, all_tags, universal)
            if "consolidated" not in kept:
                kept.append("consolidated")
            ctags = ",".join(kept)
            if n > 1:
                ctags += f",split-part:{i + 1}/{n}"
            text = prep_memory_text(project, ch, ctags,
                                    mem_type=inherit_type, layer="semantic")
            emb = fastembed_embed([text])
            if not (emb and emb[0]):
                raise RuntimeError("fastembed returned empty embedding")
            prepared.append((ch, ctags, text_hash(text), emb[0]))

        op_id = new_op_id()
        with _write_tx(conn):
            rows = [_read_row(conn, mid) for mid in cluster_ids]
            stale = [mid for mid, row in zip(cluster_ids, rows)
                     if _changed_since(row, mem_by_id[mid])]
            if stale:
                raise _Skipped(f"{stale} changed since they were read")
            refusal = _merge_refusal(rows)
            if refusal:
                raise _Skipped(refusal)
            ns = rows[0]["namespace"]
            if namespace is not None and ns != namespace:
                raise _Skipped(f"sources are not in namespace {namespace!r}")

            new_ids = []
            for ch, ctags, thash, emb in prepared:
                cid = conn.execute(
                    "INSERT INTO memories (namespace, project, content, tags, importance, type, "
                    "verified, consolidation_lock, layer, last_confirmed, subcategory, "
                    "valid_from, valid_until) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'semantic', ?, ?, ?, ?)",
                    (ns, project, ch, ctags, max_importance, inherit_type, inherit_verified,
                     inherit_lock, inherit_confirmed, subcategory, valid_from, valid_until),
                ).lastrowid
                new_ids.append(cid)
                store_embeddings(conn, [("memory", cid, thash, emb)],
                                 model=embed_model_id())
                # Undoing a merge archives its product instead of deleting it.
                record_history_conn(conn, op_id, "nyx-merge", ns, cid,
                                    {"status": ("archived", "active")})
            new_id = new_ids[0]

            # Chain split siblings so the cluster is walkable (no-op when n == 1).
            for a, b in zip(new_ids, new_ids[1:]):
                conn.execute(
                    "INSERT OR IGNORE INTO memory_links (source_id, target_id, relation_type, strength) "
                    "VALUES (?, ?, 'related', 0.6)",
                    (a, b),
                )

            before, after = _repoint_links(conn, cluster_ids, new_id)
            record_history_conn(conn, op_id, "nyx-merge", ns, new_id,
                                {"links": (json.dumps(before), json.dumps(after))})
            for mid in cluster_ids:
                archive_memory(conn, mid, tag_suffix=f"merged-into-{new_id}",
                               history=(op_id, "nyx-merge"))

            # Lineage row: get_merged_sources / search(expand_merged=True) read
            # exclusively from nyx_insights, so without this the primary merge
            # path produced super-memories with permanently empty merged_from
            # (tags alone are invisible to the lineage join).
            conn.execute(
                "INSERT INTO nyx_insights (memory_id, source_ids, insight_type, consolidation_type) "
                "VALUES (?, ?, 'merge', 'aggregation')",
                (new_id, ",".join(str(i) for i in cluster_ids)),
            )
        log(f"  Merge recorded, reverse with: mnemos undo {op_id}")
        return new_id
    except _Skipped as e:
        log(f"  Merge skipped for cluster {cluster_ids}: {e}")
        return None
    except Exception as e:
        log(f"Warning: merge aborted for cluster {cluster_ids}: {e}. "
            f"No changes committed (transaction rolled back).")
        return None


# =============================================================================
# Phase 1: Triage
# =============================================================================

def phase_triage(conn, mem_by_id, last_run_at):
    """Pre-classify new memories. Returns (new_ids, is_surge)."""
    new_ids = []
    for mid, m in mem_by_id.items():
        if m["status"] != "active":
            continue
        if last_run_at and m["created_at"] > last_run_at:
            new_ids.append(mid)

    if not last_run_at:
        new_ids = list(mem_by_id.keys())

    is_surge = len(new_ids) > SURGE_THRESHOLD
    log(f"Phase 1: {len(new_ids)} new memories since last run"
        f"{' (SURGE MODE)' if is_surge else ''}")

    return new_ids, is_surge


def load_memory_meta(conn, project=None, namespace=None):
    """Lightweight metadata for Phase 1 triage: id, status and created_at of
    active memories, with no embeddings loaded. Mirrors load_embeddings'
    active + namespace (+ optional project) filter so triage sees the same
    memory set whether or not the LLM phases run, which lets Phase 1 run
    standalone in SQL-only mode.
    """
    if namespace is None:
        namespace = _active_namespace()
    where = "status = 'active' AND namespace = ?"
    params = [namespace]
    if project:
        where += " AND project = ?"
        params.append(project)
    rows = conn.execute(
        f"SELECT id, status, created_at FROM memories WHERE {where} ORDER BY id",
        params,
    ).fetchall()
    return {r["id"]: {"status": r["status"], "created_at": r["created_at"]} for r in rows}


# =============================================================================
# Phase 2: Dedup Merge (two-tier)
# =============================================================================

def phase_dedup(conn, mergeable_embeddings, mem_by_id, is_surge, execute=False,
                namespace=None):
    """Phase 2 dedup. Mechanical engine (v10.17.0 default): mutual-topk
    candidacy, NLI admission gate, line-union merge, no LLM. Legacy llm
    engine keeps the 10.16 two-tier generative path unchanged.
    """
    stats = {"tight_found": 0, "tight_merged": 0, "topic_found": 0,
             "topic_merged": 0, "archived": 0, "created": 0,
             "gate_dissolved": 0, "gate_ejected": 0}

    if len(mergeable_embeddings) < 2:
        log("Phase 2: Not enough mergeable memories")
        return stats

    engine = os.environ.get("MNEMOS_MERGE_ENGINE", MERGE_ENGINE_DEFAULT).lower()
    max_clusters = SURGE_MAX_CALLS if is_surge else NORMAL_MAX_CALLS

    undone = undone_merge_pairs(conn, namespace or _namespace_of(mem_by_id))

    # Tier 1A: Tight dedup
    log(f"Phase 2A: Tight dedup (engine={engine})...")
    ids, sim_matrix = cosine_similarity_matrix(mergeable_embeddings)
    tight_clusters = find_clusters(ids, sim_matrix, TIGHT_THRESHOLD,
                                   mem_by_id, max_clusters=max_clusters,
                                   excluded_pairs=undone)
    stats["tight_found"] = len(tight_clusters)

    if tight_clusters:
        log(f"  Found {len(tight_clusters)} tight clusters")
        for i, cluster in enumerate(tight_clusters):
            _log_cluster(cluster, mem_by_id, i + 1)

            admitted = nli_cluster_gate(cluster, mem_by_id)
            ejected = [mid for mid in cluster if mid not in admitted]
            if ejected:
                stats["gate_ejected"] += len(ejected)
                log(f"  Gate ejected {ejected} (no shared fact at "
                    f">= {CLUSTER_GATE_TAU})")
            if len(admitted) < 2:
                stats["gate_dissolved"] += 1
                log("  Cluster dissolved by gate, no merge")
                continue

            if execute:
                if engine == "mechanical":
                    merged = mechanical_merge_cluster(admitted, mem_by_id)
                    if merged is None:
                        log("  Mechanical merge unavailable (NLI backend "
                            "missing?), cluster skipped")
                        stats["merge_aborted"] = stats.get("merge_aborted", 0) + 1
                        continue
                else:
                    merged = merge_cluster(admitted, mem_by_id)
                if merged:
                    new_id = apply_merge(conn, admitted, merged, mem_by_id,
                                         namespace=namespace)
                    if new_id is not None:
                        log(f"  Merged → #{new_id}, archived {admitted}")
                        stats["tight_merged"] += 1
                        stats["archived"] += len(admitted)
                        stats["created"] += 1
                        # Remove merged IDs from embeddings for tier 1B
                        for mid in admitted:
                            mergeable_embeddings.pop(mid, None)
                    else:
                        stats["merge_aborted"] = stats.get("merge_aborted", 0) + 1
                if engine != "mechanical":
                    time.sleep(0.5)

    # Tier 1B: Topic merge (looser threshold). Generative aggregation of
    # same-topic distinct facts: LLM-tier work by definition (the gate
    # rejects non-restatement clusters), so the mechanical engine retires it.
    if engine == "mechanical":
        log("Phase 2B: topic tier retired under the mechanical engine "
            "(aggregation is LLM-tier work)")
    elif len(mergeable_embeddings) >= 2:
        log(f"Phase 2B: Topic merge (threshold={TOPIC_THRESHOLD})...")
        ids, sim_matrix = cosine_similarity_matrix(mergeable_embeddings)
        remaining = max(0, max_clusters - stats["tight_merged"])
        topic_clusters = find_clusters(ids, sim_matrix, TOPIC_THRESHOLD,
                                       mem_by_id, max_clusters=remaining,
                                       excluded_pairs=undone)
        stats["topic_found"] = len(topic_clusters)

        if topic_clusters:
            log(f"  Found {len(topic_clusters)} topic clusters")
            for i, cluster in enumerate(topic_clusters):
                _log_cluster(cluster, mem_by_id, i + 1)
                if execute:
                    merged = merge_cluster(cluster, mem_by_id)
                    if merged:
                        new_id = apply_merge(conn, cluster, merged, mem_by_id,
                                             namespace=namespace)
                        if new_id is not None:
                            log(f"  Merged → #{new_id}, archived {cluster}")
                            stats["topic_merged"] += 1
                            stats["archived"] += len(cluster)
                            stats["created"] += 1
                        else:
                            stats["merge_aborted"] = stats.get("merge_aborted", 0) + 1
                    time.sleep(0.5)

    log(f"Phase 2 done: {stats['tight_found']}+{stats['topic_found']} clusters found, "
        f"{stats['tight_merged']}+{stats['topic_merged']} merged")
    return stats


def _log_cluster(cluster, mem_by_id, num):
    """Log a cluster's contents."""
    print(f"\n  Cluster {num} ({len(cluster)} memories):", flush=True)
    for mid in cluster:
        mem = mem_by_id.get(mid, {})
        content = mem.get("content", "?")[:100]
        print(f"    #{mid} [{mem.get('project', '?')}] {content}", flush=True)


# =============================================================================
# Phase 3: Thematic Weaving
# =============================================================================

def store_bridge_insight(conn, mid_a, mid_b, insight, namespace=None):
    """Persist a Phase-3 bridge insight as an active memory WITH its vector.

    Bridges used to be inserted content-only: active, FTS-indexed via
    trigger, but never embedded, so they stayed vector-invisible forever
    and showed up as permanently `missing` in embed_status. Embedding is
    best-effort: on embedder failure the bridge still lands (FTS-only) and
    `mnemos embed-fill` picks it up later. Returns the new memory id.
    """
    tag_str = f"synthesized,nyx-cycle,bridge,src:nyx-{time.strftime('%Y-%m-%d')}"
    if CML_MODE == "off":
        content = f"Bridge between memory #{mid_a} and #{mid_b}: {insight}"
    else:
        content = f"L: Bridge #{mid_a}<->#{mid_b}: {insight}"
    # Episodic layer (v10.17.0): bridges are derivative content and earn
    # permanence through retrieval; unretrieved ones decay at the episodic
    # half-life instead of squatting in the semantic tier forever.
    with _own_or_joined_tx(conn):
        cid = conn.execute(
            "INSERT INTO memories (namespace, project, content, tags, importance, "
            "type, layer, consolidation_lock) "
            "VALUES (?, 'personal', ?, ?, 5, 'learning', 'episodic', 1)",
            (namespace or _active_namespace(), content, tag_str),
        ).lastrowid
    try:
        text = prep_memory_text("personal", content, tag_str,
                                mem_type="learning", layer="episodic")
        emb = fastembed_embed([text])
        if emb and emb[0]:
            with _own_or_joined_tx(conn):
                store_embeddings(conn, [("memory", cid, text_hash(text), emb[0])],
                                 model=embed_model_id())
    except Exception as e:
        log(f"    Warning: bridge #{cid} stored without vector ({e}); "
            "run `mnemos embed-fill`")
    return cid


def phase_weave(conn, all_embeddings, mem_by_id, is_surge, execute=False,
                namespace=None):
    """Find cross-category connections. Returns stats dict."""
    stats = {"pairs_evaluated": 0, "links_created": 0, "insights_stored": 0}

    if len(all_embeddings) < 4:
        log("Phase 3: Not enough memories for cross-category weaving")
        return stats

    namespace = namespace or _namespace_of(mem_by_id)
    log("Phase 3: Thematic weaving (cross-category connections)...")

    # Filter out nyx-generated memories. only weave original content
    original_ids = {
        mid for mid in all_embeddings
        if not _is_nyx_generated(mem_by_id.get(mid, {}))
    }
    log(f"  {len(original_ids)} original memories (skipping {len(all_embeddings) - len(original_ids)} nyx-generated)")

    # Staleness guard (v10.17.0): a memory with an outgoing superseded_by or
    # evolves link is an outdated statement of its subject; weaving from it
    # bakes stale state into fresh insights (observed 2026-07-03: bridges
    # citing a retired LLM routing decision). The link graph already knows.
    try:
        stale = {
            row[0] for row in conn.execute(
                "SELECT DISTINCT source_id FROM memory_links "
                "WHERE relation_type IN ('superseded_by', 'evolves')"
            )
        }
    except Exception:
        stale = set()
    stale_here = original_ids & stale
    if stale_here:
        original_ids -= stale_here
        log(f"  Staleness guard: excluded {len(stale_here)} superseded/evolved sources")

    ids = sorted(original_ids)
    id_to_idx = {mid: i for i, mid in enumerate(ids)}

    # Build similarity matrix for all embeddings
    matrix = np.stack([all_embeddings[i] for i in ids])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized = matrix / norms
    sim_matrix = normalized @ normalized.T

    # Find cross-category pairs
    cross_pairs = []
    seen = set()

    for idx_a, mid_a in enumerate(ids):
        proj_a = mem_by_id.get(mid_a, {}).get("project")
        if not proj_a:
            continue

        # Find top-K from OTHER categories
        sims = []
        for idx_b, mid_b in enumerate(ids):
            if mid_a == mid_b:
                continue
            proj_b = mem_by_id.get(mid_b, {}).get("project")
            if proj_a == proj_b:
                continue  # same category, skip
            cos = float(sim_matrix[idx_a][idx_b])
            if cos >= WEAVE_MIN_SIMILARITY:
                sims.append((mid_b, cos))

        sims.sort(key=lambda x: x[1], reverse=True)
        for mid_b, cos in sims[:WEAVE_TOP_K]:
            pair_key = tuple(sorted([mid_a, mid_b]))
            if pair_key not in seen:
                seen.add(pair_key)
                cross_pairs.append((mid_a, mid_b, cos))

    # Sort by similarity (most promising first)
    cross_pairs.sort(key=lambda x: x[2], reverse=True)

    # Check existing links to avoid re-evaluating
    existing_links = set()
    try:
        rows = conn.execute(
            "SELECT source_id, target_id FROM memory_links"
        ).fetchall()
        for s, t in rows:
            existing_links.add(tuple(sorted([s, t])))
    except Exception:
        pass

    cross_pairs = [
        (a, b, c) for a, b, c in cross_pairs
        if tuple(sorted([a, b])) not in existing_links
    ]

    max_eval = SURGE_MAX_CALLS if is_surge else NORMAL_MAX_CALLS
    cross_pairs = cross_pairs[:max_eval]

    log(f"  {len(cross_pairs)} candidate cross-category pairs to evaluate")

    for mid_a, mid_b, cos in cross_pairs:
        mem_a = mem_by_id[mid_a]
        mem_b = mem_by_id[mid_b]

        print(f"\n  Pair: #{mid_a} [{mem_a.get('project')}] × "
              f"#{mid_b} [{mem_b.get('project')}] (sim={cos:.3f})", flush=True)
        print(f"    A: {mem_a.get('content', '')[:80]}", flush=True)
        print(f"    B: {mem_b.get('content', '')[:80]}", flush=True)

        if not execute:
            stats["pairs_evaluated"] += 1
            continue

        prompt = (
            f"Memory A (#{mid_a}, category: {mem_a.get('project')}):\n"
            f"{mem_a.get('content', '')}\n\n"
            f"Memory B (#{mid_b}, category: {mem_b.get('project')}):\n"
            f"{mem_b.get('content', '')}"
        )

        result = opus_chat(
            [
                {"role": "system", "content": WEAVE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            phase="WEAVE",
        )
        stats["pairs_evaluated"] += 1

        if not result or "NO_LINK" in result:
            print(f"    → No link", flush=True)
            continue

        link_type, strength, insight = _parse_weave_result(result)
        if link_type:
            # Store link
            try:
                with _own_or_joined_tx(conn):
                    conn.execute(
                        "INSERT OR IGNORE INTO memory_links "
                        "(source_id, target_id, relation_type, strength) "
                        "VALUES (?, ?, ?, ?)",
                        (mid_a, mid_b, link_type, strength),
                    )
                stats["links_created"] += 1
                log(f"    → Link: {link_type} (strength={strength:.2f})")
            except Exception as e:
                log(f"    → Link failed: {e}")

            # Store bridge insight as a new memory, unless it is a
            # restatement. Novelty gate (v10.17.0): an insight entailed by
            # either source alone adds no information; keep the link, skip
            # the memory. In-distribution NLI use (literal entailment), not
            # the refuted relation classification (benchmarks/weave-bench).
            if insight and not WEAVE_STORE_INSIGHTS:
                stats["insights_skipped_disabled"] = (
                    stats.get("insights_skipped_disabled", 0) + 1)
            elif insight and stats["insights_stored"] >= WEAVE_MAX_INSIGHTS:
                stats["insights_skipped_cap"] = (
                    stats.get("insights_skipped_cap", 0) + 1)
                log(f"    → Insight not stored (cap of {WEAVE_MAX_INSIGHTS} "
                    "per run reached), link kept")
            elif insight:
                redundant = False
                if nli.is_available():
                    for src in (mem_a, mem_b):
                        e = nli.p_entailment(
                            (src.get("content", "") or "")[:700], insight)
                        if e is not None and e >= WEAVE_NOVELTY_TAU:
                            redundant = True
                            break
                if redundant:
                    stats["insights_skipped_redundant"] = (
                        stats.get("insights_skipped_redundant", 0) + 1)
                    log(f"    → Insight redundant (entailed by a source), "
                        "link kept, memory skipped")
                else:
                    store_bridge_insight(conn, mid_a, mid_b, insight,
                                         namespace=namespace)
                    stats["insights_stored"] += 1
                    log(f"    → Insight stored: {insight[:80]}")

        time.sleep(0.5)

    log(f"Phase 3 done: {stats['pairs_evaluated']} evaluated, "
        f"{stats['links_created']} links, {stats['insights_stored']} insights"
        + ("" if WEAVE_STORE_INSIGHTS else
           " (bridge memories off, MNEMOS_WEAVE_STORE_INSIGHTS=1 stores them)"))
    return stats


def _parse_weave_result(text):
    """Parse LINK_TYPE/STRENGTH/INSIGHT from LLM response."""
    link_type = None
    strength = 0.5
    insight = None

    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("LINK_TYPE:"):
            val = line.split(":", 1)[1].strip().lower()
            valid = {"evolves", "informs", "contradicts", "enables", "reflects"}
            if val in valid:
                link_type = val
        elif line.startswith("STRENGTH:"):
            try:
                strength = float(line.split(":", 1)[1].strip())
                strength = max(0.1, min(1.0, strength))
            except ValueError:
                pass
        elif line.startswith("INSIGHT:"):
            insight = line.split(":", 1)[1].strip()

    return link_type, strength, insight


# =============================================================================
# Phase 4: Contradiction Scan
# =============================================================================

def calibrate_contradict_floor(similarities):
    """Pick the phase-4 floor from the store's own similarity distribution.

    A fixed cosine floor is only selective in the embedding space it was
    tuned for. On e5-large the same-project cosines occupy a high, narrow
    band, so the 0.60 default admits every pair and the nominator becomes an
    exhaustive scan -- the expensive NLI pass then runs on everything. Taking
    a high percentile of the actual distribution keeps the gate selective
    whatever the embedder, and costs one pass over values the caller has
    already computed.

    Falls back to the absolute constant when the operator pinned one, or when
    there are too few pairs for a percentile to mean anything.
    """
    if CONTRADICT_MIN_SIM_EXPLICIT or not similarities:
        return CONTRADICT_MIN_SIM
    if len(similarities) <= CONTRADICT_MIN_CANDIDATES:
        return CONTRADICT_MIN_SIM
    floor = float(np.percentile(similarities, CONTRADICT_SIM_PERCENTILE))
    # A percentile can still leave too few pairs on a small store; back off to
    # whichever floor admits at least CONTRADICT_MIN_CANDIDATES of them.
    admitted = sum(1 for v in similarities if v >= floor)
    if admitted < CONTRADICT_MIN_CANDIDATES:
        floor = sorted(similarities, reverse=True)[CONTRADICT_MIN_CANDIDATES - 1]
    # Never calibrate BELOW the absolute floor: that would admit more than the
    # old behaviour, which is the opposite of the point.
    return max(floor, CONTRADICT_MIN_SIM)


def select_contradict_candidates(ids, sim_matrix, mem_by_id, mode="cosine",
                                 min_sim=None, max_sim=None):
    """Same-project pair selection for the phase-4 contradiction scan.

    mode='cosine' keeps the legacy similarity band [min_sim, max_sim].
    mode='nli' applies the floor only: the band ceiling excluded
    near-identical pairs, which is exactly where real contradictions live
    ("X is 64GB" vs "X is 32GB" sits above 0.85 cosine). In nli mode the
    line-level finder scores the pairs, so the ceiling has no job.
    """
    if max_sim is None:
        max_sim = CONTRADICT_MAX_SIM
    same_project = [
        float(sim_matrix[i][j])
        for i, mid_a in enumerate(ids)
        for j in range(i + 1, len(ids))
        if mem_by_id[mid_a]["project"] == mem_by_id[ids[j]]["project"]
    ]
    if min_sim is None:
        min_sim = calibrate_contradict_floor(same_project)
    pairs = []
    for i, mid_a in enumerate(ids):
        for j in range(i + 1, len(ids)):
            mid_b = ids[j]
            if mem_by_id[mid_a]["project"] != mem_by_id[mid_b]["project"]:
                continue
            cos = float(sim_matrix[i][j])
            if cos < min_sim:
                continue
            if mode != "nli" and cos > max_sim:
                continue
            pairs.append((mid_a, mid_b, cos))
    return pairs


def phase_contradict(conn, mergeable_embeddings, mem_by_id, is_surge,
                     execute=False, judge="llm", namespace=None):
    """Detect decisions that evolved, reversed, or conflict.

    judge='llm' classifies candidates immediately (10.16 behavior) and
    first consumes any contradiction-candidate links queued by earlier
    keyless runs. judge='queue' (zero-LLM tier) records flagged pairs as
    contradiction-candidate links and stops; a later llm-judged run picks
    them up. Returns stats dict.
    """
    stats = {"candidates": 0, "superseded": 0, "evolved": 0,
             "contradicts": 0, "compatible": 0, "unrelated": 0, "queued": 0,
             "superseded_skipped": 0, "evolved_skipped": 0, "judged": 0,
             "judge_failures": 0, "parse_failures": 0, "stale_skipped": 0,
             "apply_failures": 0}
    namespace = namespace or _namespace_of(mem_by_id)

    if len(mergeable_embeddings) < 2:
        log("Phase 4: Not enough memories for contradiction scan")
        return stats

    log("Phase 4: Contradiction scan...")

    # Focus on decisions and facts (most likely to contradict)
    target_types = {"decision", "fact"}
    target_ids = [
        mid for mid in mergeable_embeddings
        if mem_by_id.get(mid, {}).get("type") in target_types
    ]

    if len(target_ids) < 2:
        log("  Not enough decision/fact memories")
        return stats

    # Build subset similarity matrix
    target_embeds = {mid: mergeable_embeddings[mid] for mid in target_ids}
    ids, sim_matrix = cosine_similarity_matrix(target_embeds)
    id_to_idx = {mid: i for i, mid in enumerate(ids)}

    finder_mode = os.environ.get(
        "MNEMOS_NYX_CONTRADICT_FINDER", NYX_CONTRADICT_FINDER_DEFAULT).lower()
    candidates = select_contradict_candidates(
        ids, sim_matrix, mem_by_id, mode=finder_mode)
    # A nominator that admits nearly every pair is broken, but nothing said so
    # before: the 0.60 default is inert on e5-large and phase 4 quietly ran an
    # exhaustive scan. Report the floor and what it let through so the next
    # embedder change is visible in the log rather than only in the runtime.
    total_pairs = sum(
        1 for i, mid_a in enumerate(ids)
        for j in range(i + 1, len(ids))
        if mem_by_id[mid_a]["project"] == mem_by_id[ids[j]]["project"]
    )
    if total_pairs:
        floor = min((c[2] for c in candidates), default=float("nan"))
        share = 100.0 * len(candidates) / total_pairs
        log(f"  floor {floor:.4f} admitted {len(candidates)}/{total_pairs} "
            f"same-project pairs ({share:.1f}%)")
        if share > 50.0:
            log("  WARNING: floor admitted over half the pairs; it is not "
                "selective in this embedding space")

    # Scan memory (v10.17.3): pairs already judged or already linked are
    # excluded before any scoring. Without this every COMPATIBLE verdict
    # was forgotten and the same pair re-entered the finder/judge loop
    # every cycle. Clearance is permanent for the pair as stored; a later
    # content update does not re-open it (known ceiling, acceptable while
    # updates re-embed rarely).
    handled = set()
    try:
        rows = conn.execute(
            "SELECT source_id, target_id FROM memory_links "
            "WHERE relation_type IN ('contradicts', 'superseded_by', "
            "'evolves', 'contradiction-cleared', 'contradiction-candidate')"
        ).fetchall()
        for s, t in rows:
            handled.add((s, t))
            handled.add((t, s))
    except Exception:
        pass
    if handled:
        before = len(candidates)
        candidates = [(a, b, c) for a, b, c in candidates
                      if (a, b) not in handled]
        if before != len(candidates):
            log(f"  Scan memory: skipped {before - len(candidates)} "
                "already-judged/linked pairs")
    candidates.sort(key=lambda x: x[2], reverse=True)
    max_eval = (SURGE_MAX_CALLS // 2) if is_surge else (NORMAL_MAX_CALLS // 2)

    if finder_mode == "nli" and nli.is_available():
        # Line-level NLI scores each cosine-gated pair; only pairs the
        # finder flags reach the LLM judge. Recall-first threshold - the
        # judge owns precision. Scores are memoized in nli_scan_cache
        # (v10.18.0), keyed on content hashes: a pair's score is a pure
        # function of the two contents, so unchanged pairs cost nothing
        # on later runs. NLI_FINDER_MAX_PAIRS therefore budgets only NEW
        # scorings; never-scored pairs beyond the budget backfill across
        # subsequent nights (measured before the cache: a 342-fact store
        # re-scored ~185 static pairs for ~31 minutes, nightly).
        def _chash(mid):
            return text_hash(mem_by_id[mid].get("content", "") or "")

        cache = {}
        try:
            for pmin, pmax, ah, bh, p in conn.execute(
                    "SELECT pair_min, pair_max, a_hash, b_hash, p_contra "
                    "FROM nli_scan_cache"):
                cache[(pmin, pmax)] = (ah, bh, p)
        except Exception:
            pass

        scored, upserts = [], []
        # Budget caps the pairs this run ADVANCES to the judge/queue, whether
        # freshly scored or flagged from cache. Cached pairs below threshold are
        # free (already resolved, not advancing). Before v10.21.1 the budget
        # gated only fresh scoring, so cached hits above threshold bypassed it
        # entirely and a MAX_PAIRS=0 "judge nothing new" run still flooded the
        # judge with the cached-flagged backlog. Now MAX_PAIRS is a real ceiling
        # on downstream work; unadvanced pairs (fresh or cached) backfill later.
        budget = NLI_FINDER_MAX_PAIRS
        hits = deferred = 0
        for mid_a, mid_b, cos in candidates:
            key = (min(mid_a, mid_b), max(mid_a, mid_b))
            ha, hb = _chash(key[0]), _chash(key[1])
            hit = cache.get(key)
            if hit and hit[0] == ha and hit[1] == hb:
                p = hit[2]
                if p >= NLI_FINDER_THRESHOLD and budget <= 0:
                    deferred += 1
                    continue
                hits += 1
                if p >= NLI_FINDER_THRESHOLD:
                    budget -= 1
                    scored.append((mid_a, mid_b, cos, p))
            elif budget > 0:
                budget -= 1
                p = nli.line_max_contradiction(
                    mem_by_id[mid_a].get("content", ""),
                    mem_by_id[mid_b].get("content", ""))
                if p is None:
                    continue
                upserts.append((key[0], key[1], ha, hb, p))
                if p >= NLI_FINDER_THRESHOLD:
                    scored.append((mid_a, mid_b, cos, p))
            else:
                deferred += 1
                continue
        if upserts and execute:
            try:
                with _own_or_joined_tx(conn):
                    conn.executemany(
                        "INSERT OR REPLACE INTO nli_scan_cache "
                        "(pair_min, pair_max, a_hash, b_hash, p_contra) "
                        "VALUES (?, ?, ?, ?, ?)", upserts)
            except Exception as e:
                log(f"  Scan cache write failed ({e}); scores not memoized")
        scored.sort(key=lambda x: x[3], reverse=True)
        log(f"  NLI finder: {len(scored)} flagged at P(contra) >= "
            f"{NLI_FINDER_THRESHOLD} ({hits} cached, {len(upserts)} newly "
            f"scored, {deferred} deferred to backfill)")
        candidates = [(a, b, c) for a, b, c, _ in scored]
    elif finder_mode == "nli":
        log("  NLI finder requested but transformers/torch unavailable; "
            "using cosine candidates unscored")

    # max_eval budgets LLM calls. Queue mode makes none (a queued candidate is
    # a SQL insert), so gating it by the call budget throws away flagged pairs
    # for no reason: at the defaults that discarded all but 15 per run, and the
    # surplus simply re-flagged the next night. Bound queue mode by the finder
    # budget instead, which is the honest "pairs advanced per run" knob and
    # still caps the cosine path, where nothing upstream bounds the candidates.
    cap = NLI_FINDER_MAX_PAIRS if judge == "queue" else max_eval
    candidates = candidates[:cap]

    if judge == "queue":
        # Zero-LLM tier: record flagged pairs as contradiction-candidate
        # links (idempotent) for a later llm-judged run. No archiving, no
        # valid_until edits; queue entries are inert until judged.
        stats["candidates"] = len(candidates)
        for mid_a, mid_b, cos in candidates:
            log(f"  Queued candidate #{mid_a} x #{mid_b} (sim={cos:.3f})")
        if execute and candidates:
            with _own_or_joined_tx(conn):
                conn.executemany(
                    "INSERT OR IGNORE INTO memory_links "
                    "(source_id, target_id, relation_type, strength) "
                    "VALUES (?, ?, 'contradiction-candidate', ?)",
                    [(a, b, round(min(cos, 0.99), 3)) for a, b, cos in candidates])
            stats["queued"] = len(candidates)
        log(f"Phase 4 done (queue mode): {stats['queued']} candidates queued "
            "for the LLM tier")
        return stats

    # judge == 'llm': consume any queued candidates from earlier keyless
    # runs first, then fresh candidates. A queued link is deleted together
    # with the write of its verdict, or here when a member is archived; an
    # LLM outage leaves the queue as it was.
    queued_pairs = []
    try:
        rows = conn.execute(
            "SELECT l.source_id, l.target_id, l.strength, "
            "a.status = 'active' AND b.status = 'active' FROM memory_links l "
            "JOIN memories a ON a.id = l.source_id JOIN memories b ON b.id = l.target_id "
            "WHERE l.relation_type = 'contradiction-candidate' "
            "AND a.namespace = ? AND b.namespace = ?", (namespace, namespace)
        ).fetchall()
        for s, t, strength, _alive in rows:
            if s in mem_by_id and t in mem_by_id:
                # strength holds the finder cosine (queue insert stores
                # round(min(cos, 0.99), 3)); reuse it so the consumed pair
                # reports its real sim instead of a 1.0 stub.
                queued_pairs.append((s, t, float(strength) if strength is not None else 1.0))
        dead = [(s, t) for s, t, _, alive in rows if not alive]
        if execute and dead:
            with _own_or_joined_tx(conn):
                conn.executemany(
                    "DELETE FROM memory_links WHERE relation_type = "
                    "'contradiction-candidate' AND source_id = ? AND target_id = ?", dead)
        if queued_pairs:
            log(f"  Consuming {len(queued_pairs)} queued candidates from "
                "earlier zero-LLM runs")
    except Exception as e:
        log(f"  Queue read or cleanup failed ({e}); continuing with "
            f"{len(queued_pairs)} queued and the fresh candidates")

    seen_pairs = {tuple(sorted((a, b))) for a, b, _ in queued_pairs}
    candidates = queued_pairs + [
        (a, b, c) for a, b, c in candidates
        if tuple(sorted((a, b))) not in seen_pairs
    ]
    stats["candidates"] = len(candidates)

    log(f"  {len(candidates)} candidate contradiction pairs")

    # The verdict links carry constant strengths (0.8 contradicts, 0.1 cleared),
    # so the cosine that admitted a pair is lost the moment it is judged. Without
    # that pairing there is evidence for what the floor COSTS but none for where
    # it should SIT. Record both; behaviour is unchanged.
    if execute:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS contradict_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                target_id INTEGER NOT NULL,
                cosine REAL NOT NULL,
                verdict TEXT NOT NULL,
                judged_at TEXT DEFAULT (datetime('now','localtime'))
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_contradict_audit_verdict "
            "ON contradict_audit(verdict)"
        )
        conn.commit()

    for mid_a, mid_b, cos in candidates:
        mem_a = mem_by_id[mid_a]
        mem_b = mem_by_id[mid_b]

        # Determine chronological order
        older_id = mid_a if mem_a["created_at"] <= mem_b["created_at"] else mid_b
        newer_id = mid_b if older_id == mid_a else mid_a
        older = mem_by_id[older_id]
        newer = mem_by_id[newer_id]

        print(f"\n  Pair: #{older_id} ({older['created_at'][:10]}) × "
              f"#{newer_id} ({newer['created_at'][:10]}) [{older.get('project')}] sim={cos:.3f}", flush=True)
        print(f"    Older: {older.get('content', '')[:80]}", flush=True)
        print(f"    Newer: {newer.get('content', '')[:80]}", flush=True)

        if not execute:
            continue

        prompt = (
            f"Older memory (#{older_id}, {older['created_at'][:10]}):\n"
            f"{older.get('content', '')}\n\n"
            f"Newer memory (#{newer_id}, {newer['created_at'][:10]}):\n"
            f"{newer.get('content', '')}"
        )

        result = opus_chat(
            [
                {"role": "system", "content": CONTRADICT_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            phase="CONTRADICT",
        )

        # No verdict writes nothing: a queued pair stays queued and a fresh
        # one is nominated again by the next run.
        if not result:
            stats["judge_failures"] += 1
            log(f"    No reply from the judge for #{older_id} x #{newer_id}; pair left for a later run")
            continue
        classification, explanation = _parse_contradict(result)
        if classification is None:
            stats["parse_failures"] += 1
            log(f"    Unparseable judge reply for #{older_id} x #{newer_id}; pair left for a later run")
            continue

        try:
            with _write_tx(conn):
                stale = [mid for mid in (older_id, newer_id)
                         if _changed_since(_read_row(conn, mid), mem_by_id[mid])]
                if stale:
                    raise _Skipped(f"{stale} changed since they were read")
                outcome, message = _apply_verdict(conn, classification, explanation,
                                                  older, older_id, newer_id)
                conn.execute(
                    "INSERT INTO contradict_audit "
                    "(source_id, target_id, cosine, verdict) VALUES (?, ?, ?, ?)",
                    (mid_a, mid_b, float(cos), classification),
                )
                conn.execute(
                    "DELETE FROM memory_links WHERE relation_type = 'contradiction-candidate' "
                    "AND ((source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?))",
                    (older_id, newer_id, newer_id, older_id),
                )
        except _Skipped as e:
            stats["stale_skipped"] += 1
            log(f"    {classification} verdict not applied: {e}")
        except Exception as e:
            stats["apply_failures"] += 1
            log(f"    Warning: {classification} verdict on #{older_id} x #{newer_id} "
                f"rolled back: {e}")
        else:
            stats[outcome] += 1
            stats["judged"] += 1
            log(f"    → {message}")
            mem_by_id[older_id] = {**older, **_read_row(conn, older_id)}

        time.sleep(0.5)

    log(f"Phase 4 done: {stats['candidates']} candidates, {stats['judged']} judged. "
        f"{stats['superseded']} superseded, {stats['evolved']} evolved, "
        f"{stats['contradicts']} contradicts, {stats['compatible']} compatible, "
        f"{stats['unrelated']} unrelated, "
        f"{stats['superseded_skipped'] + stats['evolved_skipped']} not applied (protected)")
    unresolved = {k: stats[k] for k in ("judge_failures", "parse_failures",
                                        "stale_skipped", "apply_failures") if stats[k]}
    if unresolved:
        log(f"  WARNING: pairs without a stored verdict, left for a later run: {unresolved}")
    return stats


def _apply_verdict(conn, classification, explanation, older, older_id, newer_id):
    """Write one phase-4 verdict inside the caller's transaction. Returns
    (stats key, log message)."""
    def link(relation, strength):
        conn.execute(
            "INSERT OR IGNORE INTO memory_links "
            "(source_id, target_id, relation_type, strength) VALUES (?, ?, ?, ?)",
            (older_id, newer_id, relation, strength))

    if classification in ("SUPERSEDED", "EVOLVED"):
        # Blast-radius guard: the verdict is derived from memory content
        # interpolated into the prompt, i.e. from untrusted data. A steered
        # verdict must not archive or expire a protected memory, so only the
        # link is recorded and a human or the owning agent decides.
        row = _read_row(conn, older_id)
        guard = protection_reason(row) or protection_reason(older)
        relation, strength = (("superseded_by", 0.9) if classification == "SUPERSEDED"
                              else ("evolves", 0.7))
        link(relation, strength)
        key = classification.lower()
        if guard:
            return f"{key}_skipped", (f"{classification} verdict on #{older_id} NOT applied "
                                      f"({guard} guard); link recorded only")
        op_id = new_op_id()

        def record_link(operation):
            record_history_conn(conn, op_id, operation, row["namespace"], older_id, {
                "links": ("[]", json.dumps([[older_id, newer_id, relation, strength]]))})

        if classification == "SUPERSEDED":
            record_link("nyx-superseded")
            archive_memory(conn, older_id, tag_suffix=f"superseded-by-{newer_id}",
                           history=(op_id, "nyx-superseded"))
            return key, (f"SUPERSEDED: #{older_id} archived, linked to #{newer_id} "
                         f"(mnemos undo {op_id})")
        # valid_only searches exclude the older memory from here on. Today is
        # a best-effort date; the verdict rests on the temporal argument in
        # the two texts.
        today = time.strftime("%Y-%m-%d")
        if row["valid_until"] is None or row["valid_until"] > today:
            conn.execute(
                "UPDATE memories SET valid_until = ?, "
                "updated_at = datetime('now','localtime') WHERE id = ?", (today, older_id))
            record_history_conn(conn, op_id, "nyx-evolved", row["namespace"], older_id,
                                {"valid_until": (row["valid_until"], today)})
            record_link("nyx-evolved")
            return key, f"EVOLVED: {explanation[:60]} (mnemos undo {op_id})"
        return key, f"EVOLVED: {explanation[:60]} (#{older_id} had already expired)"

    if classification == "CONTRADICTS":
        link("contradicts", 0.8)
        return "contradicts", f"CONTRADICTS: {explanation[:60]}"

    # Tombstone so the pair never re-enters the finder/judge loop (see the
    # scan-memory filter in candidate selection). Exhaustive same-project
    # candidacy necessarily feeds the judge pairs that share a project but
    # not a subject.
    link("contradiction-cleared", 0.1)
    return classification.lower(), f"{classification.capitalize()} (cleared): {explanation[:60]}"


_VERDICTS = ("UNRELATED", "SUPERSEDED", "EVOLVED", "CONTRADICTS", "COMPATIBLE")
_VERDICT_RE = re.compile(
    r"^[\s*_`#>\"'\[(-]*(?:(?:CLASSIFICATION|VERDICT|ANSWER)[\s*_`]*:[\s*_`]*)?"
    r"(" + "|".join(_VERDICTS) + r")\b(.*)", re.IGNORECASE | re.DOTALL)


_RETRACTED_RE = re.compile(
    r"[\s*_`]*(?:no|false|n/a|not applicable|does not apply)[\s*_`]*(?:[.,;:\n]|$)", re.IGNORECASE)
_SECOND_VERDICT_RE = re.compile(
    r"(?:^|[|\n])[\s*_`#>-]*(?:(?:CLASSIFICATION|VERDICT|ANSWER)[\s*_`]*:[\s*_`]*)?"
    r"(?:" + "|".join(_VERDICTS) + r")[*_`]*\s*(?:[|:\n]|$)", re.IGNORECASE)


def _parse_contradict(text):
    """(classification, explanation) from a judge reply of the form
    CLASSIFICATION|explanation, or (None, text) when it holds no verdict.

    Markdown emphasis, a leading "Classification:" label and a colon as
    separator are accepted. Nothing but emphasis may stand between the verdict
    and its separator, and a reply that takes the verdict back ("SUPERSEDED:
    no") or gives a second one is not a verdict."""
    text = (text or "").strip()
    m = _VERDICT_RE.match(text)
    if not m:
        return None, text
    head, _sep, tail = re.match(r"([^|:\n]*)([|:\n]?)(.*)", m.group(2), re.DOTALL).groups()
    if re.search(r"\w", head) or _RETRACTED_RE.match(tail) or _SECOND_VERDICT_RE.search(tail):
        return None, text
    explanation = (tail if _sep else head).strip(" \t\n*_`|:-.")
    return m.group(1).upper(), explanation


# =============================================================================
# Phase 5: Insight Synthesis
# =============================================================================

def phase_synthesize(conn, all_embeddings, mem_by_id, execute=False, namespace=None):
    """Generate novel cross-domain insights from memory corpus. Returns stats dict."""
    stats = {"packet_size": 0, "insights_generated": 0}
    namespace = namespace or _namespace_of(mem_by_id)

    active = {mid: m for mid, m in mem_by_id.items() if m["status"] == "active"}
    if len(active) < 10:
        log("Phase 5: Not enough active memories for synthesis")
        return stats

    log("Phase 5: Insight synthesis (Nyx generation)...")

    # Select Nyx packet. diverse, high-signal memories
    packet_ids = _select_nyx_packet(conn, active, all_embeddings)
    stats["packet_size"] = len(packet_ids)
    log(f"  Nyx packet: {len(packet_ids)} memories across "
        f"{len(set(active[m]['project'] for m in packet_ids if m in active))} categories")

    if not execute:
        for mid in packet_ids:
            mem = active.get(mid, {})
            print(f"    #{mid} [{mem.get('project')}] {mem.get('content', '')[:80]}", flush=True)
        return stats

    # Build prompt
    parts = []
    for mid in packet_ids:
        mem = active[mid]
        parts.append(
            f"--- #{mid} [{mem['project']}] type:{mem.get('type', 'fact')} "
            f"imp:{mem.get('importance', 5)} ---\n"
            f"{mem['content'][:500]}"
        )

    memories_text = "\n\n".join(parts)
    prompt = (
        f"Nyx packet: {len(packet_ids)} memories from "
        f"{len(set(active[m]['project'] for m in packet_ids))} categories.\n\n"
        f"{memories_text}"
    )

    result = opus_chat(
        [
            {"role": "system", "content": _synthesis_prompt()},
            {"role": "user", "content": prompt},
        ],
        max_tokens=SYNTHESIS_MAX_TOKENS,
        temperature=0.5,  # slightly higher for creative synthesis
        phase="SYNTHESIZE",
    )

    if not result:
        log("  Synthesis returned empty")
        return stats

    # Parse and store individual insights, linking each via nyx_insights
    insights = _parse_insights(result)
    tag_str = f"synthesized,nyx-cycle,src:nyx-{time.strftime('%Y-%m-%d')}"
    source_ids_json = json.dumps(packet_ids)

    if insights:
        with _own_or_joined_tx(conn):
            for insight in insights:
                new_memory_id = conn.execute(
                    "INSERT INTO memories (namespace, project, content, tags, importance, "
                    "type, layer, consolidation_lock) "
                    "VALUES (?, 'personal', ?, ?, 5, 'learning', 'semantic', 1)",
                    (namespace, insight, tag_str),
                ).lastrowid
                # Link the new insight memory to the source packet via nyx_insights
                conn.execute(
                    "INSERT INTO nyx_insights (memory_id, source_ids, insight_type, "
                    "consolidation_type) VALUES (?, ?, 'synthesis', 'synthesis')",
                    (new_memory_id, source_ids_json),
                )
        for insight in insights:
            stats["insights_generated"] += 1
            log(f"  Insight: {insight[:100]}")

        # Embed new insights
        for row in conn.execute(
            "SELECT id, content, tags FROM memories WHERE tags LIKE ? AND status='active' "
            "AND namespace = ?",
            (f"%src:nyx-{time.strftime('%Y-%m-%d')}%", namespace)
        ).fetchall():
            try:
                text = prep_memory_text(
                    "personal", row[1], row[2],
                    mem_type="learning", layer="semantic",
                )
                emb = fastembed_embed([text])
                if emb and emb[0]:
                    thash = text_hash(text)
                    with _own_or_joined_tx(conn):
                        store_embeddings(conn, [("memory", row[0], thash, emb[0])],
                                         model=embed_model_id())
            except Exception as e:
                log(f"  Warning: embedding failed for insight #{row[0]}: {e}")

    log(f"Phase 5 done: {stats['insights_generated']} insights generated "
        f"from {stats['packet_size']} memories")
    return stats


def _select_nyx_packet(conn, active_memories, embeddings):
    """Select diverse, high-signal memories for synthesis."""
    scored = {}

    # Get recent links for link-boost
    link_counts = defaultdict(int)
    try:
        rows = conn.execute(
            "SELECT source_id, target_id FROM memory_links "
            "WHERE created_at > datetime('now', '-7 days', 'localtime')"
        ).fetchall()
        for s, t in rows:
            link_counts[s] += 1
            link_counts[t] += 1
    except Exception:
        pass

    for mid, m in active_memories.items():
        # Skip nyx-generated memories. only synthesize from originals
        if _is_nyx_generated(m):
            continue

        score = 0.0

        # Recency boost: recently accessed = "on the mind"
        if m.get("last_accessed"):
            try:
                days = conn.execute(
                    "SELECT julianday('now','localtime') - julianday(?)",
                    (m["last_accessed"],),
                ).fetchone()[0]
                score += max(0, 5 - days / 7)
            except Exception:
                pass

        # Importance
        score += m.get("importance", 5) * 0.3

        # New links boost
        score += link_counts.get(mid, 0) * 2

        # New memories boost
        try:
            days = conn.execute(
                "SELECT julianday('now','localtime') - julianday(?)",
                (m["created_at"],),
            ).fetchone()[0]
            if days < 14:
                score += 3
        except Exception:
            pass

        scored[mid] = score

    # Round-robin across categories for diversity
    by_project = defaultdict(list)
    for mid in sorted(scored, key=scored.get, reverse=True):
        by_project[active_memories[mid]["project"]].append(mid)

    selected = []
    while len(selected) < NYX_PACKET_SIZE:
        added = False
        for proj in sorted(by_project.keys()):
            if by_project[proj] and len(selected) < NYX_PACKET_SIZE:
                selected.append(by_project[proj].pop(0))
                added = True
        if not added:
            break

    return selected


def _parse_insights(text):
    """Parse insights from synthesis output.

    CML mode: insights are L:-prefixed lines (possibly with continuation lines).
    Prose mode: insights are blank-line-separated paragraphs.
    """
    if CML_MODE == "off":
        # Split on blank lines; each non-empty chunk is one insight.
        chunks = [c.strip() for c in text.strip().split("\n\n")]
        return [c for c in chunks if c]

    insights = []
    current = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.startswith("L:") or line.startswith("L :"):
            if current:
                insights.append("\n".join(current))
            current = [line]
        elif current and line:
            current.append(line)

    if current:
        insights.append("\n".join(current))
    return insights
