"""
Mnemos CLI: store/search/get/update/stats plus bulk_rewrite/list_tags
maintenance from the command line.

Usage:
    mnemos add --project dev "F:Mnemos uses sqlite-vec"
    mnemos search "vector storage" --project dev
    mnemos get 42
    mnemos stats
    mnemos serve  # start MCP server on stdio
"""

import argparse
import json
import os
import sys

from .core import Mnemos
from .constants import (
    VALID_TYPES, VALID_LAYERS, DEFAULT_NAMESPACE, DEFAULT_DB_PATH,
    DEFAULT_SELF, DEFAULT_AGENT, self_namespace,
)


def _ensure_utf8_output():
    """Reconfigure non-UTF-8 stdout/stderr to UTF-8 with replacement.

    CML glyphs and multilingual content raise UnicodeEncodeError on
    cp1252-encoded streams (Windows consoles and redirected output),
    aborting whole commands. No-op on UTF-8 streams and on streams
    without reconfigure (pipes wrapped by tests, exotic runners)."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def cmd_add(mnemos, args):
    result = mnemos.store_memory(
        project=args.project,
        content=args.content,
        tags=args.tags or "",
        importance=args.importance or 5,
        mem_type=args.type or "fact",
        layer=args.layer or "semantic",
        verified=args.verified,
        subcategory=args.subcategory,
        valid_from=args.valid_from,
        valid_until=args.valid_until,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_search(mnemos, args):
    result = mnemos.search(
        query=args.query,
        project=args.project,
        subcategory=args.subcategory,
        type_filter=args.type,
        layer=args.layer,
        valid_only=not getattr(args, "include_expired", False),
        search_mode=args.mode,
        limit=args.limit,
        expand_merged=args.expand_merged,
        snippet_chars=getattr(args, "snippet_chars", None),
        include_linked=getattr(args, "include_linked", False),
        include_audit_links=getattr(args, "audit_links", False),
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Found {result.get('count', 0)} results (mode: {result.get('search_mode')})")
        for r in result.get("results", []):
            mid = r.get("id")
            project = r.get("project", "")
            content = (r.get("content") or "")[:120]
            print(f"  #{mid} [{project}] {content}")


def cmd_mark_cited(mnemos, args):
    """Feed citation verdicts into the retrieval log.

    Reads JSON from stdin: {"pairs": [[query, memory_id], ...],
    "since": "YYYY-MM-DD HH:MM:SS" (optional), "uncited_zero": bool}.
    Built for a harness Stop hook that scans the reply for the memory ids
    it cited after each search; pure SQL, no model load.
    """
    payload = json.load(sys.stdin)
    pairs = [(p[0], int(p[1])) for p in payload.get("pairs", [])]
    result = mnemos.mark_cited(
        pairs,
        since=payload.get("since"),
        uncited_zero=bool(payload.get("uncited_zero", args.uncited_zero)),
    )
    print(json.dumps(result))


def cmd_retrieval_report(mnemos, args):
    report = mnemos.retrieval_report(days=args.days)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    if not report:
        print("retrieval log unavailable on this store")
        return
    print(f"Retrieval report, last {report['days']} days (since {report['since']})")
    print(f"  search events: {report['events']}  rows: {report['rows']}")
    print(f"  judged: {report['judged_events']}  cited: {report['cited_events']}  "
          f"surfaced-not-cited: {report['surfaced_not_cited_events']}")
    if "mrr" in report:
        print("  recall@1 {recall_at_1:.3f}  @3 {recall_at_3:.3f}  @5 {recall_at_5:.3f}  "
              "@10 {recall_at_10:.3f}  MRR {mrr:.3f}".format(**report))
    else:
        print("  no cited events yet; feed verdicts with `mnemos mark-cited`")


def cmd_get(mnemos, args):
    result = mnemos.get(args.id)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_update(mnemos, args):
    fields = {}
    if getattr(args, "confirm", False):
        fields["confirmed"] = True
    if getattr(args, "verified", False):
        fields["verified"] = True
    for k in ("content", "project", "tags", "importance", "status", "type",
              "layer", "subcategory", "valid_from", "valid_until"):
        v = getattr(args, k, None)
        if v is not None:
            fields[k] = v
    for k in getattr(args, "clear", None) or []:
        fields[k] = None
    result = mnemos.update(args.id, **fields)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_undo(mnemos, args):
    result = mnemos.undo(args.op_id, force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if "error" in result:
        sys.exit(1)


def cmd_history(mnemos, args):
    rows = mnemos.history(op_id=args.op, memory_id=args.id, limit=args.limit)
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    for r in rows:
        old = str(r["old_value"])
        print(f"{r['created_at']}  {r['op_id']}  {r['operation']}  #{r['memory_id']} "
              f"{r['field']}: {old[:80]}{' ...' if len(old) > 80 else ''}")


def cmd_delete(mnemos, args):
    result = mnemos.delete(args.id, hard=args.hard)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_stats(mnemos, args):
    print(json.dumps(mnemos.stats(), indent=2, ensure_ascii=False))


def cmd_tags(mnemos, args):
    tags = mnemos.list_tags(
        project=args.project, min_count=args.min_count,
        order_by=args.order_by, limit=args.limit,
    )
    if args.json:
        print(json.dumps(tags, indent=2, ensure_ascii=False))
    else:
        if not tags:
            print("(no tags)")
            return
        for t in tags:
            print(f"  {t['count']:5d}  {t['tag']}  (example #{t['example_id']})")


def cmd_briefing(mnemos, args):
    print(mnemos.briefing(project=args.project, budget_chars=args.budget,
                          valid_only=not args.include_expired))


def cmd_digest(mnemos, args):
    rows = mnemos.digest(days=args.days, project=args.project)
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print(f"# Digest, last {args.days} day(s) ({len(rows)} memories)\n")
        for r in rows:
            print(f"  #{r['id']} [{r['project']}] ({r['created_at']}) {r['content'][:120]}")


def cmd_map(mnemos, args):
    m = mnemos.map()
    if args.json:
        print(json.dumps(m, indent=2, ensure_ascii=False))
        return
    print("# Mnemos memory map\n")
    for project, info in sorted(m.items()):
        print(f"## {project} ({info['total']})")
        for sub, n in info.get("subcategories", {}).items():
            print(f"  {sub}: {n}")
        print()


def cmd_embed_status(mnemos, args):
    print(json.dumps(mnemos.embed_status(), indent=2, ensure_ascii=False))


def cmd_reindex_archived(mnemos, args):
    print(json.dumps(mnemos.reindex_archived(rebuild=args.rebuild,
                                             all_namespaces=args.all_namespaces),
                     indent=2, ensure_ascii=False))


def cmd_embed_fill(mnemos, args):
    result = mnemos.embed_fill(limit=args.limit, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, ensure_ascii=False))


SETTABLE = {
    "reranker_model": "cross-encoder the store declares it needs "
                      "(e.g. jinaai/jina-reranker-v2-base-multilingual for "
                      "multilingual content); explicit MNEMOS_RERANKER_MODEL "
                      "env still overrides",
}


def cmd_settings(mnemos, args):
    store = mnemos.store
    if not hasattr(store, "get_store_setting"):
        print("settings require the SQLite backend"); return
    if args.action == "list":
        out = {k: store.get_store_setting(k) for k in SETTABLE}
        print(json.dumps(out, indent=2)); return
    if args.key not in SETTABLE:
        print(f"unknown setting '{args.key}'; known: {', '.join(SETTABLE)}"); return
    if args.action == "get":
        print(json.dumps({args.key: store.get_store_setting(args.key)})); return
    if args.action == "unset":
        store.set_store_setting(args.key, None)
        print(json.dumps({args.key: None, "status": "unset"})); return
    store.set_store_setting(args.key, args.value)
    print(json.dumps({args.key: args.value, "status": "set",
                      "note": "takes effect on next process start; explicit "
                              "MNEMOS_RERANKER_MODEL env overrides it"}))


def cmd_reembed(mnemos, args):
    result = mnemos.reembed(batch_size=args.batch_size,
                            backup=not args.no_backup,
                            dry_run=args.dry_run,
                            all_namespaces=args.all_namespaces)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_remediate_oversized(mnemos, args):
    result = mnemos.remediate_oversized(
        min_size=args.min_size, max_size=args.max_size,
        dry_run=args.dry_run, limit=args.limit,
        include_archived=args.include_archived, hard=args.hard,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_backup(mnemos, args):
    if not hasattr(mnemos.store, "backup"):
        print("backup requires the SQLite backend")
        return
    dest = mnemos.store.backup(args.dest)
    print(f"WAL-safe snapshot written: {dest}")


def cmd_move(args):
    """Relocate the store file. Runs without a Mnemos instance: the CLI's own
    connection would hold the lock the move needs."""
    import sqlite3
    from .storage.move import StoreBusyError, move_database
    src = args.db or DEFAULT_DB_PATH
    try:
        result = move_database(src, args.dest, link=not args.no_link)
    except StoreBusyError as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(1)
    except (OSError, RuntimeError, sqlite3.Error) as e:
        print(f"move failed: {e}", file=sys.stderr)
        sys.exit(1)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if result["status"] == "already-there":
        print(f"Already at {result['dest']}, nothing to do.")
        return
    print(f"Moved {result['source']} -> {result['dest']} "
          f"({result['tables']} tables, {result['rows']} rows verified)")
    print(f"Old file kept as {result['kept']}; delete it once the new location is confirmed.")
    if result["journal_mode"] == "wal":
        print("The kept file is now in rollback-journal mode, so a process that still "
              "holds it gets an error instead of writing into it.")
    if result["link"]:
        print(f"Symlink left at {result['link']} so a stale config still reaches the store.")
    elif result["link_error"]:
        print(f"WARNING: no symlink at the old path ({result['link_error']}). "
              "Anything still configured with the old path will create an empty database there.")
    print("Point MNEMOS_DB at the new location wherever it is set:")
    print(f"  export MNEMOS_DB={result['dest']}")


def cmd_doctor(mnemos, args):
    report = mnemos.doctor(migrate=getattr(args, "migrate", False))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    print(f"# Mnemos doctor (namespace: {report['namespace']})")
    print(f"\nStatus: {report['status']}\n")
    if report.get("backup"):
        print(f"Pre-migration backup: {report['backup']}\n")
    if report.get("checks"):
        print("Checks:")
        for c in report["checks"]:
            print(f"  ok  {c}")
    if report.get("migrations_applied"):
        print("\nMigrations applied:")
        for m in report["migrations_applied"]:
            print(f"  +   {m}")
    if report.get("issues"):
        print("\nIssues:")
        for i in report["issues"]:
            print(f"  !!  {i}")
        if not getattr(args, "migrate", False):
            print("\nRun `mnemos doctor --migrate` to apply safe fixes.")


def cmd_prime(mnemos, args):
    rows = mnemos.prime(args.context, project=args.project, limit=args.limit)
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        for r in rows:
            print(f"  #{r['id']} [{r['project']}] {r['content'][:120]}")


def cmd_consolidate(mnemos, args):
    phases = None
    if args.phases:
        phases = {int(p) for p in args.phases.split(",")}
    elif args.nyx:
        phases = {1, 2, 3, 4, 5, 6}
    try:
        stats = mnemos.consolidate(
            execute=args.execute,
            phases=phases,
            surge=args.surge,
            project=args.project,
        )
    except RuntimeError as e:
        # v10.4.0: loud-fail on missing LLM config. One-line stderr message
        # (no traceback) and exit code 2 so cron / shell hooks can detect.
        print(f"mnemos consolidate: {e}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(stats, indent=2, default=str, ensure_ascii=False))


def cmd_ingest(mnemos, args):
    from .ingest import ingest_path
    stats = ingest_path(
        mnemos,
        args.path,
        project=args.project or "ingested",
        subcategory=args.subcategory,
        pattern=args.pattern or "*",
        recursive=args.recursive,
        chunk_chars=args.chunk,
        importance=args.importance or 4,
        skip_dedup=not args.dedup,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return
    label = "DRY RUN" if args.dry_run else "EXECUTED"
    print(f"# Ingest report ({label})")
    print(f"  Files scanned:  {stats.get('files', 0)}")
    print(f"  Chunks created: {stats.get('chunks', 0)}")
    print(f"  Stored:         {stats.get('stored', 0)}")
    print(f"  Skipped:        {stats.get('skipped', 0)}")
    print(f"  Errors:         {stats.get('errors', 0)}")
    if stats.get("by_extension"):
        print(f"  By extension:")
        for ext, n in sorted(stats["by_extension"].items(), key=lambda x: -x[1]):
            print(f"    {ext}: {n}")


def cmd_serve(mnemos, args):
    if getattr(args, "http", None) or getattr(args, "unix", None):
        from . import http_server
        http_server.serve(http=args.http, unix=args.unix)
        return
    from . import mcp_server
    mcp_server.main()


def main(argv=None):
    _ensure_utf8_output()
    parser = argparse.ArgumentParser(prog="mnemos", description="Mnemos memory system CLI")
    parser.add_argument("--self", dest="self_ns", action="store_true",
                        help="operate on the agent's own namespace (self:<MNEMOS_AGENT>) "
                             "instead of MNEMOS_NAMESPACE; needs MNEMOS_SELF=1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # add
    p = sub.add_parser("add", help="Store a new memory")
    p.add_argument("--project", "-p", required=True)
    p.add_argument("content")
    p.add_argument("--tags", "-t")
    p.add_argument("--importance", "-i", type=int, choices=range(1, 11))
    p.add_argument("--type", choices=sorted(VALID_TYPES))
    p.add_argument("--layer", choices=sorted(VALID_LAYERS))
    p.add_argument("--verified", action="store_true")
    p.add_argument("--subcategory", "--sub")
    p.add_argument("--valid-from")
    p.add_argument("--valid-until")
    p.set_defaults(fn=cmd_add)

    # search
    p = sub.add_parser("search", help="Search memories")
    p.add_argument("query")
    p.add_argument("--project", "-p")
    p.add_argument("--subcategory", "--sub")
    p.add_argument("--type", choices=sorted(VALID_TYPES))
    p.add_argument("--layer", choices=sorted(VALID_LAYERS))
    p.add_argument("--include-expired", action="store_true",
                   help="Also return expired and not-yet-valid memories (history)")
    p.add_argument("--mode", choices=["fts", "vec", "hybrid"])
    p.add_argument("--limit", "-l", type=int, default=20)
    p.add_argument("--expand-merged", action="store_true",
                   help="Tier-2 recall: enrich consolidated memories with their source originals")
    p.add_argument("--snippet-chars", type=int, default=None,
                   help="Replace result content with a query-matched window of ~N chars")
    p.add_argument("--audit-links", action="store_true",
                   help="Also show Nyx audit links (contradiction-cleared)")
    p.add_argument("--include-linked", action="store_true",
                   help="Fold first-hop linked memories into each result as summaries")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_search)

    # get
    p = sub.add_parser("mark-cited",
                       help="Mark retrievals as used from citations (JSON on stdin: "
                            "{pairs:[[query,id],...], since?, uncited_zero?})")
    p.add_argument("--uncited-zero", action="store_true",
                   help="also mark the unjudged rows of those queries as not useful")
    p.set_defaults(fn=cmd_mark_cited)

    p = sub.add_parser("retrieval-report",
                       help="Recall@k and MRR of real searches, from the retrieval log")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_retrieval_report)

    p = sub.add_parser("get", help="Get a memory by ID")
    p.add_argument("id", type=int)
    p.set_defaults(fn=cmd_get)

    # update
    p = sub.add_parser("update", help="Update a memory")
    p.add_argument("id", type=int)
    p.add_argument("--verified", action="store_true",
                   help="Mark verified against a source or by the user; also confirms")
    p.add_argument("--confirm", action="store_true",
                   help="Record explicit verification now, not merely a read")
    p.add_argument("--content")
    p.add_argument("--project", "-p")
    p.add_argument("--tags", "-t")
    p.add_argument("--importance", "-i", type=int, choices=range(1, 11))
    p.add_argument("--status", choices=["active", "archived"])
    p.add_argument("--type", choices=sorted(VALID_TYPES))
    p.add_argument("--layer", choices=sorted(VALID_LAYERS))
    p.add_argument("--subcategory", "--sub")
    p.add_argument("--valid-from")
    p.add_argument("--valid-until")
    p.add_argument("--clear", action="append",
                   choices=["valid_from", "valid_until", "subcategory"],
                   help="Unset a field (repeatable); clearing valid_until restores a memory to default search")
    p.set_defaults(fn=cmd_update)

    p = sub.add_parser("undo", help="Restore the values one operation (update, bulk rewrite, series expiry) overwrote")
    p.add_argument("op_id")
    p.add_argument("--force", action="store_true",
                   help="Restore even if the fields were changed again since")
    p.set_defaults(fn=cmd_undo)

    p = sub.add_parser("history", help="Recorded previous field values, newest first")
    p.add_argument("--op", help="Only this operation id")
    p.add_argument("--id", type=int, help="Only this memory")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_history)

    # delete
    p = sub.add_parser("delete", help="Archive (default) or hard-delete a memory")
    p.add_argument("id", type=int)
    p.add_argument("--hard", action="store_true")
    p.set_defaults(fn=cmd_delete)

    # stats
    p = sub.add_parser("stats", help="Show memory statistics")
    p.set_defaults(fn=cmd_stats)

    # tags
    p = sub.add_parser("tags", help="List unique tags with usage counts (discover tag conventions)")
    p.add_argument("--project", "-p")
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--order-by", choices=["count", "alpha"], default="count")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_tags)

    # briefing
    p = sub.add_parser("briefing", help="Compact session-start briefing (~370 tokens)")
    p.add_argument("--project", "-p")
    p.add_argument("--budget", type=int, default=1300, help="Char budget (default 1300)")
    p.add_argument("--include-expired", action="store_true",
                   help="Also list memories whose validity window has passed or not started")
    p.set_defaults(fn=cmd_briefing)

    # digest
    p = sub.add_parser("digest", help="Recent memories from last N days")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--project", "-p")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_digest)

    # map
    p = sub.add_parser("map", help="Topic index by project/subcategory")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_map)

    # embed-status
    p = sub.add_parser("embed-status", help="Embedding coverage report")
    p.set_defaults(fn=cmd_embed_status)

    # reindex-archived
    p = sub.add_parser("reindex-archived",
                       help="Backfill the tier-2 archived vector index (embed all archived memories)")
    p.add_argument("--rebuild", action="store_true",
                   help="Re-embed every archived memory (required after a model/dimension "
                        "switch; backfill alone cannot repair one)")
    p.add_argument("--all-namespaces", action="store_true",
                   help="With --rebuild: every namespace in the store, needed when the width changes")
    p.set_defaults(fn=cmd_reindex_archived)

    # embed-fill
    p = sub.add_parser("embed-fill",
                       help="Backfill vectors for active memories that have none (the rows embed-status reports as missing)")
    p.add_argument("--limit", type=int, default=None, help="Process at most N memories")
    p.add_argument("--dry-run", action="store_true",
                   help="Report how many are missing without embedding anything")
    p.set_defaults(fn=cmd_embed_fill)

    # settings
    p = sub.add_parser("settings",
                       help="Store-declared preferences (survive every launch context, unlike env vars)")
    p.add_argument("action", choices=["get", "set", "unset", "list"])
    p.add_argument("key", nargs="?", default="")
    p.add_argument("value", nargs="?", default="")
    p.set_defaults(fn=cmd_settings)

    # reembed
    p = sub.add_parser("reembed",
                       help="Re-embed this namespace, active and archived, under the current model/dims "
                            "(use after switching MNEMOS_EMBED_MODEL; embed-fill cannot do this)")
    p.add_argument("--batch-size", type=int, default=64, help="Memories per embedding batch")
    p.add_argument("--no-backup", action="store_true",
                   help="Skip the pre-rebuild snapshot (not recommended)")
    p.add_argument("--all-namespaces", action="store_true",
                   help="Every namespace in the store; required when the vector width changes "
                        "and the store holds more than one")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be rebuilt without touching the index")
    p.set_defaults(fn=cmd_reembed)

    # remediate-oversized
    p = sub.add_parser("remediate-oversized",
                       help="Split existing oversized memories into atomic siblings (size-guard backfill)")
    p.add_argument("--min-size", type=int, default=4000,
                   help="Split memories larger than this many chars (default 4000)")
    p.add_argument("--max-size", type=int, default=None,
                   help="Only memories up to this size (defer giants to a later pass)")
    p.add_argument("--limit", type=int, default=None, help="Process at most N memories")
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be split without changing anything")
    p.add_argument("--include-archived", action="store_true",
                   help="Also split archived (tier-2) memories; children stay archived")
    p.add_argument("--hard", action="store_true",
                   help="Sentence-split over-target single lines (last resort for un-line-splittable blobs)")
    p.set_defaults(fn=cmd_remediate_oversized)

    # backup
    p = sub.add_parser("backup",
                       help="Write a WAL-safe consistent snapshot of the DB (use instead of `cp` on a live DB)")
    p.add_argument("dest", help="Destination path for the snapshot")
    p.set_defaults(fn=cmd_backup)

    # move
    p = sub.add_parser("move",
                       help="Relocate the store safely: refuses while it is in use, verifies the copy, "
                            "keeps the old file and leaves a symlink (use instead of `mv` on a live DB)")
    p.add_argument("dest", help="New path, or an existing directory (the file name is kept)")
    p.add_argument("--db", help="Database to move (default: MNEMOS_DB). Works on any SQLite file")
    p.add_argument("--no-link", action="store_true",
                   help="Do not leave a symlink at the old path")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_move, needs_store=False)

    # doctor
    p = sub.add_parser("doctor", help="Health check (and optional self-repair of schema drift)")
    p.add_argument("--migrate", action="store_true",
                   help="Apply safe fixes for detected schema drift (backfills missing columns, creates missing aux tables, rebuilds out-of-sync FTS index). Creates a pre-migration DB backup before any changes.")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_doctor)

    # prime
    p = sub.add_parser("prime", help="Predictive priming, find context-relevant memories")
    p.add_argument("context", help="Context string (e.g., current task description)")
    p.add_argument("--project", "-p")
    p.add_argument("--limit", "-l", type=int, default=5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_prime)

    # consolidate (Nyx cycle)
    p = sub.add_parser("consolidate", help="Run Nyx cycle (requires LLM for phases 2-5; phase 6 is SQL-only bookkeeping)")
    p.add_argument("--execute", action="store_true", help="Apply changes (default: dry run)")
    p.add_argument("--phases", help="Comma-separated phases 1..6 (e.g., 2,3,6 = dedup+weave+bookkeeping)")
    p.add_argument("--nyx", action="store_true", help="Include synthesis (phase 5)")
    p.add_argument("--surge", action="store_true", help="Force surge mode (higher LLM call limits)")
    p.add_argument("--project", "-p")
    p.set_defaults(fn=cmd_consolidate)

    # ingest
    p = sub.add_parser("ingest", help="Ingest text files into Mnemos as memories")
    p.add_argument("path", help="File or directory to ingest")
    p.add_argument("--project", "-p", help="Project to store under (default: ingested)")
    p.add_argument("--subcategory", "--sub", help="Subcategory (default: source folder name)")
    p.add_argument("--pattern", help='Glob pattern, e.g., "*.md" (default: *)')
    p.add_argument("--recursive", "-r", action="store_true", help="Walk subdirectories")
    p.add_argument("--chunk", type=int, default=2000, help="Max chars per chunk (0 = no chunking)")
    p.add_argument("--importance", "-i", type=int, choices=range(1, 11), help="Default importance (default 4)")
    p.add_argument("--dedup", action="store_true", help="Run dedup check (slower; default off for bulk)")
    p.add_argument("--dry-run", action="store_true", help="Show what would happen without storing")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ingest)

    # serve
    p = sub.add_parser("serve", help="Start MCP server (stdio by default; --http/--unix for a shared multi-harness server)")
    p.add_argument("--http", metavar="HOST:PORT", help="serve streamable HTTP on HOST:PORT (localhost only unless MNEMOS_HTTP_ALLOW_NONLOCAL=1); models load once for all attached harnesses")
    p.add_argument("--unix", metavar="PATH", help="serve streamable HTTP on a user-only (0600) unix socket")
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    # v10.4.2: honor MNEMOS_NAMESPACE env (the MCP server already does;
    # without this the CLI silently used DEFAULT_NAMESPACE and reported 0
    # for every command on a non-default-namespace database).
    if not getattr(args, "needs_store", True):
        args.fn(args)
        return
    namespace = os.environ.get("MNEMOS_NAMESPACE", DEFAULT_NAMESPACE)
    if getattr(args, "self_ns", False):
        if not DEFAULT_SELF:
            parser.error("--self needs MNEMOS_SELF=1 (self memory is off)")
        if not DEFAULT_AGENT:
            parser.error("--self needs MNEMOS_AGENT=<name> to know whose self namespace")
        namespace = self_namespace(DEFAULT_AGENT)
    mnemos = Mnemos(namespace=namespace)
    try:
        args.fn(mnemos, args)
    finally:
        mnemos.close()


if __name__ == "__main__":
    main()
