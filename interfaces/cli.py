from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from localmem.adapters.providers.ollama import list_ollama_models
from localmem.adapters.storage.sqlite_store import SQLiteMemoryStore
from localmem.config import LocalMemConfig
from localmem.core.engine import Memory

app = typer.Typer(
    name="localmem",
    help="Zero-infra, 100% local semantic memory engine with deterministic guardrails and MCP.",
    no_args_is_help=True,
)


def _load_config(db: Path | None) -> LocalMemConfig:
    cfg = LocalMemConfig()
    if db is not None:
        cfg = cfg.model_copy(update={"db_path": db})
    return LocalMemConfig.model_validate(cfg.model_dump())


@app.command()
def doctor(
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite DB file.")] = None,
) -> None:
    """Diagnose SQLite, sqlite-vec, FTS5, and local Ollama models."""
    cfg = _load_config(db)
    ok = True

    typer.echo(f"DB path:        {cfg.db_path}")
    typer.echo(f"Ollama URL:     {cfg.ollama_url} (strict_local={cfg.strict_local})")
    typer.echo(f"SLM model:      {cfg.llm_model}")
    typer.echo(f"Embed model:    {cfg.embed_model} (dim={cfg.embed_dim})")
    typer.echo(f"SQLite version: {sqlite3.sqlite_version}")

    try:
        with SQLiteMemoryStore(
            ":memory:", embed_model=cfg.embed_model, embed_dim=cfg.embed_dim
        ) as probe:
            probe.initialize()
            probe.check_fts_integrity()
        typer.echo("[OK] sqlite-vec + FTS5 loaded and verified.")
    except Exception as exc:
        ok = False
        typer.echo(f"[FAIL] SQLite/sqlite-vec check failed: {exc}", err=True)

    try:
        installed = list_ollama_models(host=cfg.ollama_url)
        typer.echo(f"[OK] Ollama reachable ({len(installed)} models installed).")
        for required in (cfg.llm_model, cfg.embed_model):
            found = any(m == required or m.startswith(f"{required}:") for m in installed)
            if found:
                typer.echo(f"  [OK] Model available: {required}")
            else:
                ok = False
                typer.echo(
                    f"  [WARN] Model missing: {required} -> run `ollama pull {required}`",
                    err=True,
                )
    except Exception as exc:
        ok = False
        typer.echo(f"[FAIL] Ollama unreachable at {cfg.ollama_url}: {exc}", err=True)

    raise typer.Exit(code=0 if ok else 1)


@app.command()
def init(
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite DB file.")] = None,
) -> None:
    """Initialize the SQLite database and metadata schema."""
    cfg = _load_config(db)
    with SQLiteMemoryStore(
        cfg.db_path, embed_model=cfg.embed_model, embed_dim=cfg.embed_dim
    ) as store:
        store.initialize()
        stats = store.get_stats()
    typer.echo(
        f"Initialized localmem DB at {cfg.db_path} "
        f"(schema v{stats.schema_version}, embed={stats.embed_model}[{stats.embed_dim}])."
    )


@app.command()
def remember(
    message: Annotated[str, typer.Argument(help="User message to extract and store.")],
    user: Annotated[str, typer.Option("--user", "-u")] = "default",
    agent: Annotated[str, typer.Option("--agent", "-a")] = "default",
    db: Annotated[Path | None, typer.Option("--db")] = None,
) -> None:
    """Extract durable facts from a message and persist them synchronously."""
    cfg = _load_config(db)
    with Memory(config=cfg) as mem:
        saved = mem.add(message, user_id=user, agent_id=agent)
    if not saved:
        typer.echo("No durable memory changes recorded.")
        return
    for rec in saved:
        slot = f" [{rec.slot_key}]" if rec.slot_key else ""
        typer.echo(f"[#{rec.id}]{slot} {rec.content}")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Query to search active memories.")],
    user: Annotated[str, typer.Option("--user", "-u")] = "default",
    agent: Annotated[str, typer.Option("--agent", "-a")] = "default",
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 600,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    db: Annotated[Path | None, typer.Option("--db")] = None,
) -> None:
    """Search active memories via hybrid vec0 + FTS5 + RRF (100% read-only)."""
    cfg = _load_config(db)
    with Memory(config=cfg) as mem:
        result = mem.search(
            query, user_id=user, agent_id=agent, top_k=top_k, max_tokens=max_tokens
        )
    if as_json:
        payload = {
            "memories": [
                {
                    "id": item.record.id,
                    "fact": item.record.content,
                    "category": item.record.category.value,
                    "slot_key": item.record.slot_key,
                    "recorded_at": item.record.recorded_at.isoformat(),
                    "valid_from": (
                        item.record.valid_from.isoformat() if item.record.valid_from else None
                    ),
                    "relevance": round(item.relevance_score, 6),
                }
                for item in result.items
            ],
            "total_candidates": result.total_candidates,
            "total_tokens": result.total_tokens,
            "truncated": result.truncated,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    block = result.to_prompt_block()
    typer.echo(block if block else "No matching active memories found.")


@app.command()
def history(
    user: Annotated[str, typer.Option("--user", "-u")] = "default",
    limit: Annotated[int, typer.Option("--limit", "-n")] = 20,
    db: Annotated[Path | None, typer.Option("--db")] = None,
) -> None:
    """Inspect the bitemporal audit log for a user."""
    cfg = _load_config(db)
    with SQLiteMemoryStore(
        cfg.db_path, embed_model=cfg.embed_model, embed_dim=cfg.embed_dim
    ) as store:
        store.initialize()
        events = store.get_history(user, limit=limit)
    if not events:
        typer.echo("No audit events found.")
        return
    for ev in events:
        prev = f" (prev=#{ev.previous_memory_id})" if ev.previous_memory_id else ""
        typer.echo(
            f"{ev.created_at.strftime('%Y-%m-%d %H:%M:%S')} | {ev.action.value:9s} "
            f"| #{ev.memory_id}{prev} | {ev.new_content or '<scrubbed>'}"
        )


@app.command()
def forget(
    memory_id: Annotated[int, typer.Argument(help="Memory ID to scrub permanently.")],
    user: Annotated[str, typer.Option("--user", "-u")] = "default",
    agent: Annotated[str, typer.Option("--agent", "-a")] = "default",
    db: Annotated[Path | None, typer.Option("--db")] = None,
) -> None:
    """Permanently scrub a memory across SQLite, FTS5, vec0, and audit history."""
    cfg = _load_config(db)
    with SQLiteMemoryStore(
        cfg.db_path, embed_model=cfg.embed_model, embed_dim=cfg.embed_dim
    ) as store:
        store.initialize()
        deleted = store.forget(user_id=user, agent_id=agent, memory_id=memory_id)
    typer.echo(f"Scrubbed memory #{memory_id}." if deleted else f"Memory #{memory_id} not found.")


@app.command()
def stats(
    db: Annotated[Path | None, typer.Option("--db")] = None,
) -> None:
    """Display database memory and ingestion queue statistics."""
    cfg = _load_config(db)
    with SQLiteMemoryStore(
        cfg.db_path, embed_model=cfg.embed_model, embed_dim=cfg.embed_dim
    ) as store:
        store.initialize()
        st = store.get_stats()
    typer.echo(json.dumps(st.model_dump(), indent=2))


@app.command()
def mcp(
    db: Annotated[Path | None, typer.Option("--db", help="Path to SQLite DB file.")] = None,
) -> None:
    """Start the localmem MCP server over stdio."""
    from localmem.interfaces.mcp_server import run_mcp_stdio

    cfg = _load_config(db)
    run_mcp_stdio(cfg)
