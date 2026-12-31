from __future__ import annotations

import json
import logging
from typing import Any

from localmem.config import LocalMemConfig
from localmem.core.engine import Memory
from localmem.logging import configure_logging


def create_mcp_server(config: LocalMemConfig) -> Any:
    """Build the localmem FastMCP server exposing a minimal, high-signal tool surface."""
    configure_logging(logging.INFO)
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "MCP optional dependency not installed. Run: pip install 'localmem[mcp]'"
        ) from exc

    server = FastMCP("localmem")

    @server.tool(
        name="memory_search",
        description=(
            "Search active long-term user memories using hybrid vector + lexical retrieval. "
            "Call this before answering personalized questions or recalling prior preferences."
        ),
    )
    def memory_search(
        query: str,
        user_id: str = config.default_user_id,
        agent_id: str = config.default_agent_id,
        top_k: int = 5,
        max_tokens: int = config.default_max_tokens,
    ) -> str:
        with Memory(config=config) as mem:
            result = mem.search(
                query,
                user_id=user_id,
                agent_id=agent_id,
                top_k=top_k,
                max_tokens=max_tokens,
            )
        payload = {
            "memories": [
                {
                    "id": item.record.id,
                    "fact": item.record.content,
                    "category": item.record.category.value,
                    "slot_key": item.record.slot_key,
                    "recorded_at": item.record.recorded_at.strftime("%Y-%m-%d"),
                    "valid_from": (
                        item.record.valid_from.strftime("%Y-%m-%d")
                        if item.record.valid_from
                        else None
                    ),
                    "relevance": round(item.relevance_score, 6),
                }
                for item in result.items
            ],
            "total_candidates": result.total_candidates,
            "total_tokens": result.total_tokens,
            "truncated": result.truncated,
        }
        return json.dumps(payload, ensure_ascii=False)

    @server.tool(
        name="memory_remember",
        description=(
            "Extract durable facts from a user statement and persist or supersede active memories. "
            "Avoid calling for greetings, filler, or transient moods."
        ),
    )
    def memory_remember(
        message: str,
        user_id: str = config.default_user_id,
        agent_id: str = config.default_agent_id,
        async_mode: bool = False,
        idempotency_key: str | None = None,
    ) -> str:
        with Memory(config=config) as mem:
            if async_mode:
                job_id = mem.add_async(
                    message,
                    user_id=user_id,
                    agent_id=agent_id,
                    idempotency_key=idempotency_key,
                )
                return json.dumps({"status": "queued", "job_id": job_id})

            saved = mem.add(message, user_id=user_id, agent_id=agent_id)
            return json.dumps(
                {
                    "status": "processed",
                    "saved": [
                        {
                            "id": rec.id,
                            "fact": rec.content,
                            "slot_key": rec.slot_key,
                        }
                        for rec in saved
                    ],
                },
                ensure_ascii=False,
            )

    @server.tool(
        name="memory_history",
        description="Inspect the bitemporal audit log of memory additions, updates, and deletions.",
    )
    def memory_history(
        user_id: str = config.default_user_id,
        limit: int = 20,
    ) -> str:
        with Memory(config=config) as mem:
            events = mem.history(user_id=user_id, limit=limit)
        payload = [
            {
                "id": ev.id,
                "memory_id": ev.memory_id,
                "previous_memory_id": ev.previous_memory_id,
                "action": ev.action.value,
                "old_content": ev.old_content,
                "new_content": ev.new_content,
                "created_at": ev.created_at.isoformat(),
            }
            for ev in events
        ]
        return json.dumps(payload, ensure_ascii=False)

    @server.tool(
        name="memory_forget",
        description=(
            "Permanently scrub a specific memory ID from storage, vector index, FTS5, and audit "
            "content. Use ONLY when the user explicitly requests forgetting something."
        ),
    )
    def memory_forget(
        memory_id: int,
        user_id: str = config.default_user_id,
        agent_id: str = config.default_agent_id,
        reason: str = "explicit_mcp_forget",
    ) -> str:
        with Memory(config=config) as mem:
            deleted = mem.forget(
                memory_id,
                user_id=user_id,
                agent_id=agent_id,
                reason=reason,
            )
        return json.dumps({"memory_id": memory_id, "scrubbed": deleted})

    @server.tool(
        name="memory_status",
        description="Inspect localmem storage statistics, active counts, queue depth, and models.",
    )
    def memory_status() -> str:
        with Memory(config=config) as mem:
            st = mem.stats()
        return json.dumps(st.model_dump(), ensure_ascii=False)

    return server


def run_mcp_stdio(config: LocalMemConfig) -> None:
    """Run the MCP server over STDIO (stdout reserved strictly for JSON-RPC frames)."""
    server = create_mcp_server(config)
    server.run(transport="stdio")
