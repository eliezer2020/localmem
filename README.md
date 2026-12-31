# localmem
A self-contained, local-first semantic memory engine with deterministic state management

## Why `localmem`? (vs. Mem0 & LangMem)

| Feature | Mem0 | LangMem | `localmem` |
| :--- | :--- | :--- | :--- |
| **Core Approach** | Cloud-first SaaS + Open-Core SDK | Memory primitives for LangGraph | Self-contained local memory engine |
| **Dependencies** | Vector DB + LLM API (or cloud) | LangChain / LangGraph / Trustcall | **Zero-framework** (SQLite + Ollama) |
| **Storage & Search** | Managed / external vector DBs | `AsyncSqliteStore` (vector) or Postgres | Single SQLite (`vec0` + `FTS5` + RRF) |
| **Local SLM Safety** | Cloud LLM oriented | Tool-calling / JSON Patch (`trustcall`) | Strict `json_schema` + deterministic guardrails (OCC, evidence grounding, single-value slots) |
| **Audit & Privacy** | Managed / soft-delete | Overwrites via `put`/`delete` | Bitemporal `SUPERSEDE` chain + hard `FORGET` scrub |
| **Primary Interface** | Cloud API / Python SDK | LangGraph agent tools & store | Python SDK + **Native MCP Server** + CLI |

**When to use which:**
- Use **Mem0** if you want a managed cloud service with zero ops overhead.
- Use **LangMem** if your stack already lives inside LangGraph / LangSmith and uses frontier models.
- Use **`localmem`** if you want **100% local, zero-cost, framework-free** persistent memory with hybrid search, deterministic guardrails for small local models, and plug-and-play MCP support.
