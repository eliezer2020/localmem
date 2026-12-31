-- 1. System metadata (embedding drift protection & schema versioning)
CREATE TABLE IF NOT EXISTS system_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 2. Primary facts table (bitemporal, multi-tenant, OCC version, SINGLE slot invariant)
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    agent_id TEXT NOT NULL DEFAULT 'default',
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'general'
        CHECK (category IN ('preference', 'profile', 'constraint', 'project', 'general')),
    slot_key TEXT,
    is_single_slot INTEGER NOT NULL DEFAULT 0
        CHECK (is_single_slot IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'superseded', 'deleted')),
    version INTEGER NOT NULL DEFAULT 1,
    superseded_by INTEGER REFERENCES memories(id),
    confidence REAL NOT NULL DEFAULT 1.0
        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    recorded_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    valid_from TEXT,
    valid_to TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_scope_status
    ON memories(user_id, agent_id, status);

CREATE INDEX IF NOT EXISTS idx_memories_scope_hash
    ON memories(user_id, agent_id, content_hash, status);

-- Physical invariant: uniqueness applies ONLY to slots explicitly declared as SINGLE
CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_active_single_slot
    ON memories(user_id, agent_id, slot_key)
    WHERE status = 'active' AND slot_key IS NOT NULL AND is_single_slot = 1;

-- 3. Vector index (sqlite-vec) with metadata columns for in-KNN tenant isolation
CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
    memory_id INTEGER PRIMARY KEY,
    user_id TEXT,
    agent_id TEXT,
    embedding FLOAT[{{EMBED_DIM}}] distance_metric=cosine
);

-- 4. Lexical exact-match index (FTS5) synchronized transactionally via triggers
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    content='memories',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_au AFTER UPDATE OF content ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.id, old.content);
    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS trg_memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', old.id, old.content);
END;

-- 5. Audit log (sensitive content is scrubbed on FORGET while retaining event trail)
CREATE TABLE IF NOT EXISTS memory_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL REFERENCES memories(id),
    previous_memory_id INTEGER REFERENCES memories(id),
    user_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('ADD', 'SUPERSEDE', 'NOOP', 'FORGET')),
    old_content TEXT,
    new_content TEXT,
    reason TEXT,
    source_message_hash TEXT,
    model_used TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_user_created
    ON memory_audit_log(user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_audit_memory_id
    ON memory_audit_log(memory_id);

-- 6. Persistent Local Ingestion Queue (idempotent + crash-recoverable)
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    agent_id TEXT NOT NULL DEFAULT 'default',
    idempotency_key TEXT,
    raw_message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'done', 'dead_letter')),
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_pending
    ON ingestion_jobs(status, id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idempotency
    ON ingestion_jobs(idempotency_key)
    WHERE idempotency_key IS NOT NULL;
