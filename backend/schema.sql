-- Subspatia Neon PostgreSQL Schema (Phase 3)
-- Ready for Phase 4 daily live sync (<72h timestamps) and custom CSV worlds.

CREATE TABLE IF NOT EXISTS worlds (
    id            SERIAL PRIMARY KEY,
    slug          TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    node_count    INTEGER NOT NULL DEFAULT 0,
    cluster_count INTEGER NOT NULL DEFAULT 0,
    is_custom     BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS nodes (
    id            BIGSERIAL PRIMARY KEY,
    world_slug    TEXT NOT NULL REFERENCES worlds(slug) ON DELETE CASCADE,
    item_id       TEXT NOT NULL,
    title         TEXT NOT NULL,
    cluster_id    SMALLINT NOT NULL DEFAULT -1,
    x             REAL NOT NULL,
    y             REAL NOT NULL,
    z             REAL NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (world_slug, item_id)
);

CREATE INDEX IF NOT EXISTS idx_nodes_world_slug
    ON nodes (world_slug);

CREATE INDEX IF NOT EXISTS idx_nodes_world_created_at
    ON nodes (world_slug, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_nodes_world_cluster
    ON nodes (world_slug, cluster_id);
