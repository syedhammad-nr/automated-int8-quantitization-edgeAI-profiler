-- EdgeQuant Studio - SQLite schema, version 1.
-- Applied by database/repository.py via the migration runner (PRAGMA user_version tracks the version).

CREATE TABLE IF NOT EXISTS models (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('baseline', 'quantized')),
    parent_id     TEXT REFERENCES models(id) ON DELETE SET NULL,
    source        TEXT NOT NULL,                 -- upload | local | sample | download | converted | quantized
    file_path     TEXT NOT NULL,
    managed       INTEGER NOT NULL DEFAULT 0,    -- 1 = file lives in the app's artifact folder
    is_sample     INTEGER NOT NULL DEFAULT 0,
    sha256        TEXT,
    size_bytes    INTEGER,
    info_json     TEXT NOT NULL,                 -- inspect_model summary (without node list)
    validation_json TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_models_sha ON models(sha256);
CREATE INDEX IF NOT EXISTS idx_models_parent ON models(parent_id);

CREATE TABLE IF NOT EXISTS quantizations (
    id            TEXT PRIMARY KEY,
    baseline_id   TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    variant_id    TEXT REFERENCES models(id) ON DELETE SET NULL,
    method        TEXT NOT NULL,                 -- dynamic | static
    status        TEXT NOT NULL CHECK (status IN ('completed', 'failed')),
    label         TEXT,
    config_json   TEXT NOT NULL,
    calibration_json TEXT,
    result_json   TEXT,
    error         TEXT,
    duration_s    REAL,
    is_sample     INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quant_baseline ON quantizations(baseline_id);

CREATE TABLE IF NOT EXISTS experiments (
    id            TEXT PRIMARY KEY,
    name          TEXT,
    created_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'incomplete')),
    baseline_id   TEXT,
    model_hash    TEXT,
    model_name    TEXT,
    is_sample     INTEGER NOT NULL DEFAULT 0,
    rerun_of      TEXT,
    config_json   TEXT NOT NULL,                 -- snapshot of the configuration at run time
    environment_json TEXT,
    results_json  TEXT,
    accuracy_json TEXT,
    warnings_json TEXT,
    errors_json   TEXT,
    artifacts_json TEXT,
    recommendation_json TEXT,
    notes         TEXT
);
CREATE INDEX IF NOT EXISTS idx_exp_created ON experiments(created_at);
CREATE INDEX IF NOT EXISTS idx_exp_hash ON experiments(model_hash);

CREATE TABLE IF NOT EXISTS experiment_variants (
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    variant_id    TEXT NOT NULL,
    label         TEXT NOT NULL,
    is_baseline   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL,
    median_ms     REAL,
    mean_ms       REAL,
    p95_ms        REAL,
    throughput_sps REAL,
    size_bytes    INTEGER,
    top1          REAL,
    peak_rss_mb   REAL,
    latency_improvement_pct REAL,
    size_reduction_pct REAL,
    metrics_json  TEXT,
    PRIMARY KEY (experiment_id, variant_id)
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);
