-- Active Learning feedback ledger (Cloudflare D1 SQLite)
-- UPSERT on sample_key prevents duplicate rows when users edit the same cell or click Download repeatedly.

CREATE TABLE IF NOT EXISTS feedback_samples (
  sample_key TEXT PRIMARY KEY,
  source_filename TEXT NOT NULL,
  cell_id TEXT NOT NULL,
  original_text TEXT NOT NULL,
  corrected_text TEXT NOT NULL,
  confidence REAL NOT NULL,
  action_type TEXT NOT NULL DEFAULT 'edited',
  crop_base64 TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  trained_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_feedback_trained_at ON feedback_samples(trained_at);

CREATE TABLE IF NOT EXISTS training_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  triggered_at TEXT NOT NULL,
  pending_count INTEGER NOT NULL,
  status TEXT NOT NULL,
  details TEXT
);

CREATE TABLE IF NOT EXISTS auth_rate_limits (
  ip_hash TEXT PRIMARY KEY,
  fail_count INTEGER NOT NULL DEFAULT 0,
  window_start INTEGER NOT NULL
);
