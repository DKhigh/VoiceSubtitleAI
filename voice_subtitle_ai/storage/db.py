import sqlite3
from pathlib import Path

from ..core.config import DB_PATH

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS recordings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    title           TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_path     TEXT,
    preview_path    TEXT,
    audio_status    TEXT NOT NULL DEFAULT 'available',
    duration_sec    REAL NOT NULL DEFAULT 0,
    track_count     INTEGER NOT NULL DEFAULT 1,
    model_id        TEXT NOT NULL,
    summary_md      TEXT NOT NULL DEFAULT '',
    chapters_json   TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id     INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    seq_index        INTEGER NOT NULL,
    track_index      INTEGER NOT NULL DEFAULT 0,
    speaker_label    TEXT NOT NULL DEFAULT '',
    start_sec        REAL NOT NULL,
    end_sec          REAL NOT NULL,
    raw_text         TEXT NOT NULL,
    edited_text      TEXT NOT NULL,
    edit_source      TEXT NOT NULL DEFAULT 'stt',
    is_hallucination INTEGER NOT NULL DEFAULT 0,
    UNIQUE(recording_id, seq_index)
);

CREATE INDEX IF NOT EXISTS idx_segments_rec_seq ON segments(recording_id, seq_index);

CREATE TABLE IF NOT EXISTS jobs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path      TEXT NOT NULL,
    output_name      TEXT NOT NULL DEFAULT '',
    language         TEXT NOT NULL DEFAULT 'ko',
    transcript_mode  TEXT NOT NULL DEFAULT 'clean',
    recording_id     INTEGER REFERENCES recordings(id) ON DELETE SET NULL,
    status           TEXT NOT NULL DEFAULT 'queued',
    total_chunks     INTEGER NOT NULL DEFAULT 0,
    completed_chunks INTEGER NOT NULL DEFAULT 0,
    stage_message    TEXT NOT NULL DEFAULT '',
    error_message    TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    edited_text,
    content='segments',
    content_rowid='id',
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS trg_segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts(rowid, edited_text) VALUES (new.id, new.edited_text);
END;

CREATE TRIGGER IF NOT EXISTS trg_segments_ad AFTER DELETE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, edited_text) VALUES ('delete', old.id, old.edited_text);
END;

CREATE TRIGGER IF NOT EXISTS trg_segments_au AFTER UPDATE OF edited_text ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, edited_text) VALUES ('delete', old.id, old.edited_text);
    INSERT INTO segments_fts(rowid, edited_text) VALUES (new.id, new.edited_text);
END;
"""


def connect_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = connect_db(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn
