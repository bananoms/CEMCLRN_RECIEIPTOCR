"""SQLite storage for frames (quality data), receipts and OCR lines."""
import json
import sqlite3
import threading
from datetime import datetime, timezone

from .config import DB_PATH, THUMB_DIR

_lock = threading.Lock()
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    label TEXT,                -- human label (NULL = not labeled yet)
    predicted TEXT,            -- phone model prediction at capture time
    confidence REAL,
    features TEXT NOT NULL,    -- JSON list of floats computed on the phone
    feature_version TEXT NOT NULL,
    thumb TEXT,                -- file name in data/thumbs
    source TEXT NOT NULL,      -- 'phone'
    model_version TEXT
);
CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    ocr_mode TEXT NOT NULL,    -- 'phone' | 'server'
    quality_label TEXT,
    quality_conf REAL,
    quality_model TEXT,
    field_model TEXT,          -- field model version used, or 'rules'
    infer_ms REAL,
    ocr_ms REAL,
    server_ms REAL,
    payload_bytes INTEGER,     -- bytes actually sent phone -> edge
    image_bytes INTEGER,       -- size the photo would have been
    img_w INTEGER,
    img_h INTEGER,
    store TEXT,
    date TEXT,
    total REAL,
    items TEXT,                -- JSON list of {name, amount}
    thumb TEXT
);
CREATE TABLE IF NOT EXISTS lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL,
    conf REAL,
    pred_field TEXT,
    pred_conf REAL,
    label_field TEXT,          -- human label (NULL = not labeled)
    labeled_at TEXT
);
"""

with _lock:
    _conn.executescript(SCHEMA)
    _conn.execute("PRAGMA foreign_keys = ON")
    # Remove leftover demo rows from older versions that had a synthetic-data generator.
    _conn.execute("DELETE FROM lines WHERE receipt_id IN (SELECT id FROM receipts WHERE source='synthetic')")
    _conn.execute("DELETE FROM receipts WHERE source='synthetic'")
    _conn.execute("DELETE FROM frames WHERE source='synthetic'")
    _conn.commit()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def query(sql, params=()):
    with _lock:
        return [dict(r) for r in _conn.execute(sql, params).fetchall()]


def one(sql, params=()):
    rows = query(sql, params)
    return rows[0] if rows else None


def execute(sql, params=()):
    with _lock:
        cur = _conn.execute(sql, params)
        _conn.commit()
        return cur.lastrowid


def executemany(sql, seq):
    with _lock:
        _conn.executemany(sql, seq)
        _conn.commit()


def frame_row(r):
    r = dict(r)
    r["features"] = json.loads(r["features"])
    r["thumb_url"] = f"/thumbs/{r['thumb']}" if r.get("thumb") else None
    preview = f"frame_{r['id']}_preview.jpg"
    r["preview_url"] = f"/thumbs/{preview}" if (THUMB_DIR / preview).exists() else None
    return r


def receipt_row(r, with_lines=False):
    r = dict(r)
    r["items"] = json.loads(r["items"]) if r.get("items") else []
    r["thumb_url"] = f"/thumbs/{r['thumb']}" if r.get("thumb") else None
    if with_lines:
        r["lines"] = query("SELECT * FROM lines WHERE receipt_id=? ORDER BY idx", (r["id"],))
    return r
