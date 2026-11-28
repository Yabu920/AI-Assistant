"""Durable at-most-once reward ledger; no eviction of request IDs."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class LedgerConflict(RuntimeError):
    pass


class RequestLedger:
    def __init__(self, path: Path, experiment: str):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK (id=1), experiment TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS requests (
                    key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                    status INTEGER, payload TEXT
                );
                CREATE TABLE IF NOT EXISTS updates (
                    batch_id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
                    arm_id TEXT NOT NULL, reward REAL NOT NULL,
                    raw_reward REAL NOT NULL, elapsed_seconds REAL NOT NULL
                );
            ''')
            db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (experiment,))
            if db.execute("SELECT experiment FROM metadata WHERE id=1").fetchone()[0] != experiment:
                raise RuntimeError("Experiment configuration changed; use a new API_STATE_DB")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=5)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def claim(self, key, fingerprint):
        with self.connect() as db:
            inserted = db.execute("INSERT OR IGNORE INTO requests(key, fingerprint) VALUES (?, ?)", (key, fingerprint)).rowcount == 1
            row = db.execute("SELECT fingerprint, status, payload FROM requests WHERE key=?", (key,)).fetchone()
            if row[0] != fingerprint:
                raise LedgerConflict("key reused for a different request")
            if not inserted and row[1] is None:
                raise LedgerConflict("request is in progress or interrupted")
            return None if inserted else (row[1], json.loads(row[2]))

    def finish(self, key, status, payload, *, update=None):
        with self.connect() as db:
            if update is not None:
                db.execute("INSERT INTO updates VALUES (?, ?, ?, ?, ?, ?)",
                           (update.batch_id, key, update.arm_id, update.value, update.raw_value, update.elapsed_seconds))
            changed = db.execute("UPDATE requests SET status=?, payload=? WHERE key=? AND status IS NULL",
                                 (status, json.dumps(payload, allow_nan=False), key)).rowcount
            if changed != 1:
                raise LedgerConflict("request already completed")

    def updates(self):
        with self.connect() as db:
            return db.execute("SELECT batch_id, arm_id, reward, raw_reward, elapsed_seconds FROM updates ORDER BY rowid").fetchall()
