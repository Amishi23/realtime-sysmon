"""
Metrics Storage
SQLite-backed time-series store with summary statistics.
"""
import sqlite3
import time
import json
from pathlib import Path


DB_PATH = Path(__file__).parent / "metrics.db"


class MetricsStorage:
    def __init__(self):
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metrics (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts        REAL    NOT NULL,
                    cpu       REAL,
                    memory    REAL,
                    disk      REAL,
                    net_sent  REAL,
                    net_recv  REAL,
                    raw       TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON metrics(ts)")

    def save(self, metrics: dict):
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO metrics (ts, cpu, memory, disk, net_sent, net_recv, raw)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    metrics["timestamp"],
                    metrics["cpu"]["percent"],
                    metrics["memory"]["percent"],
                    metrics["disk"]["percent"],
                    metrics["network"]["sent_kbps"],
                    metrics["network"]["recv_kbps"],
                    json.dumps(metrics),
                ),
            )

    def get_recent(self, limit: int = 300) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT raw FROM metrics ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(r["raw"]) for r in reversed(rows)]

    def get_summary(self) -> dict:
        with self._conn() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*)        AS total_samples,
                    MIN(ts)         AS first_seen,
                    MAX(ts)         AS last_seen,
                    AVG(cpu)        AS avg_cpu,
                    MAX(cpu)        AS max_cpu,
                    AVG(memory)     AS avg_memory,
                    MAX(memory)     AS max_memory,
                    AVG(disk)       AS avg_disk
                FROM metrics
            """).fetchone()
        if not row or row["total_samples"] == 0:
            return {"error": "No data yet"}
        return {
            "total_samples": row["total_samples"],
            "uptime_seconds": round(row["last_seen"] - row["first_seen"], 1) if row["first_seen"] else 0,
            "cpu":    {"avg": round(row["avg_cpu"], 1),    "max": round(row["max_cpu"], 1)},
            "memory": {"avg": round(row["avg_memory"], 1), "max": round(row["max_memory"], 1)},
            "disk":   {"avg": round(row["avg_disk"], 1)},
        }

    def prune_old(self, keep_seconds: int = 3600):
        """Keep only the last `keep_seconds` of data."""
        cutoff = time.time() - keep_seconds
        with self._conn() as conn:
            conn.execute("DELETE FROM metrics WHERE ts < ?", (cutoff,))
