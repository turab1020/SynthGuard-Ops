"""Persistent telemetry store for live inference requests and drift checks.

Supports PostgreSQL (`DATABASE_URL=postgresql://...` via psycopg or psycopg2) so live request
history and drift runs survive Render 15-minute container sleep cycles, with automatic fallback
to local SQLite (`DATABASE_URL=sqlite:///...`) or thread-safe in-memory SQLite when unset.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _connect_postgres(url: str):
    """Connect using psycopg (v3) or psycopg2, normalizing `postgres://` URIs."""
    norm_url = "postgresql://" + url[len("postgres://") :] if url.startswith("postgres://") else url
    try:
        import psycopg  # type: ignore[import-not-found]

        conn = psycopg.connect(norm_url, autocommit=True)
        return conn, "psycopg3"
    except ImportError:
        import psycopg2  # type: ignore[import-untyped]

        conn = psycopg2.connect(norm_url)
        conn.autocommit = True
        return conn, "psycopg2"


class TelemetryStore:
    """Lightweight relational telemetry store with PostgreSQL, SQLite file, and memory backends."""

    def __init__(self, database_url: str | None = None):
        raw_url = (
            os.environ.get("DATABASE_URL", "") if database_url is None else database_url
        ).strip()
        self._lock = threading.Lock()
        self._pg_conn: Any = None
        self._driver = "sqlite"
        self.backend = "memory"

        if raw_url.startswith(("postgres://", "postgresql://")):
            try:
                self._pg_conn, self._driver = _connect_postgres(raw_url)
                self.backend = "postgresql"
                self._init_postgres()
                return
            except Exception as exc:
                log.warning("PostgreSQL connection failed (%s); falling back to memory store.", exc)
                self._pg_conn = None

        if raw_url.startswith("sqlite:///") and raw_url != "sqlite:///:memory:":
            db_file = Path(raw_url[len("sqlite:///") :])
            db_file.parent.mkdir(parents=True, exist_ok=True)
            self._sqlite_conn = sqlite3.connect(str(db_file), check_same_thread=False)
            self.backend = "sqlite"
        else:
            self._sqlite_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self.backend = "memory"
        self._init_sqlite()

    def _init_postgres(self) -> None:
        with self._lock, self._pg_conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_requests (
                    id SERIAL PRIMARY KEY,
                    ts TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    probability DOUBLE PRECISION NOT NULL,
                    model_version TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS drift_events (
                    id SERIAL PRIMARY KEY,
                    ts TEXT NOT NULL,
                    drifted_columns INTEGER NOT NULL,
                    total_columns INTEGER NOT NULL,
                    drift_share DOUBLE PRECISION NOT NULL,
                    prediction_drift_score DOUBLE PRECISION,
                    alert_triggered BOOLEAN NOT NULL,
                    retrain_dispatched BOOLEAN NOT NULL
                )
                """
            )

    def _init_sqlite(self) -> None:
        with self._lock:
            self._sqlite_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    probability REAL NOT NULL,
                    model_version TEXT NOT NULL
                )
                """
            )
            self._sqlite_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS drift_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    drifted_columns INTEGER NOT NULL,
                    total_columns INTEGER NOT NULL,
                    drift_share REAL NOT NULL,
                    prediction_drift_score REAL,
                    alert_triggered INTEGER NOT NULL,
                    retrain_dispatched INTEGER NOT NULL
                )
                """
            )
            self._sqlite_conn.commit()

    def record_inference(
        self,
        features: dict[str, Any],
        prediction: str,
        probability: float,
        model_version: str = "1",
        ts: str | None = None,
    ) -> None:
        stamp = ts or datetime.now(UTC).isoformat()
        payload = json.dumps(features)
        with self._lock:
            if self.backend == "postgresql" and self._pg_conn is not None:
                with self._pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO inference_requests
                            (ts, payload_json, prediction, probability, model_version)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (stamp, payload, prediction, float(probability), str(model_version)),
                    )
            else:
                self._sqlite_conn.execute(
                    """
                    INSERT INTO inference_requests
                        (ts, payload_json, prediction, probability, model_version)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (stamp, payload, prediction, float(probability), str(model_version)),
                )
                self._sqlite_conn.commit()

    def recent_requests(self, limit: int = 1000) -> list[dict[str, Any]]:
        """Return most recent inference requests, oldest-to-newest, matching drift check schema."""
        lim = max(1, int(limit))
        with self._lock:
            if self.backend == "postgresql" and self._pg_conn is not None:
                with self._pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT ts, payload_json, prediction, probability, model_version
                        FROM inference_requests
                        ORDER BY id DESC
                        LIMIT %s
                        """,
                        (lim,),
                    )
                    rows = cur.fetchall()
            else:
                cur = self._sqlite_conn.execute(
                    """
                    SELECT ts, payload_json, prediction, probability, model_version
                    FROM inference_requests
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (lim,),
                )
                rows = cur.fetchall()

        records: list[dict[str, Any]] = []
        for ts, payload_json, prediction, probability, _model_ver in reversed(rows):
            features = json.loads(payload_json)
            records.append(
                {
                    "ts": ts,
                    **features,
                    "prediction": prediction,
                    "probability_gt_50k": float(probability),
                }
            )
        return records

    def request_count(self) -> int:
        with self._lock:
            if self.backend == "postgresql" and self._pg_conn is not None:
                with self._pg_conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM inference_requests")
                    row = cur.fetchone()
                    return int(row[0]) if row else 0
            cur = self._sqlite_conn.execute("SELECT COUNT(*) FROM inference_requests")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def record_drift_event(
        self,
        drifted_columns: int,
        total_columns: int,
        drift_share: float,
        alert_triggered: bool,
        retrain_dispatched: bool = False,
        prediction_drift_score: float | None = None,
        ts: str | None = None,
    ) -> None:
        stamp = ts or datetime.now(UTC).isoformat()
        with self._lock:
            if self.backend == "postgresql" and self._pg_conn is not None:
                with self._pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO drift_events
                            (ts, drifted_columns, total_columns, drift_share,
                             prediction_drift_score, alert_triggered, retrain_dispatched)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            stamp,
                            int(drifted_columns),
                            int(total_columns),
                            float(drift_share),
                            None
                            if prediction_drift_score is None
                            else float(prediction_drift_score),
                            bool(alert_triggered),
                            bool(retrain_dispatched),
                        ),
                    )
            else:
                self._sqlite_conn.execute(
                    """
                    INSERT INTO drift_events
                        (ts, drifted_columns, total_columns, drift_share,
                         prediction_drift_score, alert_triggered, retrain_dispatched)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stamp,
                        int(drifted_columns),
                        int(total_columns),
                        float(drift_share),
                        None if prediction_drift_score is None else float(prediction_drift_score),
                        1 if alert_triggered else 0,
                        1 if retrain_dispatched else 0,
                    ),
                )
                self._sqlite_conn.commit()

    def recent_drift_events(self, limit: int = 50) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            if self.backend == "postgresql" and self._pg_conn is not None:
                with self._pg_conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT ts, drifted_columns, total_columns, drift_share,
                               prediction_drift_score, alert_triggered, retrain_dispatched
                        FROM drift_events
                        ORDER BY id DESC
                        LIMIT %s
                        """,
                        (lim,),
                    )
                    rows = cur.fetchall()
            else:
                cur = self._sqlite_conn.execute(
                    """
                    SELECT ts, drifted_columns, total_columns, drift_share,
                           prediction_drift_score, alert_triggered, retrain_dispatched
                    FROM drift_events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (lim,),
                )
                rows = cur.fetchall()

        events: list[dict[str, Any]] = []
        for ts, drifted, total, share, pred_score, alert, dispatched in reversed(rows):
            events.append(
                {
                    "ts": ts,
                    "drifted_columns": int(drifted),
                    "total_columns": int(total),
                    "drift_share": float(share),
                    "prediction_drift_score": None if pred_score is None else float(pred_score),
                    "alert_triggered": bool(alert),
                    "retrain_dispatched": bool(dispatched),
                }
            )
        return events

    def clear(self) -> None:
        with self._lock:
            if self.backend == "postgresql" and self._pg_conn is not None:
                with self._pg_conn.cursor() as cur:
                    cur.execute("DELETE FROM inference_requests")
                    cur.execute("DELETE FROM drift_events")
            else:
                self._sqlite_conn.execute("DELETE FROM inference_requests")
                self._sqlite_conn.execute("DELETE FROM drift_events")
                self._sqlite_conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._pg_conn is not None:
                self._pg_conn.close()
                self._pg_conn = None
            elif hasattr(self, "_sqlite_conn") and self._sqlite_conn is not None:
                self._sqlite_conn.close()
