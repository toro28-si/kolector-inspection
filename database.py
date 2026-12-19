from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any
import os

DB_PATH = Path(
    os.getenv(
        "INSPECTOR_DB_PATH",
        str(Path(__file__).resolve().parent / "inspections.db"),
    )
)


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Crea la tabla de inspecciones si aún no existe."""
    with closing(_connect()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                filename TEXT NOT NULL,
                verdict TEXT NOT NULL,
                reason TEXT NOT NULL,
                prob_max REAL NOT NULL,
                area_fail_px INTEGER NOT NULL,
                area_review_px INTEGER NOT NULL,
                prob_th REAL NOT NULL,
                review_th REAL NOT NULL,
                min_px INTEGER NOT NULL,
                latency_pre_ms REAL NOT NULL,
                latency_inf_ms REAL NOT NULL,
                latency_post_ms REAL NOT NULL,
                latency_total_ms REAL NOT NULL,
                image_w INTEGER NOT NULL,
                image_h INTEGER NOT NULL,
                source TEXT NOT NULL DEFAULT 'streamlit'
            )
            """
        )


def save_inspection(metrics: dict[str, Any], source: str = "streamlit") -> int:
    """Inserta una inspección en SQLite y devuelve su ID."""
    now = datetime.now().isoformat(timespec="seconds")
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            """
            INSERT INTO inspections (
                timestamp, filename, verdict, reason,
                prob_max, area_fail_px, area_review_px,
                prob_th, review_th, min_px,
                latency_pre_ms, latency_inf_ms, latency_post_ms, latency_total_ms,
                image_w, image_h, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                metrics["filename"],
                metrics["verdict"],
                metrics["reason"],
                metrics["prob_max"],
                metrics["area_fail_px"],
                metrics["area_review_px"],
                metrics["prob_th"],
                metrics["review_th"],
                metrics["min_px"],
                metrics["latency_pre_ms"],
                metrics["latency_inf_ms"],
                metrics["latency_post_ms"],
                metrics["latency_total_ms"],
                metrics["image_w"],
                metrics["image_h"],
                source,
            ),
        )
        return int(cur.lastrowid)


def get_history(limit: int = 200, verdict: str | None = None) -> list[dict[str, Any]]:
    """Lee el historial más reciente, con filtro opcional por veredicto."""
    with closing(_connect()) as conn:
        if verdict and verdict in {"PASS", "REVISAR", "FAIL"}:
            rows = conn.execute(
                "SELECT * FROM inspections WHERE verdict = ? ORDER BY id DESC LIMIT ?",
                (verdict, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]


def get_stats() -> dict[str, Any]:
    """Calcula KPIs globales directamente en SQL."""
    with closing(_connect()) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN verdict = 'PASS' THEN 1 ELSE 0 END) AS pass_count,
                SUM(CASE WHEN verdict = 'REVISAR' THEN 1 ELSE 0 END) AS review_count,
                SUM(CASE WHEN verdict = 'FAIL' THEN 1 ELSE 0 END) AS fail_count,
                AVG(latency_total_ms) AS avg_latency_ms
            FROM inspections
            """
        ).fetchone()

    total = int(row["total"] or 0)
    return {
        "total": total,
        "pass_count": int(row["pass_count"] or 0),
        "review_count": int(row["review_count"] or 0),
        "fail_count": int(row["fail_count"] or 0),
        "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 2),
    }


def clear_history() -> None:
    """Elimina todos los registros de la tabla inspections."""
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM inspections")