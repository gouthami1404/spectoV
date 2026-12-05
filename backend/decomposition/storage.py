"""SQLite persistence layer for Query Decomposition execution history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.storage.db import _connect


def init_decomposition_db(db_path: Optional[Path] = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decomposition_runs (
                execution_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                completed_at TEXT,
                query TEXT NOT NULL,
                session_id TEXT,
                should_decompose INTEGER NOT NULL,
                execution_strategy TEXT NOT NULL,
                mode TEXT NOT NULL,
                provider TEXT NOT NULL,
                status TEXT NOT NULL,
                subtask_count INTEGER NOT NULL,
                completed_count INTEGER NOT NULL,
                failed_count INTEGER NOT NULL,
                redecomposed_count INTEGER NOT NULL,
                total_latency_ms REAL NOT NULL,
                total_cost_usd REAL NOT NULL,
                total_tokens_in INTEGER NOT NULL,
                total_tokens_out INTEGER NOT NULL,
                record_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_decomposition_run(record: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    init_decomposition_db(db_path)
    plan = record.get("plan") or {}
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO decomposition_runs (
                execution_id, created_at, completed_at, query, session_id,
                should_decompose, execution_strategy, mode, provider, status,
                subtask_count, completed_count, failed_count, redecomposed_count,
                total_latency_ms, total_cost_usd, total_tokens_in, total_tokens_out, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["execution_id"],
                record["created_at"],
                record.get("completed_at"),
                plan.get("query", ""),
                plan.get("session_id"),
                1 if plan.get("should_decompose") else 0,
                str(plan.get("execution_strategy", "direct")),
                str(record.get("mode", "real")),
                str(record.get("provider", "gemini")),
                str(record.get("status", "completed")),
                len(record.get("subtasks") or []),
                int(record.get("completed_count", 0)),
                int(record.get("failed_count", 0)),
                int(record.get("redecomposed_count", 0)),
                float(record.get("total_latency_ms", 0.0)),
                float(record.get("total_cost_usd", 0.0)),
                int(record.get("total_tokens_in", 0)),
                int(record.get("total_tokens_out", 0)),
                json.dumps(record),
            ),
        )
        conn.commit()


def list_decomposition_runs(limit: int = 50, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_decomposition_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT execution_id, created_at, completed_at, query, session_id,
                   should_decompose, execution_strategy, mode, provider, status,
                   subtask_count, completed_count, failed_count, redecomposed_count,
                   total_latency_ms, total_cost_usd, total_tokens_in, total_tokens_out
            FROM decomposition_runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "execution_id": r["execution_id"],
            "created_at": r["created_at"],
            "completed_at": r["completed_at"],
            "query": r["query"],
            "session_id": r["session_id"],
            "should_decompose": bool(r["should_decompose"]),
            "execution_strategy": r["execution_strategy"],
            "mode": r["mode"],
            "provider": r["provider"],
            "status": r["status"],
            "subtask_count": int(r["subtask_count"]),
            "completed_count": int(r["completed_count"]),
            "failed_count": int(r["failed_count"]),
            "redecomposed_count": int(r["redecomposed_count"]),
            "total_latency_ms": float(r["total_latency_ms"]),
            "total_cost_usd": float(r["total_cost_usd"]),
            "total_tokens_in": int(r["total_tokens_in"]),
            "total_tokens_out": int(r["total_tokens_out"]),
        }
        for r in rows
    ]


def get_decomposition_run(execution_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    init_decomposition_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT record_json FROM decomposition_runs WHERE execution_id = ?",
            (execution_id,),
        ).fetchone()
    if not row:
        return None
    return json.loads(row["record_json"])
