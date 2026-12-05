"""SQLite persistence layer with safe migration, user feedback, and tier telemetry for self-optimization."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import DATA_DIR

DB_PATH = DATA_DIR / "neuroroute.db"


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                query TEXT NOT NULL,
                modality TEXT NOT NULL,
                mode TEXT NOT NULL,
                provider TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                graph_json TEXT NOT NULL,
                node_metrics_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                confidence_breakdown_json TEXT NOT NULL,
                escalations_json TEXT NOT NULL,
                escalation_count INTEGER NOT NULL,
                final_tier INTEGER NOT NULL,
                final_tier_label TEXT NOT NULL,
                final_answer TEXT NOT NULL,
                why_this_path TEXT NOT NULL,
                total_latency_ms REAL NOT NULL,
                total_cost_usd REAL NOT NULL,
                baseline_comparison_json TEXT NOT NULL,
                success INTEGER NOT NULL DEFAULT 1,
                feedback_rating INTEGER,
                feedback_note TEXT
            )
            """
        )
        # Safe forward migration for existing DBs
        existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)").fetchall()}
        migrations = [
            ("success", "ALTER TABLE runs ADD COLUMN success INTEGER NOT NULL DEFAULT 1"),
            ("feedback_rating", "ALTER TABLE runs ADD COLUMN feedback_rating INTEGER"),
            ("feedback_note", "ALTER TABLE runs ADD COLUMN feedback_note TEXT"),
            ("model_decision_json", "ALTER TABLE runs ADD COLUMN model_decision_json TEXT"),
            ("retrieval_result_json", "ALTER TABLE runs ADD COLUMN retrieval_result_json TEXT"),
        ]
        for col_name, ddl in migrations:
            if col_name not in existing_cols:
                conn.execute(ddl)

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS uploaded_documents (
                doc_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                ocr_pages_json TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                extraction_method TEXT NOT NULL,
                preview_text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'indexed',
                content_hash TEXT,
                mode TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        doc_cols = {row["name"] for row in conn.execute("PRAGMA table_info(uploaded_documents)").fetchall()}
        for col_name, ddl in (
            ("status", "ALTER TABLE uploaded_documents ADD COLUMN status TEXT NOT NULL DEFAULT 'indexed'"),
            ("content_hash", "ALTER TABLE uploaded_documents ADD COLUMN content_hash TEXT"),
        ):
            if col_name not in doc_cols:
                conn.execute(ddl)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS uploaded_chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS benchmarks (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                provider TEXT NOT NULL,
                sample_size INTEGER NOT NULL,
                summary_json TEXT NOT NULL,
                per_category_json TEXT NOT NULL,
                results_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_run(record: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                id, created_at, query, modality, mode, provider,
                profile_json, graph_json, node_metrics_json,
                confidence, confidence_breakdown_json,
                escalations_json, escalation_count,
                final_tier, final_tier_label, final_answer, why_this_path,
                total_latency_ms, total_cost_usd, baseline_comparison_json,
                success, feedback_rating, feedback_note, model_decision_json, retrieval_result_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["run_id"],
                record["created_at"],
                record["query"],
                record["profile"]["modality"],
                record["mode"],
                record["provider"],
                json.dumps(record["profile"]),
                json.dumps(record["graph"]),
                json.dumps(record["node_metrics"]),
                float(record["confidence"]["overall_score"]),
                json.dumps(record["confidence"]),
                json.dumps(record["escalations"]),
                len(record["escalations"]),
                int(record["final_tier"]),
                record["final_tier_label"],
                record["answer"],
                record["why_this_path"],
                float(record["total_latency_ms"]),
                float(record["total_cost_usd"]),
                json.dumps(record["baseline_comparison"]),
                1 if record.get("success", True) else 0,
                record.get("feedback_rating"),
                record.get("feedback_note"),
                json.dumps(record.get("model_decision")) if record.get("model_decision") is not None else None,
                json.dumps(record.get("retrieval_result")) if record.get("retrieval_result") is not None else None,
            ),
        )
        conn.commit()


def save_feedback(
    run_id: str,
    rating: int,
    note: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> bool:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE runs SET feedback_rating = ?, feedback_note = ? WHERE id = ?",
            (rating, note, run_id),
        )
        conn.commit()
        return cur.rowcount > 0


def list_runs(limit: int = 100, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for r in rows:
        results.append(
            {
                "run_id": r["id"],
                "created_at": r["created_at"],
                "query": r["query"],
                "modality": r["modality"],
                "mode": r["mode"],
                "provider": r["provider"],
                "success": bool(r["success"]),
                "profile": json.loads(r["profile_json"]),
                "graph": json.loads(r["graph_json"]),
                "node_metrics": json.loads(r["node_metrics_json"]),
                "confidence": json.loads(r["confidence_breakdown_json"]),
                "escalations": json.loads(r["escalations_json"]),
                "escalation_count": r["escalation_count"],
                "final_tier": r["final_tier"],
                "final_tier_label": r["final_tier_label"],
                "answer": r["final_answer"],
                "why_this_path": r["why_this_path"],
                "total_latency_ms": r["total_latency_ms"],
                "total_cost_usd": r["total_cost_usd"],
                "baseline_comparison": json.loads(r["baseline_comparison_json"]),
                "model_decision": json.loads(r["model_decision_json"]) if ("model_decision_json" in r.keys() and r["model_decision_json"]) else None,
                "retrieval_result": json.loads(r["retrieval_result_json"]) if ("retrieval_result_json" in r.keys() and r["retrieval_result_json"]) else None,
                "feedback_rating": r["feedback_rating"],
                "feedback_note": r["feedback_note"],
            }
        )
    return results


def get_tier_telemetry_stats(db_path: Optional[Path] = None) -> Dict[int, Dict[str, float]]:
    """Aggregate historical execution performance per tier for utility-driven routing."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT final_tier,
                   COUNT(*) AS n,
                   AVG(success) AS success_rate,
                   AVG(confidence) AS avg_conf,
                   AVG(total_latency_ms) AS avg_lat,
                   AVG(total_cost_usd) AS avg_cost
            FROM runs
            GROUP BY final_tier
            """
        ).fetchall()

    stats: Dict[int, Dict[str, float]] = {}
    for r in rows:
        stats[int(r["final_tier"])] = {
            "count": float(r["n"]),
            "success_rate": float(r["success_rate"] or 0.0),
            "avg_confidence": float(r["avg_conf"] or 0.0),
            "avg_latency_ms": float(r["avg_lat"] or 0.0),
            "avg_cost_usd": float(r["avg_cost"] or 0.0),
        }
    return stats


def find_duplicate_uploaded_doc_ids(
    session_id: str,
    filename: str,
    content_hash: str,
    db_path: Optional[Path] = None,
) -> List[str]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT doc_id FROM uploaded_documents
            WHERE session_id = ? AND (content_hash = ? OR filename = ?)
            """,
            (session_id, content_hash, filename),
        ).fetchall()
    return [str(r["doc_id"]) for r in rows]


def save_uploaded_document(
    doc: Dict[str, Any],
    chunks: List[Dict[str, Any]],
    db_path: Optional[Path] = None,
) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO uploaded_documents (
                doc_id, session_id, filename, file_type, mime_type,
                size_bytes, page_count, ocr_pages_json, chunk_count,
                extraction_method, preview_text, status, content_hash, mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc["doc_id"],
                doc["session_id"],
                doc["filename"],
                doc["file_type"],
                doc["mime_type"],
                int(doc["size_bytes"]),
                int(doc["page_count"]),
                json.dumps(doc.get("ocr_pages", [])),
                len(chunks),
                doc["extraction_method"],
                doc.get("preview_text", ""),
                doc.get("status", "indexed"),
                doc.get("content_hash"),
                doc["mode"],
                doc["created_at"],
            ),
        )
        conn.execute("DELETE FROM uploaded_chunks WHERE doc_id = ?", (doc["doc_id"],))
        for ch in chunks:
            conn.execute(
                """
                INSERT INTO uploaded_chunks (
                    chunk_id, doc_id, session_id, filename, file_type,
                    page_number, chunk_index, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ch["chunk_id"],
                    doc["doc_id"],
                    doc["session_id"],
                    doc["filename"],
                    doc["file_type"],
                    int(ch["page_number"]),
                    int(ch["chunk_index"]),
                    ch["content"],
                    doc["created_at"],
                ),
            )
        conn.commit()


def list_uploaded_documents(
    session_id: Optional[str] = None,
    doc_id: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    init_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []
    if session_id:
        clauses.append("session_id = ?")
        params.append(session_id)
    if doc_id:
        clauses.append("doc_id = ?")
        params.append(doc_id)
    if status:
        clauses.append("status = ?")
        params.append(status)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM uploaded_documents {where_sql} ORDER BY created_at DESC",
            tuple(params),
        ).fetchall()
    return [
        {
            "doc_id": r["doc_id"],
            "session_id": r["session_id"],
            "filename": r["filename"],
            "file_type": r["file_type"],
            "mime_type": r["mime_type"],
            "size_bytes": r["size_bytes"],
            "page_count": r["page_count"],
            "ocr_pages": json.loads(r["ocr_pages_json"]),
            "chunk_count": r["chunk_count"],
            "extraction_method": r["extraction_method"],
            "preview_text": r["preview_text"],
            "status": r["status"] if "status" in r.keys() and r["status"] else "indexed",
            "content_hash": r["content_hash"] if "content_hash" in r.keys() else None,
            "mode": r["mode"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def list_uploaded_chunks(
    session_id: Optional[str] = None,
    doc_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    init_db(db_path)
    clauses: List[str] = ["COALESCE(d.status, 'indexed') = 'indexed'"]
    params: List[Any] = []
    if session_id:
        clauses.append("c.session_id = ?")
        params.append(session_id)
    if doc_id:
        clauses.append("c.doc_id = ?")
        params.append(doc_id)
    where_sql = f"WHERE {' AND '.join(clauses)}"
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT c.*, COALESCE(d.status, 'indexed') AS status
            FROM uploaded_chunks c
            LEFT JOIN uploaded_documents d ON c.doc_id = d.doc_id
            {where_sql}
            ORDER BY c.created_at ASC, c.page_number ASC, c.chunk_index ASC
            """,
            tuple(params),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_uploaded_document(doc_id: str, db_path: Optional[Path] = None) -> bool:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM uploaded_chunks WHERE doc_id = ?", (doc_id,))
        cur = conn.execute("DELETE FROM uploaded_documents WHERE doc_id = ?", (doc_id,))
        conn.commit()
        return cur.rowcount > 0


def delete_session_documents(session_id: str, db_path: Optional[Path] = None) -> List[str]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT doc_id FROM uploaded_documents WHERE session_id = ?", (session_id,)
        ).fetchall()
        doc_ids = [str(r["doc_id"]) for r in rows]
        conn.execute("DELETE FROM uploaded_chunks WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM uploaded_documents WHERE session_id = ?", (session_id,))
        conn.commit()
        return doc_ids


def save_benchmark(record: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    init_db(db_path)
    summary = record.get("summary", {})
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO benchmarks (
                id, created_at, mode, provider, sample_size,
                summary_json, per_category_json, results_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["benchmark_id"],
                record["created_at"],
                summary.get("mode", "real"),
                summary.get("provider", "gemini"),
                int(summary.get("total_queries", len(record.get("results", [])))),
                json.dumps(summary),
                json.dumps(record.get("per_category", [])),
                json.dumps(record.get("results", [])),
            ),
        )
        conn.commit()


def list_benchmarks(limit: int = 20, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM benchmarks ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {
            "benchmark_id": r["id"],
            "created_at": r["created_at"],
            "summary": json.loads(r["summary_json"]),
            "per_category": json.loads(r["per_category_json"]),
            "results": json.loads(r["results_json"]),
        }
        for r in rows
    ]
