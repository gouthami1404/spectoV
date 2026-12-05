"""Held-out confidence calibration and discrimination validation using Brier score and ECE."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.benchmark.runner import BENCHMARK_PATH, score_answer_quality
from backend.config import RuntimeSettings
from backend.data.seed_data import seed_all
from backend.executor.runner import run_neuroroute
from backend.schemas import RouteRequest


def _load_held_out_queries(
    ml_dataset_path: Optional[Path] = None,
    benchmark_path: Optional[Path] = None,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Load benchmark queries and filter out any exact overlap with ML training data."""
    if not BENCHMARK_PATH.exists() and benchmark_path is None:
        seed_all(force=False)
    b_path = benchmark_path or BENCHMARK_PATH
    m_path = ml_dataset_path or (b_path.parent / "ml_dataset.json")

    bench_rows: List[Dict[str, Any]] = json.loads(b_path.read_text(encoding="utf-8"))
    train_queries: set[str] = set()
    if m_path.exists():
        ml_rows = json.loads(m_path.read_text(encoding="utf-8"))
        train_queries = {str(r.get("query", "")).strip().lower() for r in ml_rows}

    held_out = [r for r in bench_rows if str(r.get("query", "")).strip().lower() not in train_queries]
    overlap_excluded = len(bench_rows) - len(held_out)
    if limit is not None and limit < len(held_out):
        held_out = held_out[:limit]
    return held_out, overlap_excluded


def compute_calibration_metrics(
    confidences: List[float],
    outcomes: List[int],
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Compute Brier score, Expected Calibration Error (ECE), reliability bins, and discrimination stats."""
    n = len(confidences)
    if n == 0:
        return {
            "sample_count": 0,
            "brier_score": None,
            "ece": None,
            "accuracy": None,
            "mean_confidence": None,
            "mean_conf_correct": None,
            "mean_conf_incorrect": None,
            "discrimination_gap": None,
            "empirically_calibrated": False,
            "bins": [],
        }

    brier = sum((c - y) ** 2 for c, y in zip(confidences, outcomes)) / n
    accuracy = sum(outcomes) / n
    mean_conf = sum(confidences) / n

    correct_confs = [c for c, y in zip(confidences, outcomes) if y == 1]
    incorrect_confs = [c for c, y in zip(confidences, outcomes) if y == 0]
    mean_correct = (sum(correct_confs) / len(correct_confs)) if correct_confs else None
    mean_incorrect = (sum(incorrect_confs) / len(incorrect_confs)) if incorrect_confs else None
    disc_gap = (
        round(mean_correct - mean_incorrect, 4)
        if (mean_correct is not None and mean_incorrect is not None)
        else None
    )

    bins_out: List[Dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)
        ]
        if not indices:
            bins_out.append(
                {
                    "range": f"{lo:.1f}-{hi:.1f}",
                    "count": 0,
                    "avg_confidence": None,
                    "empirical_accuracy": None,
                    "abs_gap": None,
                }
            )
            continue
        b_conf = sum(confidences[i] for i in indices) / len(indices)
        b_acc = sum(outcomes[i] for i in indices) / len(indices)
        gap = abs(b_acc - b_conf)
        ece += (len(indices) / n) * gap
        bins_out.append(
            {
                "range": f"{lo:.1f}-{hi:.1f}",
                "count": len(indices),
                "avg_confidence": round(b_conf, 4),
                "empirical_accuracy": round(b_acc, 4),
                "abs_gap": round(gap, 4),
            }
        )

    calibrated = bool(ece <= 0.10 and brier <= 0.16 and (disc_gap is None or disc_gap >= 0.05))
    return {
        "sample_count": n,
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "accuracy": round(accuracy, 4),
        "mean_confidence": round(mean_conf, 4),
        "mean_conf_correct": round(mean_correct, 4) if mean_correct is not None else None,
        "mean_conf_incorrect": round(mean_incorrect, 4) if mean_incorrect is not None else None,
        "discrimination_gap": disc_gap,
        "empirically_calibrated": calibrated,
        "bins": bins_out,
    }


async def evaluate_held_out_calibration(
    mode: str = "mock",
    limit: int = 24,
    include_negative_probes: bool = True,
) -> Dict[str, Any]:
    """
    Run NeuroRoute on held-out queries (+ optional degraded/corrupted response probes)
    and measure empirical calibration against independent correctness evaluation.
    """
    items, overlap_excluded = _load_held_out_queries(limit=limit)
    settings = RuntimeSettings(mode=mode)  # type: ignore[arg-type]

    confidences: List[float] = []
    outcomes: List[int] = []
    records: List[Dict[str, Any]] = []

    for it in items:
        res = await run_neuroroute(
            RouteRequest(query=it["query"], mode=mode),  # type: ignore[arg-type]
            settings,
            persist=False,
            simulate_delay=False,
        )
        had_rag = any(m.node_id == "retrieval" and m.status == "completed" for m in res.node_metrics)
        had_tool = any(m.node_id == "tool" and m.status == "completed" for m in res.node_metrics)
        q_score = score_answer_quality(
            answer=res.answer,
            expected_keywords=it.get("expected_keywords", []),
            category=it.get("category", "easy"),
            had_rag=had_rag,
            had_tool=had_tool,
        )
        is_correct = int(res.success and q_score >= 0.65)
        conf = float(res.confidence.overall_score)
        confidences.append(conf)
        outcomes.append(is_correct)
        records.append(
            {
                "query": it["query"],
                "category": it.get("category"),
                "confidence": conf,
                "quality_score": q_score,
                "is_correct": is_correct,
            }
        )

    # Include held-out degraded/wrong-answer negative probes using evaluate_confidence directly
    if include_negative_probes:
        from backend.confidence.scorer import evaluate_confidence
        from backend.estimator.v2_ml import estimate_complexity

        neg_cases = [
            ("What is 2 + 2?", "The answer is 5.", 1, [{"tool": "calculator", "value": 4, "formatted": "2 + 2 = 4"}], "STOP"),
            ("Explain microservices scalability.", "TODO [insert architecture details]", 2, [], "STOP"),
            ("Analyze distributed consensus protocols.", "Consensus protocols rely on...", 3, [], "MAX_TOKENS"),
        ]
        for q, bad_ans, tier_n, tools, fin in neg_cases:
            prof = estimate_complexity(q)
            cb = evaluate_confidence(
                query=q,
                answer=bad_ans,
                tier=tier_n,
                profile=prof,
                tool_outputs=tools,
                model_meta={"finish_reason": fin, "logprob_available": False},
            )
            confidences.append(cb.overall_score)
            outcomes.append(0)
            records.append(
                {
                    "query": q,
                    "category": "negative_probe",
                    "confidence": cb.overall_score,
                    "quality_score": 0.0,
                    "is_correct": 0,
                }
            )

    metrics = compute_calibration_metrics(confidences, outcomes, n_bins=5)
    metrics["train_overlap_excluded"] = overlap_excluded
    metrics["mode"] = mode
    metrics["sample_records"] = records[:10]
    return metrics
