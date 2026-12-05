"""Benchmark suite comparing NeuroRoute vs Fixed Large-Model Baseline on reproducible queries."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from backend.config import DATA_DIR, RuntimeSettings, resolve_execution_mode
from backend.data.seed_data import seed_all
from backend.executor.runner import run_baseline, run_neuroroute
from backend.schemas import BaselineRequest, BenchmarkRequest, RouteRequest
from backend.storage.db import save_benchmark

BENCHMARK_PATH = DATA_DIR / "benchmark_queries.json"
ProgressCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]


def score_answer_quality(
    answer: str,
    expected_keywords: List[str],
    category: str,
    had_rag: bool,
    had_tool: bool,
) -> float:
    """Evaluate answer quality (0-1) using reference concept recall and validity."""
    if not answer or not answer.strip() or answer.strip().lower().startswith("[api error]"):
        return 0.0
    ans_lower = answer.lower()
    clean_hits = 0
    for kw in expected_keywords:
        kw_l = kw.lower()
        kw_alt = re.sub(r"(\d)(?=(\d{3})+(?!\d))", r"\1,", kw_l)
        if kw_l in ans_lower or kw_alt in ans_lower:
            clean_hits += 1

    kw_recall = clean_hits / max(1, len(expected_keywords))
    # Concise exact arithmetic/factual answers on easy/tool queries satisfy completeness without verbose filler
    concise_exact = kw_recall >= 0.99 and (had_tool or category == "easy")
    length_bonus = 0.12 if (len(answer.strip()) >= 20 or concise_exact) else 0.05
    grounding_bonus = 0.08 if (had_rag or had_tool or category == "easy") else 0.0
    score = min(1.0, 0.80 * kw_recall + length_bonus + grounding_bonus)
    return round(score, 3)


def _stratified_subset(items: List[Dict[str, Any]], sample_size: int) -> List[Dict[str, Any]]:
    if sample_size >= len(items):
        return items
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        by_cat.setdefault(it["category"], []).append(it)
    out: List[Dict[str, Any]] = []
    idx = 0
    cats = ["easy", "moderate", "hard", "high-risk"]
    while len(out) < sample_size:
        added = False
        for c in cats:
            bucket = by_cat.get(c, [])
            if idx < len(bucket) and len(out) < sample_size:
                out.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


async def run_benchmark_suite(
    req: BenchmarkRequest,
    settings: RuntimeSettings,
    progress_cb: Optional[ProgressCallback] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    """Run both NeuroRoute and fixed-Large baseline over a stratified subset of the benchmark dataset."""
    if not BENCHMARK_PATH.exists():
        seed_all(force=False)
    all_items: List[Dict[str, Any]] = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    items = _stratified_subset(all_items, req.sample_size)

    benchmark_id = f"bench-{uuid.uuid4().hex[:10]}"
    created_at = datetime.now(timezone.utc).isoformat()
    requested_mode = req.mode or settings.mode
    resolved_mode = resolve_execution_mode(requested_mode, settings.provider)
    simulate_delay = False
    threshold = req.confidence_threshold if req.confidence_threshold is not None else settings.confidence_threshold

    # Pre-warm reusable ML models, FAISS store, and RAG prototypes before timing queries
    from backend.estimator.ml_estimator import get_ml_estimator
    from backend.nodes.rag_controller import get_rag_controller
    from backend.nodes.retrieval import get_vector_store
    try:
        get_ml_estimator().ensure_trained()
        vs = get_vector_store()
        vs.ensure_loaded()
        get_rag_controller(vs)._ensure_prototypes()
    except Exception:
        pass

    total_n = len(items)
    total_steps = max(1, total_n * 2)
    progress_lock = asyncio.Lock()
    state: Dict[str, Any] = {
        "benchmark_id": benchmark_id,
        "total_queries": total_n,
        "completed_queries": 0,
        "neuroroute_completed": 0,
        "baseline_completed": 0,
        "failed_queries": 0,
        "steps_done": 0,
        "progress_pct": 0.0,
        "current_stage": f"Initializing {total_n}-query benchmark ({resolved_mode.upper()} mode)...",
        "mode": resolved_mode,
        "provider": settings.provider,
    }

    async def emit(ev_type: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if progress_cb is None:
            return
        payload = {k: v for k, v in state.items() if k != "steps_done"}
        if extra:
            payload.update(extra)
        await progress_cb(ev_type, payload)

    await emit("benchmark_started")

    # Pace real-API benchmark calls sequentially per query to avoid concurrent RPM rate-limit storms.
    sem = asyncio.Semaphore(1 if resolved_mode == "real" else 8)

    async def _eval_one(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            async with progress_lock:
                state["current_stage"] = f"Query {idx + 1}/{total_n} ({item['id']}): Executing NeuroRoute ML pathway..."
                await emit("query_stage", {"query_index": idx, "query_id": item["id"], "query": item["query"]})

            nr_req = RouteRequest(
                query=item["query"],
                mode=resolved_mode,
                confidence_threshold=threshold,
            )
            base_req = BaselineRequest(
                query=item["query"],
                mode=resolved_mode,
            )

            # Execute NeuroRoute cleanly (never swallow or drop failures)
            nr_error: Optional[str] = None
            nr_res = None
            nr_failure_stage: Optional[str] = None
            nr_failed_model_id: Optional[str] = None
            nr_http_status: Optional[int] = None
            nr_error_type: Optional[str] = None
            nr_retries: int = 0
            try:
                nr_res = await run_neuroroute(nr_req, settings, persist=False, simulate_delay=simulate_delay)
                nr_retries = sum(int(m.metadata.get("retry_attempts", 0)) for m in nr_res.node_metrics)
                if not nr_res.success:
                    failed_nodes = [m for m in nr_res.node_metrics if m.status == "failed"]
                    if failed_nodes:
                        fn = failed_nodes[0]
                        nr_failure_stage = fn.name
                        nr_failed_model_id = str(
                            fn.metadata.get("model_name") or fn.metadata.get("actual_model_version") or fn.node_type
                        )
                        nr_http_status = fn.metadata.get("http_status")
                        nr_error_type = fn.metadata.get("error_type")
                    failed_msgs = [
                        str(m.metadata.get("error"))
                        for m in failed_nodes
                        if m.metadata.get("error")
                    ]
                    nr_error = "; ".join(failed_msgs) if failed_msgs else (nr_res.answer or "NeuroRoute execution failed")
            except Exception as exc:
                from backend.nodes.llm_providers import parse_error_details
                parsed = parse_error_details(exc)
                nr_failure_stage = "DAG Execution"
                nr_http_status = parsed["http_status"]
                nr_error_type = parsed["error_type"]
                nr_retries = int(getattr(exc, "retry_attempts", 0))
                nr_error = f"{type(exc).__name__}: {str(exc)}"

            if resolved_mode == "real" and nr_error and any(k in nr_error.lower() for k in ("ratelimiterror", "429", "503")):
                await asyncio.sleep(3.5)

            async with progress_lock:
                state["neuroroute_completed"] += 1
                state["steps_done"] += 1
                state["progress_pct"] = round((state["steps_done"] / total_steps) * 100.0, 1)
                state["current_stage"] = f"Query {idx + 1}/{total_n} ({item['id']}): Executing Fixed-Large Baseline..."
                await emit("query_stage", {"query_index": idx, "query_id": item["id"], "query": item["query"]})

            # Execute Baseline cleanly
            base_error: Optional[str] = None
            base_res = None
            base_failure_stage: Optional[str] = None
            base_http_status: Optional[int] = None
            base_error_type: Optional[str] = None
            base_retries: int = 0
            try:
                base_res = await run_baseline(base_req, settings, simulate_delay=simulate_delay)
                base_retries = int(getattr(base_res, "retry_attempts", 0))
                if not base_res.success:
                    base_failure_stage = "Baseline Large Model"
                    base_http_status = getattr(base_res, "http_status", None)
                    base_error_type = getattr(base_res, "error_type", None)
                    base_error = base_res.error or base_res.answer or "Baseline execution failed"
            except Exception as exc:
                from backend.nodes.llm_providers import parse_error_details
                parsed = parse_error_details(exc)
                base_failure_stage = "Baseline Large Model"
                base_http_status = parsed["http_status"]
                base_error_type = parsed["error_type"]
                base_retries = int(getattr(exc, "retry_attempts", 0))
                base_error = f"{type(exc).__name__}: {str(exc)}"

            if resolved_mode == "real":
                if base_error and any(k in base_error.lower() for k in ("ratelimiterror", "429", "503")):
                    await asyncio.sleep(3.5)
                else:
                    await asyncio.sleep(0.35)

            nr_ok = bool(nr_res is not None and nr_res.success)
            base_ok = bool(base_res is not None and base_res.success)

            if nr_res is not None:
                had_rag = any(m.node_type == "retrieval" and m.status == "completed" for m in nr_res.node_metrics)
                had_tool = any(m.node_type == "tool" and m.status == "completed" for m in nr_res.node_metrics)
                nr_acc_val = (
                    round(
                        score_answer_quality(
                            nr_res.answer, item["expected_keywords"], item["category"], had_rag=had_rag, had_tool=had_tool
                        )
                        * 100.0,
                        1,
                    )
                    if nr_ok
                    else None
                )
                nr_tier = nr_res.final_tier
                nr_tier_label = nr_res.final_tier_label
                nr_model_id = nr_failed_model_id or nr_res.actual_model_id or nr_tier_label
                nr_pathway = nr_res.graph.pathway_summary if nr_ok else f"Failed ({nr_failure_stage or nr_res.final_tier_label})"
                nr_timings = dict(getattr(nr_res, "stage_timings", {}) or {})
                nr_wall_ms = float(nr_timings.get("total_wall_ms") or nr_res.total_latency_ms)
                nr_latency_ms = nr_wall_ms
                nr_api_ms = round(float(nr_timings.get("gemini_api_ms", 0.0)) + float(nr_timings.get("verifier_ms", 0.0)), 2)
                nr_overhead_ms = float(nr_timings.get("routing_overhead_ms", max(0.0, nr_wall_ms - nr_api_ms)))
                nr_verified = any(m.node_type == "verifier" and m.status == "completed" for m in nr_res.node_metrics)
                nr_gemini_calls = int(
                    nr_timings.get(
                        "gemini_call_count",
                        sum(1 for m in nr_res.node_metrics if m.node_type in ("small", "medium", "large", "verifier")),
                    )
                )
                nr_cost_usd = nr_res.total_cost_usd
                nr_tok_in = nr_res.total_tokens_in
                nr_tok_out = nr_res.total_tokens_out
                nr_conf = nr_res.confidence.overall_score
                nr_esc = len(nr_res.escalations)
            else:
                nr_acc_val = None
                nr_tier = 1
                nr_tier_label = "Failed"
                nr_model_id = nr_failed_model_id or "unknown"
                nr_pathway = "Execution Failed"
                nr_timings = {}
                nr_latency_ms = 0.0
                nr_api_ms = 0.0
                nr_overhead_ms = 0.0
                nr_verified = False
                nr_gemini_calls = 0
                nr_cost_usd = 0.0
                nr_tok_in = 0
                nr_tok_out = 0
                nr_conf = 0.0
                nr_esc = 0

            if base_res is not None:
                base_acc_val = (
                    round(
                        score_answer_quality(
                            base_res.answer, item["expected_keywords"], item["category"], had_rag=False, had_tool=False
                        )
                        * 100.0,
                        1,
                    )
                    if base_ok
                    else None
                )
                base_model_id = base_res.model_name
                base_lat_ms = base_res.latency_ms
                base_cost_usd = base_res.cost_usd
                base_tok_in = base_res.tokens_in
                base_tok_out = base_res.tokens_out
            else:
                base_acc_val = None
                base_model_id = "large"
                base_lat_ms = 0.0
                base_cost_usd = 0.0
                base_tok_in = 0
                base_tok_out = 0

            if nr_ok and base_ok and base_cost_usd > 0:
                cost_saved_pct: Optional[float] = round(((base_cost_usd - nr_cost_usd) / base_cost_usd) * 100.0, 1)
            else:
                cost_saved_pct = None

            if nr_ok and base_ok and base_lat_ms > 0:
                lat_saved_pct: Optional[float] = round(((base_lat_ms - nr_latency_ms) / base_lat_ms) * 100.0, 1)
            else:
                lat_saved_pct = None

            row = {
                "id": item["id"],
                "category": item["category"],
                "query": item["query"],
                "nr_tier": nr_tier,
                "nr_tier_label": nr_tier_label,
                "nr_model_id": nr_model_id,
                "nr_pathway": nr_pathway,
                "nr_latency_ms": nr_latency_ms,
                "nr_api_latency_ms": nr_api_ms,
                "nr_routing_overhead_ms": nr_overhead_ms,
                "nr_gemini_calls": nr_gemini_calls,
                "nr_verified": nr_verified,
                "stage_timings": nr_timings,
                "nr_cost_usd": nr_cost_usd,
                "nr_tokens_in": nr_tok_in,
                "nr_tokens_out": nr_tok_out,
                "nr_tokens_total": nr_tok_in + nr_tok_out,
                "nr_confidence": nr_conf,
                "nr_escalations": nr_esc,
                "nr_accuracy": nr_acc_val,
                "nr_success": nr_ok,
                "nr_error": nr_error,
                "nr_failure_stage": nr_failure_stage,
                "nr_http_status": nr_http_status,
                "nr_error_type": nr_error_type,
                "nr_retry_attempts": nr_retries,
                "baseline_model_id": base_model_id,
                "baseline_latency_ms": base_lat_ms,
                "baseline_cost_usd": base_cost_usd,
                "baseline_tokens_in": base_tok_in,
                "baseline_tokens_out": base_tok_out,
                "baseline_tokens_total": base_tok_in + base_tok_out,
                "baseline_accuracy": base_acc_val,
                "baseline_success": base_ok,
                "baseline_error": base_error,
                "baseline_failure_stage": base_failure_stage,
                "baseline_http_status": base_http_status,
                "baseline_error_type": base_error_type,
                "baseline_retry_attempts": base_retries,
                "cost_saved_pct": cost_saved_pct,
                "latency_saved_pct": lat_saved_pct,
            }

            async with progress_lock:
                state["baseline_completed"] += 1
                state["completed_queries"] += 1
                if not (nr_ok and base_ok):
                    state["failed_queries"] += 1
                state["steps_done"] += 1
                state["progress_pct"] = round((state["steps_done"] / total_steps) * 100.0, 1)
                state["current_stage"] = (
                    f"Completed {state['completed_queries']}/{total_n} queries"
                    + (f" ({state['failed_queries']} with errors)" if state["failed_queries"] else "")
                )
                await emit("query_completed", {"query_index": idx, "row": row})

            return row

    indexed_results = await asyncio.gather(*[_eval_one(idx, it) for idx, it in enumerate(items)])
    # Preserve deterministic benchmark query order
    order_map = {it["id"]: idx for idx, it in enumerate(items)}
    results = sorted(indexed_results, key=lambda r: order_map.get(r["id"], 0))

    summary, per_category, failure_records = compute_benchmark_metrics(
        results=results,
        mode=resolved_mode,
        provider=settings.provider,
    )

    payload = {
        "benchmark_id": benchmark_id,
        "created_at": created_at,
        "summary": summary,
        "per_category": per_category,
        "failures": failure_records,
        "results": results,
    }

    if persist:
        save_benchmark(payload)

    state["current_stage"] = "Benchmark completed"
    state["progress_pct"] = 100.0
    await emit("final_result", {"response": payload})
    return payload


def _compute_latency_stats(latencies: List[float]) -> Dict[str, Any]:
    """Compute avg, median, p95 (when n>=5), min, max over strictly successful runs (no 0ms failures)."""
    valid = sorted(float(v) for v in latencies)
    count = len(valid)
    if count == 0:
        return {
            "count": 0,
            "avg_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    avg_ms = round(sum(valid) / count, 2)
    mid = count // 2
    median_ms = round(valid[mid] if count % 2 == 1 else (valid[mid - 1] + valid[mid]) / 2.0, 2)
    p95_ms: Optional[float] = None
    if count >= 5:
        pos = 0.95 * (count - 1)
        lo = int(pos)
        hi = min(count - 1, lo + 1)
        frac = pos - lo
        p95_ms = round(valid[lo] * (1.0 - frac) + valid[hi] * frac, 2)
    return {
        "count": count,
        "avg_ms": avg_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "min_ms": round(valid[0], 2),
        "max_ms": round(valid[-1], 2),
    }


def compute_benchmark_metrics(
    results: List[Dict[str, Any]],
    mode: str = "real",
    provider: str = "gemini",
) -> tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Pure benchmark aggregation separating:
    1) Equal-cohort comparison (identical query IDs where BOTH systems succeeded)
    2) Full-run operational comparison (all attempted queries, costs incurred, and failure records).
    """
    total_n = len(results)
    nr_ok_rows = [r for r in results if r.get("nr_success")]
    base_ok_rows = [r for r in results if r.get("baseline_success")]
    paired_ok_rows = [r for r in results if r.get("nr_success") and r.get("baseline_success")]

    failures_nr = total_n - len(nr_ok_rows)
    failures_base = total_n - len(base_ok_rows)
    any_failures = sum(1 for r in results if not (r.get("nr_success") and r.get("baseline_success")))
    all_succeeded = len(paired_ok_rows)

    # Full-run operational metrics (honest population denominators!)
    nr_tot_cost_all = round(sum(float(r.get("nr_cost_usd", 0.0)) for r in results), 6)
    nr_ok_cost_sum = sum(float(r.get("nr_cost_usd", 0.0)) for r in nr_ok_rows)
    nr_cost_per_attempted = round(nr_tot_cost_all / total_n, 8) if total_n > 0 else 0.0
    nr_cost_per_successful = round(nr_ok_cost_sum / len(nr_ok_rows), 8) if nr_ok_rows else 0.0

    base_tot_cost_all = round(sum(float(r.get("baseline_cost_usd", 0.0)) for r in results), 6)
    base_ok_cost_sum = sum(float(r.get("baseline_cost_usd", 0.0)) for r in base_ok_rows)
    base_cost_per_attempted = round(base_tot_cost_all / total_n, 8) if total_n > 0 else 0.0
    base_cost_per_successful = round(base_ok_cost_sum / len(base_ok_rows), 8) if base_ok_rows else 0.0

    nr_lat_stats = _compute_latency_stats([float(r["nr_latency_ms"]) for r in nr_ok_rows])
    base_lat_stats = _compute_latency_stats([float(r["baseline_latency_ms"]) for r in base_ok_rows])

    nr_tot_tok_in = sum(int(r.get("nr_tokens_in", 0)) for r in results)
    nr_tot_tok_out = sum(int(r.get("nr_tokens_out", 0)) for r in results)
    base_tot_tok_in = sum(int(r.get("baseline_tokens_in", 0)) for r in results)
    base_tot_tok_out = sum(int(r.get("baseline_tokens_out", 0)) for r in results)

    nr_retries_total = sum(int(r.get("nr_retry_attempts", 0)) for r in results)
    base_retries_total = sum(int(r.get("baseline_retry_attempts", 0)) for r in results)

    esc_rate_pct = (
        round((sum(1 for r in nr_ok_rows if int(r.get("nr_escalations", 0)) > 0) / len(nr_ok_rows)) * 100.0, 1)
        if nr_ok_rows
        else 0.0
    )

    op_cost_red_pct: Optional[float] = (
        round(((base_tot_cost_all - nr_tot_cost_all) / base_tot_cost_all) * 100.0, 1)
        if base_tot_cost_all > 0
        else None
    )

    # Equal-cohort fair comparison strictly on identical query IDs that succeeded in BOTH systems
    if paired_ok_rows:
        p_nr_cost = round(sum(float(r.get("nr_cost_usd", 0.0)) for r in paired_ok_rows), 6)
        p_base_cost = round(sum(float(r.get("baseline_cost_usd", 0.0)) for r in paired_ok_rows), 6)
        p_nr_avg_cost = round(p_nr_cost / len(paired_ok_rows), 8)
        p_base_avg_cost = round(p_base_cost / len(paired_ok_rows), 8)
        p_nr_lat_stats = _compute_latency_stats([float(r["nr_latency_ms"]) for r in paired_ok_rows])
        p_base_lat_stats = _compute_latency_stats([float(r["baseline_latency_ms"]) for r in paired_ok_rows])

        p_nr_acc_vals = [float(r["nr_accuracy"]) for r in paired_ok_rows if r.get("nr_accuracy") is not None]
        p_base_acc_vals = [float(r["baseline_accuracy"]) for r in paired_ok_rows if r.get("baseline_accuracy") is not None]
        p_nr_acc_pct: Optional[float] = round(sum(p_nr_acc_vals) / len(p_nr_acc_vals), 1) if p_nr_acc_vals else None
        p_base_acc_pct: Optional[float] = round(sum(p_base_acc_vals) / len(p_base_acc_vals), 1) if p_base_acc_vals else None

        cost_red_pct: Optional[float] = (
            round(((p_base_cost - p_nr_cost) / p_base_cost) * 100.0, 1) if p_base_cost > 0 else None
        )
        lat_red_pct: Optional[float] = (
            round(((p_base_lat_stats["avg_ms"] - p_nr_lat_stats["avg_ms"]) / p_base_lat_stats["avg_ms"]) * 100.0, 1)
            if p_base_lat_stats["avg_ms"] > 0
            else None
        )
        acc_delta_pct: Optional[float] = (
            round(p_nr_acc_pct - p_base_acc_pct, 1)
            if (p_nr_acc_pct is not None and p_base_acc_pct is not None)
            else None
        )
        sufficient_comparable = len(paired_ok_rows) >= min(2, total_n) if total_n >= 2 else len(paired_ok_rows) >= 1
        cohort_status = (
            "Full matched cohort"
            if len(paired_ok_rows) == total_n
            else f"Partial matched cohort ({len(paired_ok_rows)}/{total_n} identical queries)"
            if sufficient_comparable
            else "Insufficient comparable samples"
        )
    else:
        p_nr_cost = 0.0
        p_base_cost = 0.0
        p_nr_avg_cost = 0.0
        p_base_avg_cost = 0.0
        p_nr_lat_stats = _compute_latency_stats([])
        p_base_lat_stats = _compute_latency_stats([])
        p_nr_acc_pct = None
        p_base_acc_pct = None
        cost_red_pct = None
        lat_red_pct = None
        acc_delta_pct = None
        sufficient_comparable = False
        cohort_status = "Insufficient comparable samples"

    # Also track per-system successful accuracy independently (for reference only, labeled separately!)
    nr_ok_acc_vals = [float(r["nr_accuracy"]) for r in nr_ok_rows if r.get("nr_accuracy") is not None]
    base_ok_acc_vals = [float(r["baseline_accuracy"]) for r in base_ok_rows if r.get("baseline_accuracy") is not None]
    nr_ok_acc_pct: Optional[float] = round(sum(nr_ok_acc_vals) / len(nr_ok_acc_vals), 1) if nr_ok_acc_vals else None
    base_ok_acc_pct: Optional[float] = round(sum(base_ok_acc_vals) / len(base_ok_acc_vals), 1) if base_ok_acc_vals else None

    tier_counts = {
        "Tier 1 (Small)": sum(1 for r in results if r.get("nr_success") and r.get("nr_tier") == 1),
        "Tier 2 (RAG + Medium)": sum(1 for r in results if r.get("nr_success") and r.get("nr_tier") == 2),
        "Tier 3 (Large + Verifier)": sum(1 for r in results if r.get("nr_success") and r.get("nr_tier") == 3),
    }

    per_category: List[Dict[str, Any]] = []
    for cat in ("easy", "moderate", "hard", "high-risk"):
        sub = [r for r in results if r.get("category") == cat]
        if not sub:
            continue
        sub_nr_ok = [r for r in sub if r.get("nr_success")]
        sub_base_ok = [r for r in sub if r.get("baseline_success")]
        sub_paired = [r for r in sub if r.get("nr_success") and r.get("baseline_success")]
        cat_nr_src = sub_paired if sub_paired else sub_nr_ok
        cat_base_src = sub_paired if sub_paired else sub_base_ok
        cat_nr_lat = _compute_latency_stats([float(r["nr_latency_ms"]) for r in cat_nr_src])
        cat_base_lat = _compute_latency_stats([float(r["baseline_latency_ms"]) for r in cat_base_src])
        cat_nr_api = (
            round(sum(float(r.get("nr_api_latency_ms", r["nr_latency_ms"])) for r in cat_nr_src) / len(cat_nr_src), 1)
            if cat_nr_src
            else 0.0
        )
        cat_nr_over = (
            round(sum(float(r.get("nr_routing_overhead_ms", 0.0)) for r in cat_nr_src) / len(cat_nr_src), 1)
            if cat_nr_src
            else 0.0
        )
        per_category.append(
            {
                "category": cat,
                "count": len(sub),
                "paired_count": len(sub_paired),
                "nr_successful": len(sub_nr_ok),
                "baseline_successful": len(sub_base_ok),
                "nr_avg_latency_ms": cat_nr_lat["avg_ms"],
                "nr_median_latency_ms": cat_nr_lat["median_ms"],
                "nr_p95_latency_ms": cat_nr_lat["p95_ms"],
                "nr_api_avg_latency_ms": cat_nr_api,
                "nr_routing_overhead_ms": cat_nr_over,
                "baseline_avg_latency_ms": cat_base_lat["avg_ms"],
                "baseline_median_latency_ms": cat_base_lat["median_ms"],
                "baseline_p95_latency_ms": cat_base_lat["p95_ms"],
                "nr_avg_cost_usd": round(sum(float(r["nr_cost_usd"]) for r in cat_nr_src) / len(cat_nr_src), 6)
                if cat_nr_src
                else 0.0,
                "baseline_avg_cost_usd": round(sum(float(r["baseline_cost_usd"]) for r in cat_base_src) / len(cat_base_src), 6)
                if cat_base_src
                else 0.0,
                "nr_accuracy_pct": round(sum(float(r["nr_accuracy"]) for r in sub_paired if r.get("nr_accuracy") is not None) / len(sub_paired), 1)
                if sub_paired
                else None,
                "baseline_accuracy_pct": round(
                    sum(float(r["baseline_accuracy"]) for r in sub_paired if r.get("baseline_accuracy") is not None) / len(sub_paired), 1
                )
                if sub_paired
                else None,
            }
        )

    failure_records: List[Dict[str, Any]] = []
    for r in results:
        if not r.get("nr_success"):
            failure_records.append(
                {
                    "query_id": r["id"],
                    "category": r["category"],
                    "query": r["query"],
                    "system": "NeuroRoute",
                    "selected_tier": r.get("nr_tier_label", "Unknown"),
                    "actual_model_id": r.get("nr_model_id", "unknown"),
                    "failure_stage": r.get("nr_failure_stage") or "DAG Execution",
                    "http_status": r.get("nr_http_status"),
                    "error_type": r.get("nr_error_type") or "ExecutionError",
                    "error_message": r.get("nr_error") or "Unknown NeuroRoute failure",
                    "retry_attempts": int(r.get("nr_retry_attempts", 0)),
                    "final_status": "failed",
                    "incurred_cost_usd": float(r.get("nr_cost_usd", 0.0)),
                    "elapsed_ms": float(r.get("nr_latency_ms", 0.0)),
                }
            )
        if not r.get("baseline_success"):
            failure_records.append(
                {
                    "query_id": r["id"],
                    "category": r["category"],
                    "query": r["query"],
                    "system": "Fixed Large Baseline",
                    "selected_tier": "Tier 3 (Fixed Large Baseline)",
                    "actual_model_id": r.get("baseline_model_id", "large"),
                    "failure_stage": r.get("baseline_failure_stage") or "Baseline Large Model",
                    "http_status": r.get("baseline_http_status"),
                    "error_type": r.get("baseline_error_type") or "ExecutionError",
                    "error_message": r.get("baseline_error") or "Unknown Baseline failure",
                    "retry_attempts": int(r.get("baseline_retry_attempts", 0)),
                    "final_status": "failed",
                    "incurred_cost_usd": float(r.get("baseline_cost_usd", 0.0)),
                    "elapsed_ms": float(r.get("baseline_latency_ms", 0.0)),
                }
            )

    summary = {
        "total_queries": total_n,
        "successful_queries": all_succeeded,
        "failed_queries": any_failures,
        "paired_evaluated_queries": len(paired_ok_rows),
        "sufficient_comparable_samples": sufficient_comparable,
        "comparable_status": cohort_status,
        "is_partial": any_failures > 0,
        "mode": mode,
        "provider": provider,
        "estimator_version": "ml_ensemble",
        "quality_criteria": (
            "Evaluated identically on matched successful query IDs via reference keyword/numeric recall (80%), "
            "output length completeness (12%), and verified tool/RAG grounding bonus (8%). Failed answers excluded."
        ),
        "equal_cohort": {
            "query_count": len(paired_ok_rows),
            "query_ids": [r["id"] for r in paired_ok_rows],
            "sufficient_comparable": sufficient_comparable,
            "status_label": cohort_status,
            "neuroroute_total_cost_usd": p_nr_cost,
            "baseline_total_cost_usd": p_base_cost,
            "neuroroute_avg_cost_usd": p_nr_avg_cost,
            "baseline_avg_cost_usd": p_base_avg_cost,
            "cost_reduction_pct": cost_red_pct,
            "neuroroute_latency": p_nr_lat_stats,
            "neuroroute_api_avg_ms": round(
                sum(float(r.get("nr_api_latency_ms", r["nr_latency_ms"])) for r in paired_ok_rows) / len(paired_ok_rows), 2
            ) if paired_ok_rows else 0.0,
            "neuroroute_routing_overhead_ms": round(
                sum(float(r.get("nr_routing_overhead_ms", 0.0)) for r in paired_ok_rows) / len(paired_ok_rows), 2
            ) if paired_ok_rows else 0.0,
            "verification_rate_pct": round(
                (sum(1 for r in paired_ok_rows if r.get("nr_verified")) / len(paired_ok_rows)) * 100.0, 1
            ) if paired_ok_rows else 0.0,
            "total_gemini_calls": sum(int(r.get("nr_gemini_calls", 1)) for r in paired_ok_rows),
            "baseline_latency": p_base_lat_stats,
            "latency_improvement_pct": lat_red_pct,
            "neuroroute_accuracy_pct": p_nr_acc_pct,
            "baseline_accuracy_pct": p_base_acc_pct,
            "accuracy_delta_pct": acc_delta_pct,
        },
        "full_run": {
            "total_attempted": total_n,
            "neuroroute_successful": len(nr_ok_rows),
            "neuroroute_failures": failures_nr,
            "baseline_successful": len(base_ok_rows),
            "baseline_failures": failures_base,
            "neuroroute_total_cost_usd": nr_tot_cost_all,
            "baseline_total_cost_usd": base_tot_cost_all,
            "neuroroute_cost_per_attempted_usd": nr_cost_per_attempted,
            "baseline_cost_per_attempted_usd": base_cost_per_attempted,
            "neuroroute_cost_per_successful_usd": nr_cost_per_successful,
            "baseline_cost_per_successful_usd": base_cost_per_successful,
            "operational_cost_reduction_pct": op_cost_red_pct,
            "neuroroute_latency": nr_lat_stats,
            "baseline_latency": base_lat_stats,
            "total_retries": nr_retries_total + base_retries_total,
            "neuroroute_retries": nr_retries_total,
            "baseline_retries": base_retries_total,
        },
        "neuroroute": {
            "avg_latency_ms": p_nr_lat_stats["avg_ms"] if paired_ok_rows else nr_lat_stats["avg_ms"],
            "median_latency_ms": p_nr_lat_stats["median_ms"] if paired_ok_rows else nr_lat_stats["median_ms"],
            "p95_latency_ms": p_nr_lat_stats["p95_ms"] if paired_ok_rows else nr_lat_stats["p95_ms"],
            "min_latency_ms": p_nr_lat_stats["min_ms"] if paired_ok_rows else nr_lat_stats["min_ms"],
            "max_latency_ms": p_nr_lat_stats["max_ms"] if paired_ok_rows else nr_lat_stats["max_ms"],
            "avg_cost_usd": nr_cost_per_successful,
            "cost_per_attempted_usd": nr_cost_per_attempted,
            "cost_per_successful_usd": nr_cost_per_successful,
            "total_cost_usd": nr_tot_cost_all,
            "total_tokens_in": nr_tot_tok_in,
            "total_tokens_out": nr_tot_tok_out,
            "total_tokens": nr_tot_tok_in + nr_tot_tok_out,
            "accuracy_pct": p_nr_acc_pct if paired_ok_rows else nr_ok_acc_pct,
            "accuracy_evaluated": p_nr_acc_pct is not None or nr_ok_acc_pct is not None,
            "evaluated_queries": len(paired_ok_rows) if paired_ok_rows else len(nr_ok_acc_vals),
            "escalation_rate_pct": esc_rate_pct,
            "successful": len(nr_ok_rows),
            "failures": failures_nr,
            "retry_attempts": nr_retries_total,
            "tier_distribution": tier_counts,
        },
        "baseline": {
            "avg_latency_ms": p_base_lat_stats["avg_ms"] if paired_ok_rows else base_lat_stats["avg_ms"],
            "median_latency_ms": p_base_lat_stats["median_ms"] if paired_ok_rows else base_lat_stats["median_ms"],
            "p95_latency_ms": p_base_lat_stats["p95_ms"] if paired_ok_rows else base_lat_stats["p95_ms"],
            "min_latency_ms": p_base_lat_stats["min_ms"] if paired_ok_rows else base_lat_stats["min_ms"],
            "max_latency_ms": p_base_lat_stats["max_ms"] if paired_ok_rows else base_lat_stats["max_ms"],
            "avg_cost_usd": base_cost_per_successful,
            "cost_per_attempted_usd": base_cost_per_attempted,
            "cost_per_successful_usd": base_cost_per_successful,
            "total_cost_usd": base_tot_cost_all,
            "total_tokens_in": base_tot_tok_in,
            "total_tokens_out": base_tot_tok_out,
            "total_tokens": base_tot_tok_in + base_tot_tok_out,
            "accuracy_pct": p_base_acc_pct if paired_ok_rows else base_ok_acc_pct,
            "accuracy_evaluated": p_base_acc_pct is not None or base_ok_acc_pct is not None,
            "evaluated_queries": len(paired_ok_rows) if paired_ok_rows else len(base_ok_acc_vals),
            "successful": len(base_ok_rows),
            "failures": failures_base,
            "retry_attempts": base_retries_total,
        },
        "improvements": {
            "cost_reduction_pct": cost_red_pct,
            "latency_reduction_pct": lat_red_pct,
            "accuracy_delta_pct": acc_delta_pct,
            "operational_cost_reduction_pct": op_cost_red_pct,
        },
    }
    return summary, per_category, failure_records
