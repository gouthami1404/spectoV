"""Comprehensive tests for Intelligent Query Decomposition & Multi-Route Execution."""

from __future__ import annotations

import asyncio
import time
from typing import Dict, List
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.config import RuntimeSettings
from backend.decomposition.engine import (
    cancel_decomposition,
    run_decomposition_execution,
)
from backend.decomposition.planner import (
    create_decomposition_plan,
    validate_and_normalize_subtasks,
)
from backend.decomposition.router import assign_subtask_route, route_all_subtasks
from backend.decomposition.schemas import (
    DecomposeExecuteRequest,
    DecompositionPlan,
    SubtaskSpec,
)
from backend.decomposition.storage import get_decomposition_run, init_decomposition_db
from backend.main import app


@pytest.fixture(autouse=True)
def _ensure_decomp_db():
    init_decomposition_db()


# ---------------------------------------------------------------------------
# 1. Decomposition & Plan Validation Tests
# ---------------------------------------------------------------------------

def test_simple_queries_do_not_decompose():
    settings = RuntimeSettings(mode="mock")
    for q in ("What is NLP?", "Calculate 25 * 48"):
        plan = asyncio.run(
            create_decomposition_plan(
                query=q,
                settings=settings,
                max_tasks=6,
                max_depth=1,
            )
        )
        assert plan.should_decompose is False, f"Expected direct execution for {q!r}"
        assert "Direct execution" in plan.decision_reason
        assert len(plan.subtasks) == 1
        assert plan.subtasks[0].task_id == "T1"


def test_complex_query_decomposes_into_structured_subtasks():
    settings = RuntimeSettings(mode="mock")
    query = (
        "Analyze renewable energy adoption trends, calculate 120 * 1.15 projected capacity, "
        "identify grid integration risks, and recommend policy strategies."
    )
    plan = asyncio.run(
        create_decomposition_plan(
            query=query,
            settings=settings,
            max_tasks=6,
            max_depth=1,
        )
    )
    assert plan.should_decompose is True
    assert len(plan.subtasks) >= 2
    assert plan.main_objective
    assert len(plan.parallel_groups) >= 1


def test_validate_and_normalize_rejects_empty_plan():
    with pytest.raises(ValueError, match="zero subtasks"):
        validate_and_normalize_subtasks([], max_tasks=6)


def test_validate_and_normalize_deduplicates_and_handles_missing_deps():
    raw = [
        {"task_id": "T1", "title": "Fetch data", "description": "Retrieve quarterly revenue figures", "depends_on": []},
        {"task_id": "T2", "title": "Fetch data", "description": "Retrieve quarterly revenue figures", "depends_on": []},
        {"task_id": "T3", "title": "Compute", "description": "Calculate growth rate", "depends_on": ["T1", "T999"]},
    ]
    tasks, edges, waves, strategy, warnings = validate_and_normalize_subtasks(
        raw, max_tasks=6, strict_reject_invalid=False
    )
    assert len(tasks) == 2
    assert [t.task_id for t in tasks] == ["T1", "T3"]
    assert tasks[1].depends_on == ["T1"]
    assert any("missing" in w.lower() for w in warnings)
    assert waves == [["T1"], ["T3"]]
    assert strategy == "sequential_dag"
    assert edges == [{"source": "T1", "target": "T3"}]


# ---------------------------------------------------------------------------
# 2. DAG Cycle Detection & Parallel / Sequential Execution Tests
# ---------------------------------------------------------------------------

def test_cycle_detection_strict_and_non_strict():
    cyclic = [
        {"task_id": "T1", "title": "Step A", "description": "Analyze A", "depends_on": ["T2"]},
        {"task_id": "T2", "title": "Step B", "description": "Analyze B", "depends_on": ["T1"]},
    ]
    with pytest.raises(ValueError, match="Dependency cycle detected"):
        validate_and_normalize_subtasks(cyclic, max_tasks=6, strict_reject_invalid=True)

    tasks, _edges, waves, _strategy, warnings = validate_and_normalize_subtasks(
        cyclic, max_tasks=6, strict_reject_invalid=False
    )
    assert len(tasks) == 2
    assert any("cyclic" in w.lower() for w in warnings)
    assert sum(len(w) for w in waves) == 2


def test_parallel_and_sequential_dag_execution():
    """T1 and T2 are independent (parallel wave 0); T3 depends on both (sequential wave 1)."""
    subtasks = [
        SubtaskSpec(task_id="T1", title="Calculate A", description="Calculate 10 * 5", task_type="calculation", depends_on=[]),
        SubtaskSpec(task_id="T2", title="Calculate B", description="Calculate 20 * 3", task_type="calculation", depends_on=[]),
        SubtaskSpec(task_id="T3", title="Synthesize", description="Summarize both calculations", task_type="synthesis", depends_on=["T1", "T2"]),
    ]
    subtasks = route_all_subtasks(subtasks, provider="gemini", mode="mock")
    plan = DecompositionPlan(
        plan_id="plan-parallel-test",
        query="Calculate 10 * 5 and 20 * 3, then summarize both",
        should_decompose=True,
        decision_reason="Multi-step test",
        execution_strategy="hybrid_dag",
        main_objective="Compute and summarize",
        predicted_complexity=0.5,
        predicted_risk=0.2,
        ml_tier_hint="moderate",
        subtasks=subtasks,
        edges=[{"source": "T1", "target": "T3"}, {"source": "T2", "target": "T3"}],
        parallel_groups=[["T1", "T2"], ["T3"]],
    )

    start_times: Dict[str, float] = {}
    end_times: Dict[str, float] = {}

    async def fake_exec(task, task_map, plan, mode, provider, session_id, active_doc_id, use_document_rag, uploaded_docs):
        start_times[task.task_id] = time.perf_counter()
        await asyncio.sleep(0.06)
        end_times[task.task_id] = time.perf_counter()
        task.status = "completed"
        task.output_text = f"Output for {task.task_id}"
        task.latency_ms = 60.0
        task.cost_usd = 0.0001
        task.tokens_in = 10
        task.tokens_out = 12
        return task

    with patch("backend.decomposition.engine._execute_single_subtask", side_effect=fake_exec):
        rec = asyncio.run(
            run_decomposition_execution(
                DecomposeExecuteRequest(
                    query=plan.query,
                    plan_override=plan,
                    allow_adaptive_redecomposition=False,
                ),
                settings=RuntimeSettings(mode="mock"),
            )
        )

    assert rec.status == "completed"
    # T1 and T2 must both finish before T3 starts
    assert end_times["T1"] <= start_times["T3"]
    assert end_times["T2"] <= start_times["T3"]
    # T1 and T2 overlap in parallel
    assert max(start_times["T1"], start_times["T2"]) < min(end_times["T1"], end_times["T2"])


# ---------------------------------------------------------------------------
# 3. Subtask-Level Routing Tests
# ---------------------------------------------------------------------------

def test_subtasks_receive_distinct_pathways_and_simple_does_not_force_large():
    t_calc = SubtaskSpec(task_id="T1", title="Math", description="Calculate 25 * 48", task_type="calculation")
    t_ret = SubtaskSpec(task_id="T2", title="Doc Lookup", description="Retrieve revenue data from the uploaded report", task_type="retrieval")
    t_ver = SubtaskSpec(task_id="T3", title="Audit", description="Verify consistency of claims and numbers", task_type="verification")
    t_simple = SubtaskSpec(task_id="T4", title="Define", description="What is NLP?", task_type="general")

    routed = route_all_subtasks([t_calc, t_ret, t_ver, t_simple], provider="gemini", mode="real", has_active_docs=True)
    assert routed[0].assigned_pathway == "tool"
    assert routed[0].configured_model_id == "ast-calculator-unit-tool"
    assert routed[1].assigned_pathway == "retrieval"
    assert routed[1].configured_model_id == "faiss-all-minilm-l6-v2"
    assert routed[2].assigned_pathway == "verifier"
    assert routed[2].configured_model_id
    assert routed[3].assigned_pathway in ("small", "medium")
    assert routed[3].assigned_pathway != "large"
    assert routed[3].configured_model_id


# ---------------------------------------------------------------------------
# 4. Adaptive Re-Decomposition, Failure, Cancellation, & Real-Mode Error Tests
# ---------------------------------------------------------------------------

def test_adaptive_redecomposition_splits_complex_parent_and_updates_dag():
    parent = SubtaskSpec(
        task_id="T1",
        title="Complex Analysis",
        description="Analyze global supply chain bottlenecks, geopolitical tariff shocks, and semiconductor inventory risk",
        task_type="analysis",
        complexity=0.82,
        risk=0.65,
        depth=0,
        depends_on=[],
    )
    downstream = SubtaskSpec(
        task_id="T2",
        title="Recommendations",
        description="Recommend mitigation strategies",
        task_type="synthesis",
        complexity=0.35,
        depth=0,
        depends_on=["T1"],
    )
    parent = assign_subtask_route(parent, mode="mock")
    parent.complexity = 0.82
    downstream = assign_subtask_route(downstream, mode="mock")

    plan = DecompositionPlan(
        plan_id="plan-adaptive",
        query="Analyze global supply chain bottlenecks, geopolitical tariff shocks, and semiconductor inventory risk and recommend mitigation strategies",
        should_decompose=True,
        decision_reason="Complex multi-aspect query",
        execution_strategy="sequential_dag",
        main_objective="Analyze and recommend",
        predicted_complexity=0.82,
        predicted_risk=0.65,
        ml_tier_hint="hard",
        subtasks=[parent, downstream],
        edges=[{"source": "T1", "target": "T2"}],
        parallel_groups=[["T1"], ["T2"]],
        max_tasks=6,
        max_depth=1,
    )

    rec = asyncio.run(
        run_decomposition_execution(
            DecomposeExecuteRequest(
                query=plan.query,
                plan_override=plan,
                allow_adaptive_redecomposition=True,
            ),
            settings=RuntimeSettings(mode="mock"),
        )
    )

    assert rec.status == "completed"
    assert rec.redecomposed_count >= 1
    redecomposed = [t for t in rec.subtasks if t.status == "redecomposed"]
    children = [t for t in rec.subtasks if t.parent_task_id == "T1"]
    assert len(redecomposed) == 1
    assert len(children) >= 2
    t2 = next(t for t in rec.subtasks if t.task_id == "T2")
    assert all(c.task_id in t2.depends_on for c in children)
    assert t2.status == "completed"


def test_task_failure_skips_dependents_without_corrupting_siblings():
    t1 = SubtaskSpec(task_id="T1", title="Failing Task", description="Fetch missing external metrics", task_type="analysis", depends_on=[])
    t2 = SubtaskSpec(task_id="T2", title="Sibling Task", description="Calculate 10 + 20", task_type="calculation", depends_on=[])
    t3 = SubtaskSpec(task_id="T3", title="Dependent Task", description="Combine T1 results", task_type="synthesis", depends_on=["T1"])
    tasks = route_all_subtasks([t1, t2, t3], mode="mock")

    plan = DecompositionPlan(
        plan_id="plan-fail-test",
        query="Test partial failure",
        should_decompose=True,
        decision_reason="Test",
        execution_strategy="hybrid_dag",
        main_objective="Test",
        predicted_complexity=0.5,
        predicted_risk=0.3,
        ml_tier_hint="moderate",
        subtasks=tasks,
        edges=[{"source": "T1", "target": "T3"}],
        parallel_groups=[["T1", "T2"], ["T3"]],
    )

    async def mock_exec(task, task_map, plan, mode, provider, session_id, active_doc_id, use_document_rag, uploaded_docs):
        if task.task_id == "T1":
            task.status = "failed"
            task.error = "Simulated upstream API failure"
            task.latency_ms = 5.0
            return task
        task.status = "completed"
        task.output_text = f"Done {task.task_id}"
        task.latency_ms = 10.0
        return task

    with patch("backend.decomposition.engine._execute_single_subtask", side_effect=mock_exec):
        rec = asyncio.run(
            run_decomposition_execution(
                DecomposeExecuteRequest(query=plan.query, plan_override=plan, allow_adaptive_redecomposition=False),
                settings=RuntimeSettings(mode="mock"),
            )
        )

    by_id = {t.task_id: t for t in rec.subtasks}
    assert by_id["T1"].status == "failed"
    assert by_id["T2"].status == "completed"
    assert by_id["T3"].status == "skipped"
    assert rec.status == "partial"
    assert len(rec.aggregation_summary.limitations) >= 1


def test_cancellation_stops_execution_cleanly():
    t1 = SubtaskSpec(task_id="T1", title="Slow Task", description="Analyze step 1", task_type="analysis", depends_on=[])
    t2 = SubtaskSpec(task_id="T2", title="Next Task", description="Analyze step 2", task_type="synthesis", depends_on=["T1"])
    tasks = route_all_subtasks([t1, t2], mode="mock")

    plan = DecompositionPlan(
        plan_id="plan-cancel",
        query="Cancel test",
        should_decompose=True,
        decision_reason="Test",
        execution_strategy="sequential_dag",
        main_objective="Test",
        predicted_complexity=0.5,
        predicted_risk=0.3,
        ml_tier_hint="moderate",
        subtasks=tasks,
        edges=[{"source": "T1", "target": "T2"}],
        parallel_groups=[["T1"], ["T2"]],
    )

    exec_id = "dec-cancel-unit-test"

    async def slow_exec(task, task_map, plan, mode, provider, session_id, active_doc_id, use_document_rag, uploaded_docs):
        cancel_decomposition(exec_id)
        await asyncio.sleep(0.02)
        task.status = "completed"
        task.output_text = "Partial"
        task.latency_ms = 20.0
        return task

    with patch("backend.decomposition.engine._execute_single_subtask", side_effect=slow_exec):
        rec = asyncio.run(
            run_decomposition_execution(
                DecomposeExecuteRequest(
                    query=plan.query,
                    plan_override=plan,
                    client_execution_id=exec_id,
                    allow_adaptive_redecomposition=False,
                ),
                settings=RuntimeSettings(mode="mock"),
            )
        )

    assert rec.status == "cancelled"
    t2_after = next(t for t in rec.subtasks if t.task_id == "T2")
    assert t2_after.status != "completed"


def test_real_mode_error_does_not_silently_fallback_to_mock():
    with (
        patch("backend.decomposition.planner.resolve_execution_mode", return_value="real"),
        patch("backend.decomposition.planner.call_llm_tier", new=AsyncMock(side_effect=RuntimeError("429 Quota exceeded"))),
    ):
        with pytest.raises(RuntimeError, match="Quota exceeded|decomposition planning failed"):
            asyncio.run(
                create_decomposition_plan(
                    query="Analyze AI adoption trends, calculate 10 * 5, and recommend governance strategies",
                    settings=RuntimeSettings(mode="real"),
                )
            )


# ---------------------------------------------------------------------------
# 5. FastAPI Endpoints & Regression Integration Tests
# ---------------------------------------------------------------------------

def test_decomposition_api_endpoints_and_existing_routes_intact():
    client = TestClient(app)

    # Confirm existing health endpoint still works
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    # Plan endpoint (mock mode)
    plan_res = client.post(
        "/api/decompose/plan",
        json={
            "query": "Analyze cloud migration costs, calculate 500 * 12, and recommend a phased rollout.",
            "mode": "mock",
            "max_tasks": 6,
            "max_depth": 1,
        },
    )
    assert plan_res.status_code == 200
    plan_data = plan_res.json()
    assert plan_data["should_decompose"] is True
    assert len(plan_data["subtasks"]) >= 2

    # Execute endpoint (mock mode)
    exec_res = client.post(
        "/api/decompose/execute",
        json={
            "query": "Analyze cloud migration costs, calculate 500 * 12, and recommend a phased rollout.",
            "plan": plan_data,
            "mode": "mock",
            "allow_adaptive_redecomposition": True,
        },
    )
    assert exec_res.status_code == 200
    exec_data = exec_res.json()
    exec_id = exec_data["execution_id"]
    assert exec_data["status"] == "completed"
    assert exec_data["aggregated_answer"]
    assert exec_data["aggregation_summary"] is not None

    # Status & Result & History endpoints
    status_res = client.get(f"/api/decompose/status/{exec_id}")
    assert status_res.status_code == 200
    assert status_res.json()["execution_id"] == exec_id

    result_res = client.get(f"/api/decompose/result/{exec_id}")
    assert result_res.status_code == 200
    assert result_res.json()["aggregated_answer"] == exec_data["aggregated_answer"]

    hist_res = client.get("/api/decompose/history")
    assert hist_res.status_code == 200
    assert any(r["execution_id"] == exec_id for r in hist_res.json()["runs"])

    # Confirm persisted in SQLite
    persisted = get_decomposition_run(exec_id)
    assert persisted is not None
    assert persisted["execution_id"] == exec_id

    # Confirm existing /api/route still works identically
    route_res = client.post("/api/route", json={"query": "What is 2 + 2?"})
    assert route_res.status_code == 200
    assert "answer" in route_res.json()
