"""Multi-Route DAG Execution Engine, Adaptive Re-Decomposition, and Result Aggregation."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
import networkx as nx

from backend.config import RuntimeSettings, get_model_names, resolve_execution_mode
from backend.decomposition.planner import (
    _extract_json_block,
    build_decomposition_graph,
    create_decomposition_plan,
)
from backend.decomposition.router import assign_subtask_route
from backend.decomposition.schemas import (
    AggregationSummary,
    DecomposeExecuteRequest,
    DecompositionExecutionRecord,
    DecompositionPlan,
    SubtaskSpec,
)
from backend.decomposition.storage import get_decomposition_run, save_decomposition_run
from backend.nodes.base import NodeContext
from backend.nodes.llm_providers import call_llm_tier, call_verifier_llm
from backend.nodes.rag_controller import get_rag_controller
from backend.nodes.retrieval import RetrievalNode
from backend.nodes.tools import ToolNode
from backend.storage.db import get_tier_telemetry_stats, list_uploaded_documents

EventCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]

# Live in-memory execution registry & cancellation signals
ACTIVE_DECOMPOSITIONS: Dict[str, DecompositionExecutionRecord] = {}
CANCEL_EVENTS: Dict[str, asyncio.Event] = {}


def cancel_decomposition(execution_id: str) -> bool:
    ev = CANCEL_EVENTS.get(execution_id)
    if ev is None:
        return False
    ev.set()
    rec = ACTIVE_DECOMPOSITIONS.get(execution_id)
    if rec and rec.status in ("planned", "running"):
        rec.status = "cancelled"
    return True


def get_decomposition_status(execution_id: str) -> Optional[DecompositionExecutionRecord]:
    live = ACTIVE_DECOMPOSITIONS.get(execution_id)
    if live is not None:
        return live
    persisted = get_decomposition_run(execution_id)
    if persisted is not None:
        return DecompositionExecutionRecord(**persisted)
    return None


def _should_adaptively_redecompose(
    task: SubtaskSpec,
    plan: DecompositionPlan,
    all_tasks: List[SubtaskSpec],
    allow_adaptive: bool,
    total_cost: float,
    total_latency_ms: float,
    max_cost: float,
    max_latency_ms: float,
) -> Tuple[bool, str]:
    if not allow_adaptive or not plan.should_decompose:
        return False, ""
    if task.depth >= plan.max_depth:
        return False, ""
    if len(all_tasks) >= plan.max_tasks:
        return False, ""
    if total_cost >= max_cost * 0.85 or total_latency_ms >= max_latency_ms * 0.85:
        return False, ""
    if task.task_type in ("calculation", "retrieval", "verification"):
        return False, ""

    # Trigger when complexity is genuinely high with multiple separable facets
    clauses = [c.strip() for c in re.split(r"[,;]|\band\b|\bincluding\b", task.description) if c.strip()]
    if task.complexity >= 0.68 and len(clauses) >= 2 and task.depth == 0:
        return (
            True,
            f"Subtask '{task.task_id}' predicted complexity={task.complexity:.2f} spans {len(clauses)} distinct aspects; "
            f"adaptively splitting into focused child subtasks.",
        )
    return False, ""


async def _generate_child_subtasks(
    parent: SubtaskSpec,
    plan: DecompositionPlan,
    existing_ids: set[str],
    existing_descs: set[str],
    remaining_slots: int,
    mode: str,
    provider: str,
    has_active_docs: bool,
) -> Tuple[List[SubtaskSpec], float, int, int]:
    """Split an overly complex parent task into 2-3 focused child subtasks."""
    if remaining_slots < 2:
        return [], 0.0, 0, 0

    max_children = min(3, remaining_slots)
    cost = 0.0
    tin = 0
    tout = 0

    if mode == "mock":
        parts = [p.strip(" .?") for p in re.split(r"[,;]|\band\b|\bincluding\b", parent.description) if p.strip(" .?")]
        if len(parts) < 2:
            parts = [
                f"Examine core drivers of: {parent.description}",
                f"Evaluate risks and quantitative impact of: {parent.description}",
            ]
        raw_children = [
            {
                "title": p[:48],
                "description": p,
                "task_type": "analysis",
                "expected_output": f"Focused analysis of {p}",
            }
            for p in parts[:max_children]
        ]
    else:
        prompt = (
            "Break this single complex subtask into 2 to "
            f"{max_children} smaller, focused, non-overlapping child subtasks.\n"
            "Return STRICT JSON ONLY:\n"
            '{"subtasks": [{"title": "...", "description": "...", "task_type": "analysis|reasoning|calculation|retrieval", "expected_output": "..."}]}\n'
            f"Parent Task: {parent.description}\n"
            f"Original Query Context: {plan.query}"
        )
        res = await call_llm_tier(
            tier="small",
            query=prompt,
            passages=[],
            tool_outputs=[],
            mode="real",
            provider=provider,
            max_tokens=600,
            simulate_delay=False,
        )
        cost = float(res.get("cost_usd", 0.0))
        tin = int(res.get("tokens_in", 0))
        tout = int(res.get("tokens_out", 0))
        if res.get("error"):
            return [], cost, tin, tout
        parsed = _extract_json_block(str(res.get("answer") or ""))
        if not parsed or not isinstance(parsed.get("subtasks"), list):
            return [], cost, tin, tout
        raw_children = parsed["subtasks"][:max_children]

    stats = get_tier_telemetry_stats()
    children: List[SubtaskSpec] = []
    for idx, rc in enumerate(raw_children, start=1):
        desc = str(rc.get("description") or rc.get("title") or "").strip()
        norm = re.sub(r"\s+", " ", desc.lower())
        if not desc or norm in existing_descs:
            continue
        cid = f"{parent.task_id}.{idx}"
        while cid in existing_ids:
            cid = f"{cid}_c"
        existing_ids.add(cid)
        existing_descs.add(norm)
        ttype = str(rc.get("task_type") or "analysis").lower()
        if ttype not in ("retrieval", "calculation", "analysis", "reasoning", "verification", "synthesis", "general"):
            ttype = "analysis"

        child = SubtaskSpec(
            task_id=cid,
            parent_task_id=parent.task_id,
            depth=parent.depth + 1,
            title=str(rc.get("title") or desc[:48]).strip(),
            description=desc,
            task_type=ttype,  # type: ignore[arg-type]
            depends_on=list(parent.depends_on),
            required_information=parent.required_information,
            expected_output=str(rc.get("expected_output") or ""),
            generation_reason=f"Adaptively split from '{parent.task_id}' due to high complexity ({parent.complexity:.2f}).",
            dependency_reason=parent.dependency_reason,
            can_run_parallel=True,
        )
        child = assign_subtask_route(
            child,
            provider=provider,
            mode=mode,
            has_active_docs=has_active_docs,
            tier_stats=stats,
        )
        children.append(child)

    if len(children) < 2:
        return [], cost, tin, tout
    return children, cost, tin, tout


async def _execute_single_subtask(
    task: SubtaskSpec,
    task_map: Dict[str, SubtaskSpec],
    plan: DecompositionPlan,
    mode: str,
    provider: str,
    session_id: Optional[str],
    active_doc_id: Optional[str],
    use_document_rag: Optional[bool],
    uploaded_docs: List[Dict[str, Any]],
) -> SubtaskSpec:
    """Execute one subtask using its assigned pathway (Tool, FAISS Retrieval, Verifier, or LLM tier)."""
    task.started_at = datetime.now(timezone.utc).isoformat()
    dep_outputs = []
    dep_passages: List[Dict[str, Any]] = []
    dep_tools: List[Dict[str, Any]] = []

    for dep_id in task.depends_on:
        dep = task_map.get(dep_id)
        if not dep:
            continue
        if dep.status == "redecomposed":
            for cid in dep.child_task_ids:
                ch = task_map.get(cid)
                if ch and ch.status == "completed":
                    dep_outputs.append(f"[{ch.task_id} - {ch.title}]: {ch.output_text}")
                    if ch.metadata.get("passages"):
                        dep_passages.extend(ch.metadata["passages"])
                    if ch.metadata.get("tool_outputs"):
                        dep_tools.extend(ch.metadata["tool_outputs"])
        elif dep.status == "completed":
            dep_outputs.append(f"[{dep.task_id} - {dep.title}]: {dep.output_text}")
            if dep.metadata.get("passages"):
                dep_passages.extend(dep.metadata["passages"])
            if dep.metadata.get("tool_outputs"):
                dep_tools.extend(dep.metadata["tool_outputs"])

    if task.assigned_pathway == "tool":
        ctx = NodeContext(
            query=task.description + (" " + " ".join(dep_outputs) if dep_outputs else ""),
            mode=mode,  # type: ignore[arg-type]
            provider=provider,  # type: ignore[arg-type]
            simulate_delay=False,
        )
        res = await ToolNode().execute(ctx)
        task.status = res.status  # type: ignore[assignment]
        task.output_text = res.output_text
        task.output_snippet = res.output_snippet
        task.latency_ms = res.latency_ms
        task.cost_usd = res.cost_usd
        task.metadata["tool_outputs"] = ctx.tool_outputs
        if res.status == "failed":
            task.error = str(res.metadata.get("error") or "Tool execution failed")
        task.completed_at = datetime.now(timezone.utc).isoformat()
        return task

    if task.assigned_pathway == "retrieval":
        ret_node = RetrievalNode(top_k=4)
        ctrl = get_rag_controller(ret_node.store)
        rag_dec = ctrl.assess(
            query=task.description,
            session_id=session_id,
            active_doc_id=active_doc_id,
            use_document_rag=use_document_rag,
            ml_needs_retrieval=True,
            top_k=4,
        )
        if rag_dec.operating_mode == "STRICT_DOCUMENT_GROUNDED" and not rag_dec.evidence_sufficient:
            task.status = "completed"
            task.latency_ms = float((rag_dec.timing_breakdown or {}).get("retrieval_ms", 0.0))
            task.output_text = (
                "No relevant evidence found in the active uploaded document(s) for this subtask "
                f"(status={rag_dec.rag_status}, max_sim={rag_dec.max_relevance:.2f})."
            )
            task.output_snippet = task.output_text[:200]
            task.metadata["rag_decision"] = rag_dec.to_dict()
            task.metadata["evidence_missing"] = True
            task.completed_at = datetime.now(timezone.utc).isoformat()
            return task

        ctx = NodeContext(
            query=task.description,
            mode=mode,  # type: ignore[arg-type]
            provider=provider,  # type: ignore[arg-type]
            simulate_delay=False,
            extra={
                "session_id": session_id,
                "uploaded_docs": uploaded_docs,
                "active_doc_ids": rag_dec.active_doc_ids,
                "rag_mode": rag_dec.rag_mode,
                "pre_retrieved_passages": rag_dec.candidate_passages,
                "rag_decision": rag_dec.to_dict(),
            },
        )
        res = await ret_node.execute(ctx)
        task.status = res.status  # type: ignore[assignment]
        task.output_text = res.output_text
        task.output_snippet = res.output_snippet
        task.latency_ms = res.latency_ms
        task.tokens_in = res.tokens_in
        task.tokens_out = res.tokens_out
        task.cost_usd = res.cost_usd
        task.metadata["passages"] = ctx.retrieved_passages
        task.metadata["rag_decision"] = rag_dec.to_dict()
        task.completed_at = datetime.now(timezone.utc).isoformat()
        return task

    if task.assigned_pathway == "verifier":
        candidate_txt = "\n\n".join(dep_outputs) if dep_outputs else plan.query
        res = await call_verifier_llm(
            query=task.description,
            candidate_answer=candidate_txt,
            passages=dep_passages,
            tool_outputs=dep_tools,
            mode=mode,
            provider=provider,
            simulate_delay=False,
            risk_score=task.risk,
        )
        task.latency_ms = float(res.get("latency_ms", 0.0))
        task.tokens_in = int(res.get("tokens_in", 0))
        task.tokens_out = int(res.get("tokens_out", 0))
        task.cost_usd = float(res.get("cost_usd", 0.0))
        task.confirmed_api_model_id = res.get("confirmed_api_model_id")
        if res.get("error"):
            task.status = "failed"
            task.error = str(res["error"])
            task.output_text = f"[Verification Error] {task.error}"
        else:
            task.status = "completed"
            task.verification_status = str(res.get("verdict_status") or "PASS")
            task.verification_verdict = str(res.get("verdict") or "")
            task.output_text = task.verification_verdict
        task.output_snippet = task.output_text[:200]
        task.completed_at = datetime.now(timezone.utc).isoformat()
        return task

    # LLM Tier (small / medium / large)
    prompt_query = task.description
    if dep_outputs:
        prompt_query = (
            f"Subtask: {task.description}\n\n"
            f"Upstream Completed Subtask Findings:\n" + "\n".join(dep_outputs)
        )
    res = await call_llm_tier(
        tier=task.assigned_pathway,
        query=prompt_query,
        passages=dep_passages,
        tool_outputs=dep_tools,
        mode=mode,
        provider=provider,
        max_tokens=768 if task.assigned_pathway == "large" else 512,
        simulate_delay=False,
        risk_score=task.risk,
    )
    task.latency_ms = float(res.get("latency_ms", 0.0))
    task.tokens_in = int(res.get("tokens_in", 0))
    task.tokens_out = int(res.get("tokens_out", 0))
    task.cost_usd = float(res.get("cost_usd", 0.0))
    task.confirmed_api_model_id = res.get("confirmed_api_model_id")
    if res.get("error"):
        task.status = "failed"
        task.error = str(res["error"])
        task.output_text = str(res.get("answer") or f"[API Error] {task.error}")
    else:
        task.status = "completed"
        task.output_text = str(res.get("answer") or "")
    task.output_snippet = task.output_text[:200]
    task.completed_at = datetime.now(timezone.utc).isoformat()
    return task


async def _aggregate_and_verify(
    plan: DecompositionPlan,
    subtasks: List[SubtaskSpec],
    mode: str,
    provider: str,
) -> Tuple[str, AggregationSummary, float, int, int, float]:
    """
    Combine leaf subtask outputs into one coherent final answer, preserving calculations/evidence,
    detecting contradictions/failures, and verifying against the original query.
    """
    completed = [t for t in subtasks if t.status == "completed"]
    failed = [t for t in subtasks if t.status == "failed"]
    skipped = [t for t in subtasks if t.status == "skipped"]
    limitations: List[str] = []

    for ft in failed:
        limitations.append(f"Task {ft.task_id} ({ft.title}) failed: {ft.error or 'execution error'}")
    for st in skipped:
        limitations.append(f"Task {st.task_id} ({st.title}) was skipped due to upstream failure or cancellation.")
    for ct in completed:
        if ct.metadata.get("evidence_missing"):
            limitations.append(f"Task {ct.task_id} ({ct.title}): {ct.output_text}")

    # Direct single-task fast path: preserve exact answer without redundant synthesis LLM call
    if not plan.should_decompose and len(completed) == 1 and not failed:
        t0 = completed[0]
        summary = AggregationSummary(
            verified_facts=[t0.output_snippet] if t0.output_text else [],
            calculations=[t0.output_text] if t0.task_type == "calculation" else [],
            limitations=limitations,
            verification_status="not_required",
            verification_verdict="Direct single-route execution completed cleanly.",
            aggregator_model_id=t0.configured_model_id,
        )
        return t0.output_text, summary, 0.0, 0, 0, 0.0

    if not completed:
        msg = "Unable to produce a complete aggregated answer because all subtasks failed or were cancelled."
        if limitations:
            msg += "\n\nFailures:\n- " + "\n- ".join(limitations)
        summary = AggregationSummary(
            limitations=limitations,
            verification_status="failed",
            verification_verdict="No completed subtask outputs available for aggregation.",
        )
        return msg, summary, 0.0, 0, 0, 0.0

    subtask_bundle = "\n\n".join(
        f"### [{t.task_id}] {t.title} (type={t.task_type}, model={t.configured_model_id})\n{t.output_text}"
        for t in completed
    )
    calcs = [t.output_text for t in completed if t.task_type == "calculation"]
    facts = [t.output_snippet for t in completed if t.task_type == "retrieval" and not t.metadata.get("evidence_missing")]
    agg_passages: List[Dict[str, Any]] = []
    agg_tools: List[Dict[str, Any]] = []
    agg_rag_decision: Optional[Dict[str, Any]] = None
    for t in completed:
        if t.metadata.get("passages"):
            agg_passages.extend(t.metadata["passages"])
        if t.metadata.get("tool_outputs"):
            agg_tools.extend(t.metadata["tool_outputs"])
        if agg_rag_decision is None and t.metadata.get("rag_decision"):
            agg_rag_decision = t.metadata["rag_decision"]

    extra_cost = 0.0
    extra_tin = 0
    extra_tout = 0
    extra_lat = 0.0
    agg_model_id: Optional[str] = None

    if mode == "mock":
        sections = [f"**Synthesized Answer for:** {plan.query}\n"]
        for t in completed:
            sections.append(f"**{t.task_id} — {t.title}** ({t.display_name}):\n{t.output_text}")
        if limitations:
            sections.append("**Limitations & Missing Tasks:**\n- " + "\n- ".join(limitations))
        agg_answer = "\n\n".join(sections)
        agg_model_id = "mock-medium"
        ver_status = "PASS"
        ver_verdict = "Simulated aggregation verification passed."
    else:
        agg_tier = "large" if (plan.predicted_complexity >= 0.65 or plan.predicted_risk >= 0.55) else "medium"
        agg_prompt = (
            "You are NeuroRoute's Result Aggregation Engine.\n"
            "Synthesize the verified subtask outputs below into ONE coherent, well-structured final response "
            "that directly answers the user's original query.\n"
            "Requirements:\n"
            "- Clearly distinguish verified facts, calculations, interpretations, and recommendations.\n"
            "- Preserve exact numbers and calculations from tool/analysis subtasks.\n"
            "- Do NOT invent missing company names, financial figures, or facts for any failed, skipped, or evidence-missing tasks; disclose what is missing explicitly.\n\n"
            f"Original Query: {plan.query}\n\n"
            f"Completed Subtask Outputs:\n{subtask_bundle}\n\n"
            + (f"Failed/Skipped Limitations:\n- " + "\n- ".join(limitations) if limitations else "")
        )
        res = await call_llm_tier(
            tier=agg_tier,
            query=agg_prompt,
            passages=agg_passages,
            tool_outputs=agg_tools,
            mode="real",
            provider=provider,
            max_tokens=1500,
            simulate_delay=False,
            rag_decision=agg_rag_decision,
            risk_score=plan.predicted_risk,
        )
        extra_lat += float(res.get("latency_ms", 0.0))
        extra_tin += int(res.get("tokens_in", 0))
        extra_tout += int(res.get("tokens_out", 0))
        extra_cost += float(res.get("cost_usd", 0.0))
        agg_model_id = str(res.get("configured_model_id") or res.get("model_name") or "")
        if res.get("error"):
            agg_answer = (
                f"Aggregation model call failed ({res['error']}). Partial subtask outputs:\n\n{subtask_bundle}"
            )
            ver_status = "UNAVAILABLE"
            ver_verdict = str(res["error"])
        else:
            agg_answer = str(res.get("answer") or "")
            # Run verification against original query for decomposed/high-risk outputs
            ver_res = await call_verifier_llm(
                query=plan.query,
                candidate_answer=agg_answer,
                passages=agg_passages,
                tool_outputs=agg_tools,
                mode="real",
                provider=provider,
                simulate_delay=False,
                rag_decision=agg_rag_decision,
                risk_score=plan.predicted_risk,
            )
            extra_lat += float(ver_res.get("latency_ms", 0.0))
            extra_tin += int(ver_res.get("tokens_in", 0))
            extra_tout += int(ver_res.get("tokens_out", 0))
            extra_cost += float(ver_res.get("cost_usd", 0.0))
            if ver_res.get("error"):
                ver_status = "UNAVAILABLE"
                ver_verdict = str(ver_res["error"])
            else:
                ver_status = str(ver_res.get("verdict_status") or "PASS")
                ver_verdict = str(ver_res.get("verdict") or "")

    summary = AggregationSummary(
        verified_facts=facts,
        calculations=calcs,
        interpretations=[t.output_snippet for t in completed if t.task_type in ("analysis", "reasoning")],
        recommendations=[t.output_snippet for t in completed if t.task_type == "synthesis"],
        contradictions_detected=[],
        limitations=limitations,
        verification_status=ver_status,
        verification_verdict=ver_verdict,
        aggregator_model_id=agg_model_id,
    )
    return agg_answer, summary, extra_lat, extra_tin, extra_tout, extra_cost


async def run_decomposition_execution(
    req: DecomposeExecuteRequest,
    settings: RuntimeSettings,
    event_cb: Optional[EventCallback] = None,
    persist: bool = True,
) -> DecompositionExecutionRecord:
    """Execute a decomposition plan with real parallel/sequential DAG scheduling and adaptive re-decomposition."""
    t_start = time.perf_counter()
    execution_id = req.client_execution_id or f"dec-{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()
    provider = req.provider or settings.provider
    resolved_mode = resolve_execution_mode(req.mode or settings.mode, provider)
    max_lat = req.max_total_latency_ms or settings.max_total_latency_ms
    max_cost = req.max_total_cost_usd or settings.max_total_cost_usd

    cancel_ev = asyncio.Event()
    CANCEL_EVENTS[execution_id] = cancel_ev

    async def emit(ev_type: str, payload: Dict[str, Any]) -> None:
        if event_cb is not None:
            await asyncio.wait_for(event_cb(ev_type, {"execution_id": execution_id, **payload}), timeout=15.0)

    uploaded_docs = list_uploaded_documents(session_id=req.session_id) if req.session_id else []
    has_active_docs = len(uploaded_docs) > 0

    try:
        if req.plan_override is not None:
            plan = req.plan_override
        else:
            plan = await create_decomposition_plan(
                query=req.query,
                settings=settings,
                session_id=req.session_id,
                mode_override=req.mode,
                provider_override=req.provider,
                max_tasks=req.max_tasks,
                max_depth=req.max_depth,
            )
    except Exception as exc:
        err_msg = str(exc)
        empty_plan = DecompositionPlan(
            plan_id=f"plan-err-{uuid.uuid4().hex[:8]}",
            query=req.query,
            session_id=req.session_id,
            main_objective=req.query,
            should_decompose=False,
            decision_reason=f"Planning failed: {err_msg}",
            execution_strategy="direct",
            predicted_complexity=0.0,
            predicted_risk=0.0,
            ml_tier_hint="easy",
            validated=False,
            validation_errors=[err_msg],
        )
        rec = DecompositionExecutionRecord(
            execution_id=execution_id,
            plan=empty_plan,
            graph=build_decomposition_graph(empty_plan, []),
            subtasks=[],
            aggregated_answer=f"[Planning Error] {err_msg}",
            mode=resolved_mode,
            provider=provider,
            status="failed",
            error=err_msg,
            created_at=created_at,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        ACTIVE_DECOMPOSITIONS[execution_id] = rec
        if persist:
            save_decomposition_run(rec.model_dump())
        await emit("error", {"message": err_msg, "record": rec.model_dump()})
        await emit("final_result", {"record": rec.model_dump()})
        CANCEL_EVENTS.pop(execution_id, None)
        return rec

    subtasks: List[SubtaskSpec] = [t.model_copy(deep=True) for t in plan.subtasks]
    task_map: Dict[str, SubtaskSpec] = {t.task_id: t for t in subtasks}
    total_cost = float(plan.planning_cost_usd)
    total_tin = int(plan.planning_tokens_in)
    total_tout = int(plan.planning_tokens_out)
    total_lat = float(plan.planning_latency_ms)

    rec = DecompositionExecutionRecord(
        execution_id=execution_id,
        plan=plan,
        graph=build_decomposition_graph(plan, subtasks),
        subtasks=subtasks,
        total_latency_ms=total_lat,
        total_cost_usd=total_cost,
        total_tokens_in=total_tin,
        total_tokens_out=total_tout,
        mode=resolved_mode,
        provider=provider,
        status="running",
        created_at=created_at,
    )
    ACTIVE_DECOMPOSITIONS[execution_id] = rec
    await emit("plan_ready", {"plan": plan.model_dump(), "graph": rec.graph.model_dump()})

    sem = asyncio.Semaphore(4)

    while True:
        if cancel_ev.is_set():
            for t in subtasks:
                if t.status in ("pending", "running"):
                    t.status = "cancelled"
            break

        # Mark tasks whose upstream dependency failed/skipped/cancelled as skipped
        progressed_skip = False
        for t in subtasks:
            if t.status != "pending":
                continue
            bad_dep = next(
                (
                    d for d in t.depends_on
                    if task_map.get(d) and task_map[d].status in ("failed", "skipped", "cancelled")
                ),
                None,
            )
            if bad_dep is not None:
                t.status = "skipped"
                t.error = f"Skipped because upstream dependency '{bad_dep}' did not complete."
                progressed_skip = True
                await emit("task_failed", {"task": t.model_dump(), "graph": build_decomposition_graph(plan, subtasks).model_dump()})

        ready = [
            t for t in subtasks
            if t.status == "pending"
            and all(
                task_map.get(d) and task_map[d].status in ("completed", "redecomposed")
                for d in t.depends_on
            )
        ]

        if not ready:
            if progressed_skip:
                continue
            break

        # Check Adaptive Re-Decomposition on ready tasks before launching
        redecomposed_any = False
        existing_ids = {t.task_id for t in subtasks}
        existing_descs = {re.sub(r"\s+", " ", t.description.lower()) for t in subtasks}
        for rt in list(ready):
            do_split, split_reason = _should_adaptively_redecompose(
                task=rt,
                plan=plan,
                all_tasks=subtasks,
                allow_adaptive=req.allow_adaptive_redecomposition,
                total_cost=total_cost,
                total_latency_ms=total_lat,
                max_cost=max_cost,
                max_latency_ms=max_lat,
            )
            if do_split:
                children, s_cost, s_tin, s_tout = await _generate_child_subtasks(
                    parent=rt,
                    plan=plan,
                    existing_ids=existing_ids,
                    existing_descs=existing_descs,
                    remaining_slots=max(0, plan.max_tasks - len(subtasks)),
                    mode=resolved_mode,
                    provider=provider,
                    has_active_docs=has_active_docs,
                )
                total_cost = round(total_cost + s_cost, 8)
                total_tin += s_tin
                total_tout += s_tout
                if children:
                    rt.status = "redecomposed"
                    rt.redecomposed_reason = split_reason
                    rt.child_task_ids = [c.task_id for c in children]
                    subtasks.extend(children)
                    for c in children:
                        task_map[c.task_id] = c
                    # Rewire downstream tasks that depended on parent to depend on children
                    for other in subtasks:
                        if rt.task_id in other.depends_on and other.task_id not in rt.child_task_ids:
                            other.depends_on = [d for d in other.depends_on if d != rt.task_id] + list(rt.child_task_ids)
                    rec.graph = build_decomposition_graph(plan, subtasks)
                    await emit("task_redecomposed", {"parent": rt.model_dump(), "children": [c.model_dump() for c in children], "graph": rec.graph.model_dump()})
                    redecomposed_any = True

        if redecomposed_any:
            continue

        # Execute all ready independent tasks concurrently!
        async def _run_one(st: SubtaskSpec) -> SubtaskSpec:
            async with sem:
                if cancel_ev.is_set():
                    st.status = "cancelled"
                    return st
                st.status = "running"
                rec.graph = build_decomposition_graph(plan, subtasks)
                await emit("task_started", {"task": st.model_dump(), "graph": rec.graph.model_dump()})
                done_st = await _execute_single_subtask(
                    task=st,
                    task_map=task_map,
                    plan=plan,
                    mode=resolved_mode,
                    provider=provider,
                    session_id=req.session_id,
                    active_doc_id=req.active_doc_id,
                    use_document_rag=req.use_document_rag,
                    uploaded_docs=uploaded_docs,
                )
                return done_st

        wave_results = await asyncio.gather(*[_run_one(rt) for rt in ready])
        for done_st in wave_results:
            total_cost = round(total_cost + done_st.cost_usd, 8)
            total_tin += done_st.tokens_in
            total_tout += done_st.tokens_out
            total_lat = round(total_lat + done_st.latency_ms, 2)
            rec.graph = build_decomposition_graph(plan, subtasks)
            ev_name = "task_completed" if done_st.status == "completed" else "task_failed"
            await emit(ev_name, {"task": done_st.model_dump(), "graph": rec.graph.model_dump()})

        if total_cost >= max_cost or (time.perf_counter() - t_start) * 1000.0 >= max_lat * 2.5:
            for t in subtasks:
                if t.status == "pending":
                    t.status = "skipped"
                    t.error = "Skipped due to cost/latency safeguard budget."
            break

    # Result Aggregation & Verification
    if not cancel_ev.is_set():
        await emit("aggregation_started", {"graph": build_decomposition_graph(plan, subtasks).model_dump()})
        agg_ans, agg_sum, agg_lat, agg_tin, agg_tout, agg_cost = await _aggregate_and_verify(
            plan=plan, subtasks=subtasks, mode=resolved_mode, provider=provider
        )
        total_cost = round(total_cost + agg_cost, 8)
        total_tin += agg_tin
        total_tout += agg_tout
        total_lat = round((time.perf_counter() - t_start) * 1000.0, 2)
    else:
        agg_ans = "Execution cancelled by user before completion."
        agg_sum = AggregationSummary(
            limitations=["Execution cancelled by user."],
            verification_status="cancelled",
        )
        total_lat = round((time.perf_counter() - t_start) * 1000.0, 2)

    completed_cnt = sum(1 for t in subtasks if t.status == "completed")
    failed_cnt = sum(1 for t in subtasks if t.status == "failed")
    skipped_cnt = sum(1 for t in subtasks if t.status == "skipped")
    redecomp_cnt = sum(1 for t in subtasks if t.status == "redecomposed")

    if cancel_ev.is_set():
        final_status = "cancelled"
    elif completed_cnt > 0 and (failed_cnt > 0 or skipped_cnt > 0):
        final_status = "partial"
    elif completed_cnt == 0 and failed_cnt > 0:
        final_status = "failed"
    else:
        final_status = "completed"

    rec.subtasks = subtasks
    rec.graph = build_decomposition_graph(plan, subtasks)
    rec.aggregated_answer = agg_ans
    rec.aggregation_summary = agg_sum
    rec.completed_count = completed_cnt
    rec.failed_count = failed_cnt
    rec.skipped_count = skipped_cnt
    rec.redecomposed_count = redecomp_cnt
    rec.total_latency_ms = total_lat
    rec.total_cost_usd = total_cost
    rec.total_tokens_in = total_tin
    rec.total_tokens_out = total_tout
    rec.status = final_status  # type: ignore[assignment]
    rec.completed_at = datetime.now(timezone.utc).isoformat()

    ACTIVE_DECOMPOSITIONS[execution_id] = rec
    if persist:
        save_decomposition_run(rec.model_dump())

    await emit("final_result", {"record": rec.model_dump()})
    CANCEL_EVENTS.pop(execution_id, None)
    return rec
