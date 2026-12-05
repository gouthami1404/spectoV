"""Intelligent Query Decomposition Planner, DAG Validator, and Graph Builder."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx

from backend.config import RuntimeSettings, get_model_names, resolve_execution_mode
from backend.decomposition.router import route_all_subtasks
from backend.decomposition.schemas import (
    DecompositionGraph,
    DecompositionGraphEdge,
    DecompositionGraphNode,
    DecompositionPlan,
    ExecutionStrategy,
    SubtaskSpec,
    TaskType,
)
from backend.estimator.v2_ml import estimate_complexity
from backend.nodes.llm_providers import call_llm_tier
from backend.storage.db import list_uploaded_documents

_VALID_TASK_TYPES = {"retrieval", "calculation", "analysis", "reasoning", "verification", "synthesis", "general"}


def _should_decompose_query(query: str, complexity: float, risk: float, tier_hint: str, features: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Determine whether a query requires multi-route decomposition or direct single-route execution.
    Uses ML predictions + structural/clause complexity (never a naive length-only rule).
    """
    ling = features.get("linguistic_features") or {}
    clause_density = float(ling.get("subtask_clause_density", 0.0))
    q_low = query.lower().strip()

    # Count distinct action verbs/objectives (e.g. "analyse ... calculate ... identify ... recommend")
    action_verbs = re.findall(
        r"\b(?:analy[sz]e|calculate|compute|compare|contrast|identify|recommend|explain|design|"
        r"evaluate|summarize|extract|verify|estimate|list|propose|assess)\b",
        q_low,
    )
    distinct_actions = len(dict.fromkeys(action_verbs))
    has_multi_clauses = clause_density >= 0.20 or q_low.count(",") >= 1 or " and " in q_low

    # Simple single-intent queries (e.g., "What is NLP?", "Calculate 25 * 48") -> Direct Execution
    if tier_hint == "easy" and complexity < 0.36 and distinct_actions <= 1 and clause_density < 0.25:
        return (
            False,
            f"Direct execution selected: ML ensemble predicted '{tier_hint}' (complexity={complexity:.2f}, risk={risk:.2f}) "
            f"with a single cohesive objective (clause_density={clause_density:.2f}), so decomposing into subtasks would add unnecessary latency and cost.",
        )

    if complexity < 0.28 and distinct_actions <= 1 and not has_multi_clauses:
        return (
            False,
            f"Direct execution selected: low predicted complexity ({complexity:.2f}) and single-step intent do not justify multi-route decomposition.",
        )

    # Complex, multi-part, or high-risk multi-aspect queries -> Decomposed Execution
    if distinct_actions >= 2 or (complexity >= 0.42 and has_multi_clauses) or complexity >= 0.60:
        return (
            True,
            f"Decomposition enabled: ML complexity={complexity:.2f} ('{tier_hint}'), risk={risk:.2f}, "
            f"{distinct_actions} distinct analytical action(s), clause_density={clause_density:.2f} indicate multiple separable subtasks.",
        )

    if tier_hint in ("moderate", "hard", "high-risk") and (has_multi_clauses or risk >= 0.50):
        return (
            True,
            f"Decomposition enabled: '{tier_hint}' query (complexity={complexity:.2f}, risk={risk:.2f}) benefits from breaking into focused verification/reasoning subtasks.",
        )

    return (
        False,
        f"Direct execution selected: query is solvable in a single coherent pass (complexity={complexity:.2f}, risk={risk:.2f}).",
    )


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _build_mock_subtasks(query: str, max_tasks: int, has_active_docs: bool) -> Tuple[str, List[Dict[str, Any]]]:
    """Deterministic structured decomposition used ONLY when mode=='mock'."""
    parts = [p.strip(" .?") for p in re.split(r"[,;]|\band\b|\bthen\b", query, flags=re.IGNORECASE) if p.strip(" .?")]
    if len(parts) < 2:
        parts = [
            f"Gather core facts and context for: {query.strip()}",
            f"Analyze key mechanisms and trade-offs for: {query.strip()}",
            f"Formulate structured conclusions and recommendations for: {query.strip()}",
        ]
    parts = parts[: max(2, min(max_tasks, len(parts)))]
    subtasks: List[Dict[str, Any]] = []
    prev_retrieval_or_data_id: Optional[str] = None
    for idx, part in enumerate(parts, start=1):
        tid = f"T{idx}"
        low = part.lower()
        if any(w in low for w in ("calculate", "rate", "growth", "sum", "percentage", "ratio", "total")) and any(c.isdigit() for c in query):
            ttype = "calculation"
            deps = [prev_retrieval_or_data_id] if prev_retrieval_or_data_id else []
        elif any(w in low for w in ("obtain", "retrieve", "data", "figure", "document", "extract", "find")) and (has_active_docs or idx == 1):
            ttype = "retrieval"
            deps = []
            prev_retrieval_or_data_id = tid
        elif any(w in low for w in ("recommend", "strategy", "strategies", "propose", "suggest", "report", "combine")):
            ttype = "synthesis"
            deps = [f"T{j}" for j in range(1, idx)]
        elif any(w in low for w in ("verify", "audit", "validate", "check")):
            ttype = "verification"
            deps = [f"T{idx - 1}"] if idx > 1 else []
        else:
            ttype = "analysis"
            deps = [prev_retrieval_or_data_id] if (prev_retrieval_or_data_id and idx > 1) else []

        subtasks.append(
            {
                "task_id": tid,
                "title": part[:52] + ("..." if len(part) > 52 else ""),
                "description": part,
                "task_type": ttype,
                "depends_on": deps,
                "required_information": "Uploaded document / domain knowledge" if ttype == "retrieval" else "Query context and prior task outputs",
                "expected_output": f"Structured output addressing: {part}",
                "generation_reason": f"Extracted distinct objective #{idx} from multi-part query.",
                "dependency_reason": f"Depends on {', '.join(deps)} for prerequisite inputs." if deps else "Independent task; eligible for parallel execution.",
            }
        )
    return f"Address all objectives of: {query.strip()}", subtasks


def validate_and_normalize_subtasks(
    raw_subtasks: List[Dict[str, Any]],
    max_tasks: int = 8,
    strict_reject_invalid: bool = False,
) -> Tuple[List[SubtaskSpec], List[Dict[str, str]], List[List[str]], ExecutionStrategy, List[str]]:
    """
    Validate unique IDs, deduplicate tasks, verify/resolve dependencies, detect cycles with NetworkX,
    and compute parallel execution waves.
    """
    errors: List[str] = []
    if not raw_subtasks:
        raise ValueError("Decomposition plan produced zero subtasks.")

    seen_ids: set[str] = set()
    seen_desc: set[str] = set()
    normalized: List[SubtaskSpec] = []
    id_remap: Dict[str, str] = {}

    for idx, item in enumerate(raw_subtasks[:max_tasks], start=1):
        raw_id = str(item.get("task_id") or f"T{idx}").strip()
        tid = raw_id if raw_id not in seen_ids else f"T{idx}_{len(seen_ids) + 1}"
        desc = str(item.get("description") or item.get("title") or "").strip()
        if not desc:
            errors.append(f"Skipped empty subtask '{tid}'.")
            continue
        norm_desc = re.sub(r"\s+", " ", desc.lower())
        if norm_desc in seen_desc:
            errors.append(f"Removed duplicate subtask '{tid}': {desc[:60]}")
            if normalized:
                id_remap[raw_id] = normalized[-1].task_id
            continue
        seen_ids.add(tid)
        seen_desc.add(norm_desc)
        id_remap[raw_id] = tid

        raw_type = str(item.get("task_type") or "general").lower().strip()
        ttype: TaskType = raw_type if raw_type in _VALID_TASK_TYPES else "general"  # type: ignore[assignment]
        title = str(item.get("title") or desc[:52]).strip()
        deps = [str(d).strip() for d in (item.get("depends_on") or []) if str(d).strip()]

        normalized.append(
            SubtaskSpec(
                task_id=tid,
                depth=int(item.get("depth", 0)),
                parent_task_id=item.get("parent_task_id"),
                title=title,
                description=desc,
                task_type=ttype,
                depends_on=deps,
                required_information=str(item.get("required_information") or ""),
                expected_output=str(item.get("expected_output") or ""),
                generation_reason=str(item.get("generation_reason") or "Generated from query decomposition."),
                dependency_reason=str(item.get("dependency_reason") or ""),
            )
        )

    if not normalized:
        raise ValueError("All generated subtasks were empty or invalid.")

    valid_ids = {t.task_id for t in normalized}
    dag = nx.DiGraph()
    for t in normalized:
        dag.add_node(t.task_id)

    for t in normalized:
        clean_deps: List[str] = []
        for dep in t.depends_on:
            mapped = id_remap.get(dep, dep)
            if mapped == t.task_id:
                errors.append(f"Removed self-dependency on '{t.task_id}'.")
                continue
            if mapped not in valid_ids:
                msg = f"Missing dependency '{dep}' referenced by '{t.task_id}'."
                if strict_reject_invalid:
                    raise ValueError(msg)
                errors.append(msg)
                continue
            if mapped not in clean_deps:
                clean_deps.append(mapped)
                dag.add_edge(mapped, t.task_id)
        t.depends_on = clean_deps
        if not t.dependency_reason:
            t.dependency_reason = (
                f"Waits for {', '.join(clean_deps)} before execution."
                if clean_deps
                else "No upstream dependencies; eligible for immediate parallel execution."
            )

    if not nx.is_directed_acyclic_graph(dag):
        if strict_reject_invalid:
            raise ValueError("Dependency cycle detected in decomposition plan.")
        # Break cycles cleanly on back-edges
        while not nx.is_directed_acyclic_graph(dag):
            cycle = nx.find_cycle(dag, orientation="original")
            u, v, _ = cycle[-1]
            dag.remove_edge(u, v)
            for t in normalized:
                if t.task_id == v and u in t.depends_on:
                    t.depends_on.remove(u)
            errors.append(f"Removed cyclic dependency {u} -> {v}.")

    waves: List[List[str]] = [list(gen) for gen in nx.topological_generations(dag)]
    parallel_ids = {tid for wave in waves if len(wave) > 1 for tid in wave}
    for t in normalized:
        t.can_run_parallel = t.task_id in parallel_ids or (len(t.depends_on) == 0 and len(normalized) > 1)

    edges_out = [{"source": u, "target": v} for u, v in dag.edges()]

    if len(normalized) == 1:
        strategy: ExecutionStrategy = "direct"
    elif len(waves) == 1:
        strategy = "parallel_dag"
    elif all(len(w) == 1 for w in waves):
        strategy = "sequential_dag"
    else:
        strategy = "hybrid_dag"

    return normalized, edges_out, waves, strategy, errors


def build_decomposition_graph(plan: DecompositionPlan, subtasks: Optional[List[SubtaskSpec]] = None) -> DecompositionGraph:
    """Build a visual DAG representing Query -> Decomposition -> Subtasks -> Aggregation -> Final Answer."""
    tasks = subtasks if subtasks is not None else plan.subtasks
    nodes: List[DecompositionGraphNode] = [
        DecompositionGraphNode(
            id="origin_query",
            node_type="origin",
            label="Original Query",
            status="completed",
            reason=plan.query,
        ),
        DecompositionGraphNode(
            id="decomp_decision",
            node_type="decision",
            label="Decomposer" if plan.should_decompose else "Direct Router",
            status="completed",
            model_id=plan.planner_model_id,
            latency_ms=plan.planning_latency_ms,
            cost_usd=plan.planning_cost_usd,
            reason=plan.decision_reason,
        ),
    ]
    edges: List[DecompositionGraphEdge] = [
        DecompositionGraphEdge(
            id="e-origin-decision",
            source="origin_query",
            target="decomp_decision",
            edge_type="flow",
        )
    ]

    task_map = {t.task_id: t for t in tasks}
    for t in tasks:
        nodes.append(
            DecompositionGraphNode(
                id=t.task_id,
                node_type=t.task_type,
                label=t.title,
                status=t.status,
                task_id=t.task_id,
                parent_task_id=t.parent_task_id,
                assigned_pathway=t.assigned_pathway,
                model_id=t.configured_model_id or None,
                latency_ms=t.latency_ms,
                cost_usd=t.cost_usd,
                depth=t.depth,
                is_parallel=t.can_run_parallel,
                is_redecomposed=(t.status == "redecomposed"),
                reason=t.selection_reason or t.generation_reason,
            )
        )
        if t.parent_task_id and t.parent_task_id in task_map:
            edges.append(
                DecompositionGraphEdge(
                    id=f"e-redec-{t.parent_task_id}-{t.task_id}",
                    source=t.parent_task_id,
                    target=t.task_id,
                    edge_type="redecompose",
                    label="split",
                )
            )
        if not t.depends_on and not t.parent_task_id:
            edges.append(
                DecompositionGraphEdge(
                    id=f"e-dec-{t.task_id}",
                    source="decomp_decision",
                    target=t.task_id,
                    edge_type="parallel" if t.can_run_parallel else "flow",
                )
            )
        for dep in t.depends_on:
            if dep in task_map:
                edges.append(
                    DecompositionGraphEdge(
                        id=f"e-dep-{dep}-{t.task_id}",
                        source=dep,
                        target=t.task_id,
                        edge_type="dependency",
                    )
                )

    all_deps = {dep for t in tasks for dep in t.depends_on}
    leaf_tasks = [t for t in tasks if t.task_id not in all_deps and t.status != "redecomposed"]
    if not leaf_tasks:
        leaf_tasks = [t for t in tasks if t.status != "redecomposed"] or tasks

    agg_done = all(t.status in ("completed", "failed", "skipped", "cancelled", "redecomposed") for t in tasks) and any(
        t.status == "completed" for t in tasks
    )
    nodes.append(
        DecompositionGraphNode(
            id="result_aggregation",
            node_type="aggregation",
            label="Result Aggregation",
            status="completed" if agg_done else "pending",
            reason="Combines subtask outputs, preserves calculations/evidence, detects contradictions, and verifies final answer.",
        )
    )
    for lt in leaf_tasks:
        edges.append(
            DecompositionGraphEdge(
                id=f"e-agg-{lt.task_id}",
                source=lt.task_id,
                target="result_aggregation",
                edge_type="aggregate",
            )
        )

    nodes.append(
        DecompositionGraphNode(
            id="final_answer",
            node_type="output",
            label="Final Answer",
            status="completed" if agg_done else "pending",
            reason="Delivers the verified, coherent final answer.",
        )
    )
    edges.append(
        DecompositionGraphEdge(
            id="e-agg-final",
            source="result_aggregation",
            target="final_answer",
            edge_type="flow",
        )
    )

    return DecompositionGraph(nodes=nodes, edges=edges)


async def create_decomposition_plan(
    query: str,
    settings: RuntimeSettings,
    session_id: Optional[str] = None,
    mode_override: Optional[str] = None,
    provider_override: Optional[str] = None,
    max_tasks: int = 8,
    max_depth: int = 2,
) -> DecompositionPlan:
    """
    Analyze query with ML estimator, decide Direct vs Decomposed execution,
    generate structured subtasks via LLM (REAL) or deterministic parser (MOCK),
    validate DAG, and route every subtask independently.
    """
    t0 = time.perf_counter()
    plan_id = f"plan-{uuid.uuid4().hex[:10]}"
    provider = provider_override or settings.provider
    req_mode = mode_override or settings.mode
    resolved_mode = resolve_execution_mode(req_mode, provider)

    uploaded_docs = list_uploaded_documents(session_id=session_id) if session_id else []
    has_active_docs = len(uploaded_docs) > 0

    profile = estimate_complexity(query)
    should_decompose, decision_reason = _should_decompose_query(
        query=query,
        complexity=profile.complexity,
        risk=profile.risk,
        tier_hint=profile.tier_hint,
        features=profile.features,
    )

    planner_model_id: Optional[str] = None
    plan_cost = 0.0
    plan_tin = 0
    plan_tout = 0

    if not should_decompose:
        raw_tasks = [
            {
                "task_id": "T1",
                "title": query.strip()[:52] + ("..." if len(query.strip()) > 52 else ""),
                "description": query.strip(),
                "task_type": "calculation" if profile.needs_tool else ("retrieval" if (has_active_docs or profile.needs_retrieval) else "general"),
                "depends_on": [],
                "required_information": "Uploaded document" if has_active_docs else "Query prompt",
                "expected_output": "Direct concise answer addressing the query.",
                "generation_reason": "Single direct task; decomposition not required.",
                "dependency_reason": "No dependencies.",
            }
        ]
        main_objective = query.strip()
    else:
        if resolved_mode == "mock":
            main_objective, raw_tasks = _build_mock_subtasks(query, max_tasks=max_tasks, has_active_docs=has_active_docs)
            planner_model_id = "mock-planner"
        else:
            doc_hint = ""
            if uploaded_docs:
                doc_names = ", ".join(str(d.get("filename") or d.get("doc_id") or "document") for d in uploaded_docs[:5])
                doc_hint = f"Active uploaded documents in session ({len(uploaded_docs)}): {doc_names}.\n"
            planner_prompt = (
                "You are NeuroRoute's Query Decomposition Planner.\n"
                "Decompose the user's complex query into 2 to "
                f"{min(max_tasks, 7)} concrete, non-overlapping subtasks.\n"
                "Rules:\n"
                "- Return STRICT JSON ONLY matching:\n"
                '  {"main_objective": "...", "subtasks": [{"task_id": "T1", "title": "short 3-6 word title", '
                '"description": "clear standalone instruction", '
                '"task_type": "retrieval|calculation|analysis|reasoning|verification|synthesis|general", '
                '"depends_on": ["T1"], "required_information": "...", "expected_output": "...", '
                '"generation_reason": "...", "dependency_reason": "..."}]}\n'
                "- Tasks that do not need another task's output MUST have depends_on: [] so they run in parallel.\n"
                "- Tasks that calculate math/growth/metrics from numbers should use task_type='calculation'.\n"
                "- Tasks that fetch/extract from documents or knowledge base should use task_type='retrieval'.\n"
                "- Keep descriptions self-contained. If the user's query omits specific company names or numeric inputs, "
                "do NOT invent them; instruct the subtask to identify missing inputs and show the required methodology/formula.\n"
                f"{doc_hint}"
                f"User Query: {query.strip()}"
            )
            parsed = None
            last_err: Optional[str] = None
            for attempt in range(2):
                prompt_to_send = planner_prompt if attempt == 0 else (
                    planner_prompt + "\n\nIMPORTANT: Your previous response was not valid JSON. Return ONLY a valid JSON object with 'main_objective' and non-empty 'subtasks' array."
                )
                res = await call_llm_tier(
                    tier="medium",
                    query=prompt_to_send,
                    passages=[],
                    tool_outputs=[],
                    mode="real",
                    provider=provider,
                    max_tokens=1500,
                    simulate_delay=False,
                    risk_score=profile.risk,
                )
                plan_cost += float(res.get("cost_usd", 0.0))
                plan_tin += int(res.get("tokens_in", 0))
                plan_tout += int(res.get("tokens_out", 0))
                planner_model_id = str(res.get("configured_model_id") or res.get("model_name") or "")
                if res.get("error"):
                    raise RuntimeError(f"Decomposition planner failed: {res['error']}")

                parsed = _extract_json_block(str(res.get("answer") or ""))
                if parsed and isinstance(parsed.get("subtasks"), list) and len(parsed["subtasks"]) > 0:
                    break
                last_err = "Decomposition planner returned invalid or empty JSON task list."

            if not parsed or not isinstance(parsed.get("subtasks"), list) or len(parsed["subtasks"]) == 0:
                raise RuntimeError(last_err or "Decomposition planner returned invalid or empty JSON task list.")
            main_objective = str(parsed.get("main_objective") or query.strip())
            raw_tasks = parsed["subtasks"]

    subtasks, dep_edges, waves, strategy, val_errors = validate_and_normalize_subtasks(
        raw_tasks, max_tasks=max_tasks, strict_reject_invalid=False
    )
    subtasks = route_all_subtasks(
        subtasks,
        provider=provider,
        mode=resolved_mode,
        has_active_docs=has_active_docs,
    )

    plan_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return DecompositionPlan(
        plan_id=plan_id,
        query=query.strip(),
        session_id=session_id,
        main_objective=main_objective,
        should_decompose=should_decompose,
        decision_reason=decision_reason,
        execution_strategy=strategy,
        predicted_complexity=profile.complexity,
        predicted_risk=profile.risk,
        ml_tier_hint=profile.tier_hint,
        ml_confidence=profile.ml_confidence,
        subtasks=subtasks,
        dependency_edges=dep_edges,
        parallel_groups=waves,
        max_depth=max_depth,
        max_tasks=max_tasks,
        validated=True,
        validation_errors=val_errors,
        planning_latency_ms=plan_ms,
        planning_cost_usd=plan_cost,
        planning_tokens_in=plan_tin,
        planning_tokens_out=plan_tout,
        planner_model_id=planner_model_id,
    )
