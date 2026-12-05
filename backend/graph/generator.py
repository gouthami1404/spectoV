"""ML & Utility-Driven Dynamic DAG Graph Generator using NetworkX."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx

logger = logging.getLogger("neuroroute.graph")

from backend.config import NODE_PRICING, RuntimeSettings, get_model_display_name, get_model_names
from backend.schemas import (
    CandidateModelEvaluation,
    ComplexityProfile,
    ExecutionGraph,
    GraphEdgeSpec,
    GraphNodeSpec,
)

TIER_LABELS = {
    1: "Tier 1 (Small Model)",
    2: "Tier 2 (RAG + Medium Model)",
    3: "Tier 3 (Large Reasoning + Verifier)",
}

# Expected quality matrix Q[candidate_key][ml_class] calibrated per tier capability
_CAPABILITY_QUALITY: Dict[str, Dict[str, float]] = {
    "tier_1_small": {"easy": 0.97, "moderate": 0.68, "hard": 0.30, "high-risk": 0.15},
    "tier_2_medium": {"easy": 0.94, "moderate": 0.93, "hard": 0.64, "high-risk": 0.48},
    "tier_3_large": {"easy": 0.95, "moderate": 0.94, "hard": 0.94, "high-risk": 0.74},
    "tier_3_verified": {"easy": 0.96, "moderate": 0.95, "hard": 0.95, "high-risk": 0.98},
}

_CANDIDATE_PRIOR_LATENCY_MS = {
    "tier_1_small": 420.0,
    "tier_2_medium": 1150.0,
    "tier_3_large": 2250.0,
    "tier_3_verified": 2950.0,
}

_CANDIDATE_PRIOR_COST_USD = {
    "tier_1_small": 0.00008,
    "tier_2_medium": 0.00060,
    "tier_3_large": 0.00220,
    "tier_3_verified": 0.00265,
}


def evaluate_candidate_pathways(
    profile: ComplexityProfile,
    tier_stats: Optional[Dict[int, Dict[str, float]]] = None,
    provider: str = "gemini",
    mode: str = "real",
) -> Tuple[int, bool, Dict[str, float], List[CandidateModelEvaluation]]:
    """
    Evaluate every primary candidate pathway using ML predictions, pricing, and history.
    Returns (selected_tier, include_verifier, utility_scores, candidate_evaluations).
    """
    probs = profile.features.get("class_probabilities") or {}
    p_easy = float(probs.get("easy", 0.25))
    p_mod = float(probs.get("moderate", 0.25))
    p_hard = float(probs.get("hard", 0.25))
    p_risk = float(probs.get("high-risk", 0.25))

    tier_stats = tier_stats or {}
    epistemic_uncertainty = max(0.0, 1.0 - profile.ml_confidence)

    all_models = get_model_names().get(provider, get_model_names()["gemini"])
    cand_defs = [
        ("tier_1_small", 1, False, "small", "SMALL"),
        ("tier_2_medium", 2, False, "medium", "MEDIUM"),
        ("tier_3_large", 3, False, "large", "LARGE"),
        ("tier_3_verified", 3, True, "large", "LARGE+VERIFIER"),
    ]

    raw_rows: List[Dict[str, Any]] = []
    utilities: Dict[str, float] = {}
    for cand, tier_num, has_ver, model_key, tier_badge in cand_defs:
        q_map = _CAPABILITY_QUALITY[cand]
        expected_quality = (
            p_easy * q_map["easy"]
            + p_mod * q_map["moderate"]
            + p_hard * q_map["hard"]
            + p_risk * q_map["high-risk"]
        )

        hist = tier_stats.get(tier_num)
        if hist and hist.get("count", 0) >= 3:
            obs_success = float(hist.get("success_rate", 1.0))
            expected_quality *= (0.95 + 0.05 * obs_success)

        prior_lat = _CANDIDATE_PRIOR_LATENCY_MS[cand]
        prior_cost = _CANDIDATE_PRIOR_COST_USD[cand]
        if hist and hist.get("count", 0) >= 3:
            obs_lat = float(hist.get("avg_latency_ms") or prior_lat)
            obs_cost = float(hist.get("avg_cost_usd") or prior_cost)
            if has_ver:
                # Verifier adds sequential verification latency & token cost on top of Large model
                obs_lat += 550.0
                obs_cost += 0.00045
            # Bound noisy multi-attempt DB averages relative to single-pass candidate prior
            bounded_lat = min(obs_lat, prior_lat * 1.8)
            bounded_cost = min(obs_cost, prior_cost * 1.8)
            est_lat = 0.75 * prior_lat + 0.25 * bounded_lat
            est_cost = 0.75 * prior_cost + 0.25 * bounded_cost
        else:
            est_lat = prior_lat
            est_cost = prior_cost

        lat_penalty = 0.14 * min(2.2, est_lat / 2500.0)
        cost_penalty = 0.18 * min(2.2, est_cost / 0.0022)

        risk_penalty = 0.0
        excess_risk = max(0.0, profile.risk - 0.18)
        risk_scale = min(1.0, max(0.0, (profile.risk - 0.15) / 0.35))
        if not has_ver and excess_risk > 0.0:
            unverified_weight = {1: 0.65, 2: 0.35, 3: 0.22}[tier_num]
            risk_penalty = unverified_weight * (excess_risk + 0.25 * risk_scale * epistemic_uncertainty)

        utility = round(expected_quality - lat_penalty - cost_penalty - risk_penalty, 4)
        utilities[cand] = utility

        model_id = f"mock-{model_key}" if mode == "mock" else all_models.get(model_key, "gemini-2.5-flash")
        disp = get_model_display_name(model_id, tier=model_key)
        if has_ver:
            ver_id = "mock-verifier" if mode == "mock" else all_models.get("verifier", "gemini-3.1-flash-lite")
            disp = f"{disp} + {get_model_display_name(ver_id, tier='verifier')}"

        raw_rows.append(
            {
                "cand": cand,
                "tier_num": tier_num,
                "has_ver": has_ver,
                "model_key": model_key,
                "tier_badge": tier_badge,
                "model_id": model_id,
                "display_name": disp,
                "utility": utility,
                "expected_quality": round(expected_quality, 3),
                "cost_penalty": round(cost_penalty, 3),
                "latency_penalty": round(lat_penalty, 3),
                "risk_penalty": round(risk_penalty, 3),
                "est_lat": round(est_lat, 0),
                "price_in": NODE_PRICING[model_key].input_per_1k_usd,
            }
        )

    best_cand = max(utilities, key=lambda k: utilities[k])
    best_utility = utilities[best_cand]

    evaluations: List[CandidateModelEvaluation] = []
    for row in raw_rows:
        is_sel = row["cand"] == best_cand
        if is_sel:
            if row["tier_num"] == 1:
                reason = (
                    f"Selected (utility {row['utility']:.3f}): ML predicted '{profile.tier_hint}' "
                    f"(complexity={profile.complexity:.2f}, P(easy)={p_easy:.2f}). "
                    f"{row['display_name']} provides sufficient expected quality ({row['expected_quality']:.2f}) "
                    f"with minimal latency/cost penalties (-{row['latency_penalty'] + row['cost_penalty']:.3f})."
                )
            elif row["tier_num"] == 2:
                reason = (
                    f"Selected (utility {row['utility']:.3f}): ML predicted '{profile.tier_hint}' "
                    f"(complexity={profile.complexity:.2f}, P(moderate)={p_mod:.2f}, P(retrieval)={profile.retrieval_prob:.2f}). "
                    f"{row['display_name']} balances stronger capability ({row['expected_quality']:.2f}) with moderate resource usage."
                )
            elif row["has_ver"]:
                ver_id = "mock-verifier" if mode == "mock" else all_models.get("verifier", "gemini-3.1-flash-lite")
                reason = (
                    f"Selected (utility {row['utility']:.3f}): ML predicted '{profile.tier_hint}' "
                    f"(complexity={profile.complexity:.2f}, risk={profile.risk:.2f}). "
                    f"Combines {get_model_display_name(row['model_id'], tier='large')} with independent Verifier ({ver_id}) "
                    f"for highest expected quality ({row['expected_quality']:.2f}) and zero unverified-risk penalty."
                )
            else:
                reason = (
                    f"Selected (utility {row['utility']:.3f}): ML predicted '{profile.tier_hint}' "
                    f"(complexity={profile.complexity:.2f}, risk={profile.risk:.2f}). "
                    f"{row['display_name']} maximizes reasoning quality ({row['expected_quality']:.2f}) without unneeded verification overhead."
                )
        else:
            gap = best_utility - row["utility"]
            if row["risk_penalty"] >= 0.12:
                reason = (
                    f"Not selected (utility {row['utility']:.3f}, -{gap:.3f} vs winner): "
                    f"incurred unverified risk/uncertainty penalty (-{row['risk_penalty']:.3f}) at ML risk={profile.risk:.2f} "
                    f"and lower expected quality ({row['expected_quality']:.2f})."
                )
            elif row["tier_num"] > next(r["tier_num"] for r in raw_rows if r["cand"] == best_cand):
                reason = (
                    f"Not selected (utility {row['utility']:.3f}, -{gap:.3f} vs winner): "
                    f"additional capacity & latency/cost penalty (-{row['latency_penalty'] + row['cost_penalty']:.3f}) "
                    f"were unnecessary at predicted complexity={profile.complexity:.2f} and risk={profile.risk:.2f}."
                )
            elif row["expected_quality"] >= next(r["expected_quality"] for r in raw_rows if r["cand"] == best_cand) - 0.01:
                reason = (
                    f"Not selected (utility {row['utility']:.3f}, -{gap:.3f} vs winner): "
                    f"net utility trailed slightly due to observed latency/cost telemetry."
                )
            else:
                reason = (
                    f"Not selected (utility {row['utility']:.3f}, -{gap:.3f} vs winner): "
                    f"expected quality ({row['expected_quality']:.2f}) was insufficient for '{profile.tier_hint}' "
                    f"(complexity={profile.complexity:.2f}, P(moderate)={p_mod:.2f}, P(hard)={p_hard:.2f})."
                )

        evaluations.append(
            CandidateModelEvaluation(
                candidate_key=row["cand"],
                model_id=row["model_id"],
                display_name=row["display_name"],
                tier=row["tier_badge"],
                evaluated=True,
                selected=is_sel,
                utility_score=row["utility"],
                expected_quality=row["expected_quality"],
                cost_penalty=row["cost_penalty"],
                latency_penalty=row["latency_penalty"],
                risk_penalty=row["risk_penalty"],
                reason=reason,
            )
        )

    mapping = {
        "tier_1_small": (1, False),
        "tier_2_medium": (2, False),
        "tier_3_large": (3, False),
        "tier_3_verified": (3, True),
    }
    tier, include_verifier = mapping[best_cand]
    return tier, include_verifier, utilities, evaluations



def select_optimal_pathway(
    profile: ComplexityProfile,
    tier_stats: Optional[Dict[int, Dict[str, float]]] = None,
) -> Tuple[int, bool, Dict[str, float]]:
    """Backward-compatible wrapper returning (selected_tier, include_verifier, utility_scores)."""
    tier, include_verifier, utilities, _ = evaluate_candidate_pathways(profile, tier_stats=tier_stats)
    return tier, include_verifier, utilities


def determine_initial_tier(
    profile: ComplexityProfile,
    tier_stats: Optional[Dict[int, Dict[str, float]]] = None,
) -> int:
    """Backward-compatible wrapper returning utility-optimal tier."""
    tier, _, _ = select_optimal_pathway(profile, tier_stats=tier_stats)
    return tier


def build_execution_dag(
    profile: ComplexityProfile,
    tier: int,
    settings: RuntimeSettings,
    attempt: int = 1,
    include_verifier_override: Optional[bool] = None,
    is_escalation: bool = False,
    utility_scores: Optional[Dict[str, float]] = None,
    graph_id: Optional[str] = None,
    execution_id: Optional[str] = None,
    query_id: Optional[str] = None,
    session_id: Optional[str] = None,
    query: str = "",
    resolved_mode: str = "real",
    uploaded_docs: Optional[List[Dict[str, Any]]] = None,
    rag_decision: Optional[Dict[str, Any]] = None,
    evaluated_candidates: Optional[List[CandidateModelEvaluation]] = None,
) -> Tuple[nx.DiGraph, ExecutionGraph]:
    """Construct a NetworkX DiGraph dynamically from ML predictions and utility optimization."""
    dag = nx.DiGraph()
    eff_graph_id = graph_id or f"graph-{uuid.uuid4().hex[:10]}-a{attempt}"
    eff_exec_id = execution_id or eff_graph_id
    eff_query_id = query_id or eff_exec_id
    prov_models = get_model_names().get(settings.provider, get_model_names()["gemini"])

    def _model_id_for(node_key: str) -> Optional[str]:
        if node_key == "tool":
            return "ast-calculator-unit-tool"
        if node_key == "retrieval":
            return "faiss-all-minilm-l6-v2"
        if node_key == "correction":
            return "mock-correction" if resolved_mode == "mock" else prov_models.get("large")
        if node_key in ("small", "medium", "large", "verifier"):
            return f"mock-{node_key}" if resolved_mode == "mock" else prov_models.get(node_key)
        if node_key in ("vision", "audio"):
            return f"mock-{node_key}" if resolved_mode == "mock" else prov_models.get("multimodal")
        return None

    global_budget = {
        "max_total_latency_ms": settings.max_total_latency_ms,
        "max_total_cost_usd": settings.max_total_cost_usd,
        "max_escalation_rounds": settings.max_escalation_rounds,
    }

    include_vision = profile.needs_vision
    include_audio = profile.needs_audio
    include_tool = profile.needs_tool
    if rag_decision is not None:
        include_retrieval = bool(rag_decision.get("activate_rag", False))
    else:
        include_retrieval = profile.needs_retrieval or is_escalation or (tier >= 2 and profile.retrieval_prob >= 0.35)

    if include_verifier_override is not None:
        include_verifier = include_verifier_override
    else:
        include_verifier = (tier == 3) and (is_escalation or profile.risk >= 0.45 or profile.ml_confidence < 0.65)

    active_model_type = {1: "small", 2: "medium", 3: "large"}[tier]

    def _budget(node_type: str) -> Dict[str, Any]:
        p = NODE_PRICING[node_type]
        return {
            "max_tokens": p.default_max_tokens,
            "timeout_ms": p.default_timeout_ms,
            "price_in_1k_usd": p.input_per_1k_usd,
            "price_out_1k_usd": p.output_per_1k_usd,
        }
    u_str = f" (utility={max(utility_scores.values()):.3f})" if utility_scores else ""
    top_driver = (
        profile.feature_influences[0].feature if profile.feature_influences else "semantic_embedding_projection"
    )
    cand_diag = [c.model_dump() for c in evaluated_candidates] if evaluated_candidates else []
    sel_cand = next((c for c in (evaluated_candidates or []) if c.selected), None)
    routing_diag: Dict[str, Any] = {
        "ml_predicted_tier": profile.tier_hint,
        "tier_probabilities": dict(profile.features.get("class_probabilities") or {}),
        "predicted_complexity": round(float(profile.complexity), 3),
        "predicted_risk": round(float(profile.risk), 3),
        "candidate_utilities": cand_diag,
        "utility_scores": utility_scores or {},
        "final_selected_tier": TIER_LABELS[tier],
        "configured_model_id": _model_id_for(active_model_type),
        "confirmed_api_model_id": None,
        "actual_model_id": _model_id_for(active_model_type),
        "optimal_tier_explanation": sel_cand.reason if sel_cand else f"Selected {TIER_LABELS[tier]} (utility optimizer).",
    }

    op_mode = (rag_decision or {}).get("operating_mode", "GENERAL_ML_ROUTING")
    is_doc_mode = op_mode in ("STRICT_DOCUMENT_GROUNDED", "EXTERNAL_FALLBACK")

    def _model_node_spec(m_type: str, doc_strict: bool = False) -> GraphNodeSpec:
        if doc_strict:
            m_reason = f"Selected {m_type.title()} Gemini tier after Document Evidence Validation passed (strictly grounded in retrieved passages)."
        else:
            m_reason = {
                "small": f"Selected Small tier by utility optimization{u_str}: complexity={profile.complexity:.2f}, risk={profile.risk:.2f}.",
                "medium": f"Selected Medium tier by utility optimization{u_str}: balanced capacity with retrieval/evidence support.",
                "large": (
                    "Escalated to Large reasoning tier after confidence gate failed."
                    if is_escalation
                    else f"Selected Large tier by utility optimization{u_str}: complexity={profile.complexity:.2f}, risk={profile.risk:.2f}."
                ),
            }[m_type]
        return GraphNodeSpec(
            id=m_type,
            node_type=m_type,
            label=f"{m_type.title()} Model",
            category="model",
            status="pending",
            included=True,
            reason=m_reason,
            model_id=_model_id_for(m_type),
            compute_budget=_budget(m_type),
            attempt=attempt,
            metadata={"routing_diagnostics": routing_diag},
        )

    exec_sequence: List[GraphNodeSpec] = [
        GraphNodeSpec(
            id="input",
            node_type="input",
            label="User Query",
            category="system",
            status="completed",
            included=True,
            reason=f"Received {profile.modality} input ({op_mode}).",
            compute_budget={},
            attempt=attempt,
        )
    ]

    if is_doc_mode:
        rd = rag_decision or {}
        timing = rd.get("timing_breakdown") or {}
        ev_ok = bool(rd.get("evidence_sufficient", False))
        active_files = rd.get("active_filenames") or [str(d.get("filename", "")) for d in (uploaded_docs or []) if d.get("filename")]
        needs_extraction_node = bool(uploaded_docs or include_vision or include_audio)
        if needs_extraction_node:
            ext_methods = ", ".join(
                dict.fromkeys(str(d.get("extraction_method", "indexed")) for d in (uploaded_docs or []))
            ) or "indexed"
            exec_sequence.append(
                GraphNodeSpec(
                    id="doc_extraction",
                    node_type="doc_extraction",
                    label="Document Extraction",
                    category="preprocess",
                    status="completed",
                    included=True,
                    reason=f"Verified extracted & chunked text for {', '.join(active_files[:2]) or 'document'} ({ext_methods}).",
                    compute_budget={},
                    attempt=attempt,
                    metadata={"filenames": active_files, "extraction_method": ext_methods},
                )
            )
        exec_sequence.append(
            GraphNodeSpec(
                id="embedding",
                node_type="embedding",
                label="Embedding",
                category="preprocess",
                status="completed",
                included=True,
                reason="Encoded query vector using local all-MiniLM-L6-v2 embedder for document semantic search.",
                model_id="all-minilm-l6-v2",
                compute_budget={},
                attempt=attempt,
                metrics={"latency_ms": float(timing.get("embedding_ms", 0.0)), "cost_usd": 0.0, "tokens_in": 0, "tokens_out": 0},
            )
        )
        exec_sequence.append(
            GraphNodeSpec(
                id="retrieval",
                node_type="retrieval",
                label="FAISS Retrieval",
                category="retrieval",
                status="pending" if ev_ok else "completed",
                included=True,
                reason=f"Filtered FAISS search strictly over session document(s): {', '.join(active_files[:3]) or 'active doc'}.",
                model_id=_model_id_for("retrieval"),
                compute_budget=_budget("retrieval"),
                attempt=attempt,
                metadata={
                    "rag_mode": "uploaded_doc",
                    "uploaded_files": active_files,
                    "active_doc_ids": rd.get("active_doc_ids", []),
                    "rag_state": rd.get("state"),
                    "rag_status": rd.get("rag_status"),
                },
            )
        )
        exec_sequence.append(
            GraphNodeSpec(
                id="evidence_validation",
                node_type="evidence_validation",
                label="Evidence Validation",
                category="control",
                status="completed" if ev_ok else "failed",
                included=True,
                reason=(
                    f"Hard Evidence Gate PASSED (max_sim={rd.get('max_relevance', 0.0):.2f} >= thresh={rd.get('doc_relevance_threshold', 0.25):.2f})."
                    if ev_ok
                    else f"Hard Evidence Gate FAILED (NO_RELEVANT_EVIDENCE: max_sim={rd.get('max_relevance', 0.0):.2f} < thresh={rd.get('doc_relevance_threshold', 0.25):.2f})."
                ),
                compute_budget={"threshold": rd.get("doc_relevance_threshold", 0.25)},
                attempt=attempt,
                metrics={"latency_ms": float(timing.get("validation_ms", 0.0)), "cost_usd": 0.0},
            )
        )
        if not ev_ok and op_mode == "STRICT_DOCUMENT_GROUNDED":
            exec_sequence.append(
                GraphNodeSpec(
                    id="external_escalation",
                    node_type="external_escalation",
                    label="Escalation / Awaiting",
                    category="control",
                    status="completed",
                    included=True,
                    reason="No relevant document evidence found; blocked general LLM call and escalated to external fallback consent gate.",
                    compute_budget={},
                    attempt=attempt,
                )
            )
            exec_sequence.append(
                GraphNodeSpec(
                    id="output",
                    node_type="output",
                    label="Final Output",
                    category="system",
                    status="pending",
                    included=True,
                    reason="Delivers explicit evidence-missing result without fabricating document support.",
                    compute_budget={},
                    attempt=attempt,
                )
            )
        elif not ev_ok and op_mode == "EXTERNAL_FALLBACK":
            exec_sequence.append(
                GraphNodeSpec(
                    id="external_escalation",
                    node_type="external_escalation",
                    label="External Escalation",
                    category="control",
                    status="completed",
                    included=True,
                    reason="User approved external fallback; escalating from failed Document Evidence Gate to ML-driven general Gemini pathway.",
                    compute_budget={},
                    attempt=attempt,
                )
            )
            exec_sequence.append(
                GraphNodeSpec(
                    id="estimator",
                    node_type="estimator",
                    label="ML Complexity Estimator",
                    category="control",
                    status="completed",
                    included=True,
                    reason=f"Predicted '{profile.tier_hint}' ({profile.ml_confidence*100:.0f}% ML conf, complexity={profile.complexity:.2f}, risk={profile.risk:.2f}).",
                    compute_budget={"estimator": profile.estimator_used},
                    attempt=attempt,
                    metadata={"routing_diagnostics": routing_diag},
                )
            )
            if include_tool:
                exec_sequence.append(
                    GraphNodeSpec(
                        id="tool",
                        node_type="tool",
                        label="Calculator / Unit Tool",
                        category="tool",
                        status="pending",
                        included=True,
                        reason=f"ML tool classifier predicted P(tool)={profile.tool_prob:.2f} -> deterministic AST evaluation.",
                        model_id=_model_id_for("tool"),
                        compute_budget=_budget("tool"),
                        attempt=attempt,
                    )
                )
            exec_sequence.append(_model_node_spec(active_model_type, doc_strict=False))
            if include_verifier:
                exec_sequence.append(
                    GraphNodeSpec(
                        id="verifier",
                        node_type="verifier",
                        label="Verifier Model",
                        category="verifier",
                        status="pending",
                        included=True,
                        reason=f"Verifier included for high-risk/complex external query (risk={profile.risk:.2f}).",
                        model_id=_model_id_for("verifier"),
                        compute_budget=_budget("verifier"),
                        attempt=attempt,
                    )
                )
            exec_sequence.append(
                GraphNodeSpec(
                    id="confidence",
                    node_type="confidence",
                    label="Confidence Check",
                    category="control",
                    status="pending",
                    included=True,
                    reason=f"Evaluates external general-knowledge answer confidence vs gate {settings.confidence_threshold:.2f}.",
                    compute_budget={"threshold": settings.confidence_threshold},
                    attempt=attempt,
                )
            )
            exec_sequence.append(
                GraphNodeSpec(
                    id="output",
                    node_type="output",
                    label="Final Output",
                    category="system",
                    status="pending",
                    included=True,
                    reason="Delivers external AI answer explicitly labeled as not found in uploaded document.",
                    compute_budget={},
                    attempt=attempt,
                )
            )
        else:
            # STRICT_DOCUMENT_GROUNDED Case A: Relevant evidence found -> Selected Gemini Model -> Confidence Check -> Output
            exec_sequence.append(_model_node_spec(active_model_type, doc_strict=True))
            if include_verifier:
                exec_sequence.append(
                    GraphNodeSpec(
                        id="verifier",
                        node_type="verifier",
                        label="Verifier Model",
                        category="verifier",
                        status="pending",
                        included=True,
                        reason=f"Verifier audits strict document grounding and factual/safety compliance (risk={profile.risk:.2f}).",
                        model_id=_model_id_for("verifier"),
                        compute_budget=_budget("verifier"),
                        attempt=attempt,
                    )
                )
            exec_sequence.append(
                GraphNodeSpec(
                    id="confidence",
                    node_type="confidence",
                    label="Confidence Check",
                    category="control",
                    status="pending",
                    included=True,
                    reason=f"Evaluates document grounding support & answer validity vs gate {settings.confidence_threshold:.2f}.",
                    compute_budget={"threshold": settings.confidence_threshold},
                    attempt=attempt,
                )
            )
            exec_sequence.append(
                GraphNodeSpec(
                    id="output",
                    node_type="output",
                    label="Final Output",
                    category="system",
                    status="pending",
                    included=True,
                    reason="Delivers strictly document-grounded answer with source/page citations.",
                    compute_budget={},
                    attempt=attempt,
                )
            )
    else:
        # MODE A: Standard ML-driven Adaptive Routing DAG
        exec_sequence.append(
            GraphNodeSpec(
                id="estimator",
                node_type="estimator",
                label="ML Complexity Estimator",
                category="control",
                status="completed",
                included=True,
                reason=(
                    f"Predicted '{profile.tier_hint}' ({profile.ml_confidence*100:.0f}% ML conf, "
                    f"complexity={profile.complexity:.2f}, risk={profile.risk:.2f}; top driver: {top_driver})."
                ),
                compute_budget={"estimator": profile.estimator_used},
                attempt=attempt,
                metadata={"routing_diagnostics": routing_diag},
            )
        )
        if include_vision:
            exec_sequence.append(
                GraphNodeSpec(
                    id="vision",
                    node_type="vision",
                    label="Vision Preprocessor",
                    category="preprocess",
                    status="pending",
                    included=True,
                    reason="Image payload attached; extracting visual context before inference.",
                    model_id=_model_id_for("vision"),
                    compute_budget=_budget("vision"),
                    attempt=attempt,
                )
            )
        if include_audio:
            exec_sequence.append(
                GraphNodeSpec(
                    id="audio",
                    node_type="audio",
                    label="Audio Preprocessor",
                    category="preprocess",
                    status="pending",
                    included=True,
                    reason="Audio payload attached; transcribing speech context before inference.",
                    model_id=_model_id_for("audio"),
                    compute_budget=_budget("audio"),
                    attempt=attempt,
                )
            )
        if include_tool:
            exec_sequence.append(
                GraphNodeSpec(
                    id="tool",
                    node_type="tool",
                    label="Calculator / Unit Tool",
                    category="tool",
                    status="pending",
                    included=True,
                    reason=f"ML tool classifier predicted P(tool)={profile.tool_prob:.2f} -> deterministic AST evaluation.",
                    model_id=_model_id_for("tool"),
                    compute_budget=_budget("tool"),
                    attempt=attempt,
                )
            )
        if include_retrieval:
            rag_mode = (rag_decision or {}).get("rag_mode", "kb")
            ret_reason = (rag_decision or {}).get("reason") or (
                f"ML retrieval classifier predicted P(retrieval)={profile.retrieval_prob:.2f} -> grounding via curated KB FAISS RAG."
                if profile.needs_retrieval
                else f"Added curated KB FAISS RAG grounding for Tier {tier} verification."
            )
            exec_sequence.append(
                GraphNodeSpec(
                    id="retrieval",
                    node_type="retrieval",
                    label="RAG Retrieval (FAISS)",
                    category="retrieval",
                    status="pending",
                    included=True,
                    reason=ret_reason,
                    model_id=_model_id_for("retrieval"),
                    compute_budget=_budget("retrieval"),
                    attempt=attempt,
                    metadata={"rag_mode": rag_mode, "rag_state": (rag_decision or {}).get("state", "kb")},
                )
            )

        exec_sequence.append(_model_node_spec(active_model_type, doc_strict=False))

        if include_verifier:
            exec_sequence.append(
                GraphNodeSpec(
                    id="verifier",
                    node_type="verifier",
                    label="Verifier Model",
                    category="verifier",
                    status="pending",
                    included=True,
                    reason=(
                        f"Included after confidence-gate escalation (ML risk={profile.risk:.2f})."
                        if is_escalation
                        else f"Verifier included in original selected pathway (ML risk={profile.risk:.2f}, ML conf={profile.ml_confidence:.2f}; not an escalation)."
                    ),
                    model_id=_model_id_for("verifier"),
                    compute_budget=_budget("verifier"),
                    attempt=attempt,
                )
            )

        exec_sequence.append(
            GraphNodeSpec(
                id="confidence",
                node_type="confidence",
                label="Confidence Check",
                category="control",
                status="pending",
                included=True,
                reason=f"Evaluates evidence support, consistency, and verifier agreement vs gate {settings.confidence_threshold:.2f}.",
                compute_budget={"threshold": settings.confidence_threshold},
                attempt=attempt,
            )
        )
        exec_sequence.append(
            GraphNodeSpec(
                id="output",
                node_type="output",
                label="Final Output",
                category="system",
                status="pending",
                included=True,
                reason="Delivers verified output and measured telemetry once confidence or budget stops execution.",
                compute_budget={},
                attempt=attempt,
            )
        )

    for spec in exec_sequence:
        dag.add_node(spec.id, spec=spec)
    edges: List[GraphEdgeSpec] = []
    for i in range(len(exec_sequence) - 1):
        src = exec_sequence[i].id
        dst = exec_sequence[i + 1].id
        dag.add_edge(src, dst)
        esc_edge = bool(
            (is_escalation and dst in ("retrieval", "medium", "large", "verifier"))
            or src == "external_escalation"
            or dst == "external_escalation"
        )
        edges.append(
            GraphEdgeSpec(
                id=f"e-{src}-{dst}",
                source=src,
                target=dst,
                active=True,
                is_escalation=esc_edge,
                label="escalate" if ((is_escalation and src == "estimator") or dst == "external_escalation") else "",
            )
        )

    active_ids = {s.id for s in exec_sequence}
    ret_skip_reason = (
        f"Skipped: {(rag_decision or {}).get('reason')}"
        if rag_decision and (rag_decision.get("reason"))
        else f"Skipped: ML P(retrieval)={profile.retrieval_prob:.2f} did not require external lookup."
    )
    gate_blocked = is_doc_mode and not bool((rag_decision or {}).get("evidence_sufficient", False)) and op_mode == "STRICT_DOCUMENT_GROUNDED"
    optional_catalog = [
        ("tool", "Calculator / Unit Tool", "tool", f"Skipped: ML P(tool)={profile.tool_prob:.2f} < 0.50."),
        ("retrieval", "RAG Retrieval (FAISS)", "retrieval", ret_skip_reason),
        ("small", "Small Model", "model", "Skipped: blocked by hard document evidence gate (NO_RELEVANT_EVIDENCE)." if gate_blocked else "Skipped: higher-utility tier selected for complexity/risk."),
        ("medium", "Medium Model", "model", "Skipped: blocked by hard document evidence gate (NO_RELEVANT_EVIDENCE)." if gate_blocked else "Skipped: utility optimizer preferred lighter or stronger tier."),
        ("large", "Large Model", "model", "Skipped: blocked by hard document evidence gate (NO_RELEVANT_EVIDENCE)." if gate_blocked else "Skipped: utility optimizer avoided unnecessary high-cost compute."),
        ("verifier", "Verifier Model", "verifier", "Skipped: blocked by hard document evidence gate." if gate_blocked else "Skipped: expected unverified risk within tolerance."),
    ]
    all_nodes = list(exec_sequence)
    for nid, label, cat, skip_reason in optional_catalog:
        if nid not in active_ids:
            all_nodes.append(
                GraphNodeSpec(
                    id=nid,
                    node_type=nid,
                    label=label,
                    category=cat,  # type: ignore[arg-type]
                    status="skipped",
                    included=False,
                    reason=skip_reason,
                    model_id=_model_id_for(nid),
                    compute_budget=_budget(nid),
                    attempt=attempt,
                )
            )

    active_pathway_names = [s.label for s in exec_sequence if s.id not in ("input", "estimator", "confidence", "output")]
    pathway_summary = " → ".join(active_pathway_names)

    exec_graph = ExecutionGraph(
        graph_id=eff_graph_id,
        execution_id=eff_exec_id,
        query_id=eff_query_id,
        session_id=session_id,
        query=query,
        tier=tier,
        tier_label=TIER_LABELS[tier],
        nodes=all_nodes,
        edges=edges,
        global_budget=global_budget,
        pathway_summary=pathway_summary,
        utility_scores=utility_scores or {},
    )
    logger.info(
        "Graph generated: graph_id=%s execution_id=%s nodes=%d edges=%d tier=%s",
        eff_graph_id,
        eff_exec_id,
        len(all_nodes),
        len(edges),
        TIER_LABELS[tier],
    )
    return dag, exec_graph
