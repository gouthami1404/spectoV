"""Subtask-level ML routing & utility optimization reusing NeuroRoute's existing ML estimator and utility optimizer."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from backend.config import get_model_display_name, get_model_names
from backend.decomposition.schemas import SubtaskSpec
from backend.estimator.v2_ml import estimate_complexity
from backend.graph.generator import TIER_LABELS, evaluate_candidate_pathways
from backend.nodes.tools import try_math_extraction, try_unit_conversion
from backend.storage.db import get_tier_telemetry_stats


def _has_evaluable_math(text: str) -> bool:
    if try_math_extraction(text) is not None or try_unit_conversion(text) is not None:
        return True
    # Detect percentage/growth or numeric arithmetic phrasing
    return bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:[\+\-\*\/\^]|times|multiplied|divided)\s*\d+", text.lower()))


def assign_subtask_route(
    subtask: SubtaskSpec,
    provider: str = "gemini",
    mode: str = "real",
    has_active_docs: bool = False,
    tier_stats: Optional[Dict[int, Dict[str, float]]] = None,
) -> SubtaskSpec:
    """
    Independently evaluate a subtask with NeuroRoute's existing ML estimator and utility optimizer.
    """
    query_for_ml = subtask.description.strip() or subtask.title.strip()
    profile = estimate_complexity(query_for_ml)
    stats = tier_stats if tier_stats is not None else get_tier_telemetry_stats()

    tier_num, include_verifier, _utilities, evaluations = evaluate_candidate_pathways(
        profile=profile,
        tier_stats=stats,
        provider=provider,
        mode=mode,
    )

    all_models = get_model_names().get(provider, get_model_names()["gemini"])
    tier_map = {1: "small", 2: "medium", 3: "large"}
    sel_cand = next((c for c in evaluations if c.selected), None)

    subtask.complexity = profile.complexity
    subtask.risk = profile.risk
    subtask.ml_tier_hint = profile.tier_hint
    subtask.ml_confidence = profile.ml_confidence
    subtask.retrieval_prob = profile.retrieval_prob
    subtask.tool_prob = profile.tool_prob
    subtask.needs_retrieval = profile.needs_retrieval or (has_active_docs and subtask.task_type == "retrieval")
    subtask.needs_tool = profile.needs_tool
    subtask.candidate_evaluations = evaluations

    # Assign specialized non-LLM or verification pathway when task_type & signals warrant it
    if subtask.task_type == "calculation" and (_has_evaluable_math(query_for_ml) or profile.needs_tool):
        subtask.assigned_pathway = "tool"
        subtask.assigned_tier_label = "AST Calculator & Unit Tool"
        subtask.configured_model_id = "ast-calculator-unit-tool"
        subtask.display_name = "Calculator & Unit Tool (AST)"
        subtask.selection_reason = (
            f"Assigned deterministic AST tool: task_type='calculation', P(tool)={profile.tool_prob:.2f}, "
            f"ML complexity={profile.complexity:.2f} (zero LLM cost)."
        )
        return subtask

    if subtask.task_type == "retrieval" and (has_active_docs or profile.needs_retrieval):
        subtask.assigned_pathway = "retrieval"
        subtask.assigned_tier_label = "FAISS Semantic Retrieval"
        subtask.configured_model_id = "faiss-all-minilm-l6-v2"
        subtask.display_name = "FAISS + all-MiniLM-L6-v2 RAG"
        subtask.selection_reason = (
            f"Assigned FAISS retrieval: task_type='retrieval', P(retrieval)={profile.retrieval_prob:.2f}, "
            f"active_docs={has_active_docs}."
        )
        return subtask

    if subtask.task_type == "verification":
        ver_id = "mock-verifier" if mode == "mock" else all_models.get("verifier", "gemini-3.5-flash-lite")
        subtask.assigned_pathway = "verifier"
        subtask.assigned_tier_label = "Verification Audit"
        subtask.configured_model_id = ver_id
        subtask.display_name = get_model_display_name(ver_id, tier="verifier")
        subtask.selection_reason = (
            f"Assigned independent Verifier ({ver_id}) to audit prior task claims & evidence "
            f"(risk={profile.risk:.2f}, complexity={profile.complexity:.2f})."
        )
        return subtask

    # Standard LLM model tier chosen by NeuroRoute's existing utility optimizer
    pathway_key = tier_map.get(tier_num, "small")
    cfg_id = f"mock-{pathway_key}" if mode == "mock" else all_models.get(pathway_key, "gemini-2.5-flash")
    subtask.assigned_pathway = pathway_key  # type: ignore[assignment]
    subtask.assigned_tier_label = TIER_LABELS.get(tier_num, "Tier 1 (Small Model)")
    if tier_num == 3 and not include_verifier:
        subtask.assigned_tier_label = "Tier 3 (Large Model)"
    subtask.configured_model_id = cfg_id
    subtask.display_name = get_model_display_name(cfg_id, tier=pathway_key)
    subtask.selection_reason = (
        sel_cand.reason
        if sel_cand
        else f"Utility optimizer selected {subtask.assigned_tier_label} (complexity={profile.complexity:.2f}, risk={profile.risk:.2f})."
    )
    subtask.metadata["include_verifier"] = bool(include_verifier)
    return subtask


def route_all_subtasks(
    subtasks: List[SubtaskSpec],
    provider: str = "gemini",
    mode: str = "real",
    has_active_docs: bool = False,
) -> List[SubtaskSpec]:
    stats = get_tier_telemetry_stats()
    return [
        assign_subtask_route(
            st,
            provider=provider,
            mode=mode,
            has_active_docs=has_active_docs,
            tier_stats=stats,
        )
        for st in subtasks
    ]
