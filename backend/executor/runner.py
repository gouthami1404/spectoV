"""DAG Executor, Confidence Evaluation, Intelligent Escalation Loop, and Baseline Runner."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional
import networkx as nx

logger = logging.getLogger("neuroroute.executor")
rag_logger = logging.getLogger("neuroroute.rag")

from backend.confidence.scorer import evaluate_confidence
from backend.config import NODE_PRICING, RuntimeSettings, compute_node_cost, get_model_display_name, resolve_execution_mode
from backend.estimator.v2_ml import estimate_complexity
from backend.graph.generator import TIER_LABELS, build_execution_dag, evaluate_candidate_pathways
from backend.nodes.base import BaseNode, NodeContext, NodeResult
from backend.nodes.llm_providers import call_llm_tier
from backend.nodes.models import (
    AudioPreprocessNode,
    CorrectionModelNode,
    LargeModelNode,
    MediumModelNode,
    SmallModelNode,
    VerifierModelNode,
    VisionPreprocessNode,
)
from backend.nodes.rag_controller import RAGActivationController, get_rag_controller, passage_to_chunk_record
from backend.nodes.retrieval import RetrievalNode
from backend.nodes.tools import ToolNode
from backend.schemas import (
    BaselineRequest,
    BaselineResponse,
    CandidateModelEvaluation,
    ComplexityProfile,
    ConfidenceBreakdown,
    EscalationEvent,
    ExecutedModelStage,
    ExecutionGraph,
    GraphEdgeSpec,
    GraphNodeSpec,
    ModelCallRecord,
    ModelDecisionExplainability,
    NodeExecutionMetric,
    RetrievalTelemetry,
    RetrievedChunkRecord,
    RouteRequest,
    RouteResponse,
)
from backend.storage.db import get_tier_telemetry_stats, list_uploaded_documents, save_run

EventCallback = Callable[[str, Dict[str, Any]], Awaitable[None]]

NODE_REGISTRY: Dict[str, BaseNode] = {
    "vision": VisionPreprocessNode(),
    "audio": AudioPreprocessNode(),
    "tool": ToolNode(),
    "retrieval": RetrievalNode(top_k=3),
    "small": SmallModelNode(),
    "medium": MediumModelNode(),
    "large": LargeModelNode(),
    "verifier": VerifierModelNode(),
    "correction": CorrectionModelNode(),
}


def _sync_unified_retrieval(
    rag_decision: Any,
    rag_decision_dict: Dict[str, Any],
    passages: List[Dict[str, Any]],
    injected_chunk_ids: set[str],
    all_node_metrics: List[NodeExecutionMetric],
    exec_graph: Optional[ExecutionGraph] = None,
) -> RetrievalTelemetry:
    """Build ONE canonical RetrievalTelemetry object and sync its chunk counts across rag_decision and DAG metadata."""
    chunk_dicts: List[Dict[str, Any]] = []
    for p in passages:
        cid = str(p.get("chunk_id") or p.get("id") or "")
        inc = (cid in injected_chunk_ids) if injected_chunk_ids else bool(p.get("included_in_prompt", False))
        p["included_in_prompt"] = inc
        chunk_dicts.append(passage_to_chunk_record(p, included_in_prompt=inc))

    up_chunks = [c for c in chunk_dicts if c["source_type"] == "uploaded_document"]
    kb_chunks = [c for c in chunk_dicts if c["source_type"] == "knowledge_base"]
    prompt_inc_cnt = sum(1 for c in chunk_dicts if c["included_in_prompt"])
    up_prompt_cnt = sum(1 for c in up_chunks if c["included_in_prompt"])
    ret_doc_ids = sorted({str(c["doc_id"]) for c in up_chunks if c.get("doc_id")})
    pages = [
        f"{c.get('filename') or c.get('title')} p.{c.get('page_number')}"
        for c in up_chunks
        if c.get("page_number")
    ]
    scores = [round(float(c["similarity_score"]), 3) for c in chunk_dicts]

    rag_decision_dict["retrieved_chunk_count"] = len(chunk_dicts)
    rag_decision_dict["total_retrieved_count"] = len(chunk_dicts)
    rag_decision_dict["prompt_included_count"] = prompt_inc_cnt
    rag_decision_dict["uploaded_chunk_count"] = len(up_chunks)
    rag_decision_dict["kb_chunk_count"] = len(kb_chunks)
    rag_decision_dict["retrieved_doc_ids"] = ret_doc_ids
    rag_decision_dict["source_pages"] = pages
    rag_decision_dict["relevance_scores"] = scores
    rag_decision_dict["document_context_included"] = up_prompt_cnt > 0
    rag_decision_dict["chunks"] = chunk_dicts

    for m in all_node_metrics:
        if m.node_type == "retrieval":
            m.metadata["retrieved_chunk_count"] = len(chunk_dicts)
            m.metadata["total_retrieved_count"] = len(chunk_dicts)
            m.metadata["prompt_included_count"] = prompt_inc_cnt
            m.metadata["uploaded_chunk_count"] = len(up_chunks)
            m.metadata["kb_chunk_count"] = len(kb_chunks)
            m.metadata["retrieved_doc_ids"] = ret_doc_ids
            m.metadata["source_pages"] = pages
            m.metadata["relevance_scores"] = scores
            m.metadata["chunks"] = chunk_dicts
            m.metadata["passages"] = passages
    if exec_graph is not None:
        for gn in exec_graph.nodes:
            if gn.node_type == "retrieval" and gn.metrics and isinstance(gn.metrics, dict):
                meta = dict(gn.metrics.get("metadata") or {})
                meta.update(
                    {
                        "retrieved_chunk_count": len(chunk_dicts),
                        "total_retrieved_count": len(chunk_dicts),
                        "prompt_included_count": prompt_inc_cnt,
                        "uploaded_chunk_count": len(up_chunks),
                        "kb_chunk_count": len(kb_chunks),
                        "chunks": chunk_dicts,
                        "passages": passages,
                    }
                )
                gn.metrics["metadata"] = meta

    return RetrievalTelemetry(
        operating_mode=str(rag_decision_dict.get("operating_mode", getattr(rag_decision, "operating_mode", "GENERAL_ML_ROUTING"))),
        rag_status=str(rag_decision_dict.get("rag_status", getattr(rag_decision, "rag_status", "INACTIVE"))),
        uploaded_doc_rag_active=bool(rag_decision.uploaded_doc_rag_active),
        kb_rag_active=bool(rag_decision.kb_rag_active),
        activate_rag=bool(rag_decision.activate_rag),
        rag_mode=str(rag_decision.rag_mode),
        state=str(rag_decision.state),
        reason=str(rag_decision.reason),
        session_id=rag_decision.session_id,
        active_doc_count=int(rag_decision.active_doc_count),
        active_doc_ids=list(rag_decision.active_doc_ids),
        active_filenames=list(rag_decision.active_filenames),
        relevant_doc_chunks_found=bool(rag_decision.relevant_doc_chunks_found),
        relevant_kb_chunks_found=bool(rag_decision.relevant_kb_chunks_found),
        evidence_sufficient=bool(rag_decision_dict.get("evidence_sufficient", getattr(rag_decision, "evidence_sufficient", False))),
        partial_evidence=bool(rag_decision_dict.get("partial_evidence", getattr(rag_decision, "partial_evidence", False))),
        missing_query_terms=list(rag_decision_dict.get("missing_query_terms", getattr(rag_decision, "missing_query_terms", []))),
        doc_relevance_threshold=float(rag_decision_dict.get("doc_relevance_threshold", getattr(rag_decision, "doc_relevance_threshold", 0.25))),
        total_retrieved_count=len(chunk_dicts),
        prompt_included_count=prompt_inc_cnt,
        uploaded_chunk_count=len(up_chunks),
        kb_chunk_count=len(kb_chunks),
        document_context_included=(up_prompt_cnt > 0),
        strict_doc_only=bool(rag_decision.strict_doc_only),
        is_overview_query=bool(rag_decision.is_overview_query),
        max_relevance=round(max(scores, default=float(rag_decision.max_relevance)), 3),
        source_pages=pages,
        relevance_scores=scores,
        chunks=[RetrievedChunkRecord(**c) for c in chunk_dicts],
    )


def _decode_b64(raw: Optional[str]) -> Optional[bytes]:
    if not raw:
        return None
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw)
    except Exception:
        return None


def _build_why_this_path(
    profile: ComplexityProfile,
    initial_tier: int,
    final_tier: int,
    escalations: List[EscalationEvent],
    node_metrics: List[NodeExecutionMetric],
    utility_scores: Dict[str, float],
) -> str:
    top_driver = (
        f"{profile.feature_influences[0].feature} ({profile.feature_influences[0].contribution:+.2f})"
        if profile.feature_influences
        else "semantic embedding"
    )
    parts: List[str] = [
        f"ML Ensemble predicted '{profile.tier_hint}' ({profile.ml_confidence*100:.0f}% ML confidence, "
        f"complexity={profile.complexity:.2f}, risk={profile.risk:.2f}; top driver: {top_driver})"
    ]
    if utility_scores:
        best_k = max(utility_scores, key=lambda k: utility_scores[k])
        parts.append(f"Utility optimizer selected {best_k} (score={utility_scores[best_k]:.3f})")

    final_attempt = len(escalations) + 1
    chosen_labels = [m.name for m in node_metrics if m.status == "completed" and m.attempt == final_attempt]
    if chosen_labels:
        parts.append(f"executed {' → '.join(chosen_labels)}")

    if escalations:
        parts.append(
            f"after {len(escalations)} confidence escalation(s) from Tier {initial_tier} to Tier {final_tier}"
        )

    return ". ".join(parts) + "."


def _estimate_baseline_reference(
    total_tokens_in: int,
    total_tokens_out: int,
    tier_stats: Dict[int, Dict[str, float]],
) -> Dict[str, Any]:
    """
    Estimate fixed-Large pipeline cost/latency from NODE_PRICING & observed Tier 3 telemetry.
    Explicitly marked as estimated (never disguised as a measured API call).
    """
    est_in = max(140, int(total_tokens_in + 90))
    est_out = max(120, int(total_tokens_out * 1.15))
    est_cost = compute_node_cost("large", est_in, est_out)

    t3 = tier_stats.get(3)
    if t3 and t3.get("avg_latency_ms", 0) > 0:
        est_lat = float(t3["avg_latency_ms"])
    else:
        lo, hi = NODE_PRICING["large"].simulated_latency_range_ms
        est_lat = float((lo + hi) / 2.0)

    return {
        "baseline_model": "Large Model (Fixed Pipeline)",
        "baseline_estimated": True,
        "baseline_latency_ms": round(est_lat, 2),
        "baseline_cost_usd": round(est_cost, 8),
    }


async def run_neuroroute(
    req: RouteRequest,
    settings: RuntimeSettings,
    event_cb: Optional[EventCallback] = None,
    persist: bool = True,
    simulate_delay: bool = True,
) -> RouteResponse:
    """Run the complete ML-driven NeuroRoute adaptive inference pipeline."""

    t_run_start = time.perf_counter()
    run_id = uuid.uuid4().hex[:12]
    execution_id = req.client_execution_id or run_id
    created_at = datetime.now(timezone.utc).isoformat()

    async def emit(ev_type: str, payload: Dict[str, Any]) -> None:
        if event_cb is not None:
            enriched = {"execution_id": execution_id, "run_id": run_id, **payload}
            await asyncio.wait_for(event_cb(ev_type, enriched), timeout=15.0)

    req_mode = req.mode or settings.mode
    provider = req.provider or settings.provider
    resolved_mode = resolve_execution_mode(req_mode, provider)
    threshold = req.confidence_threshold if req.confidence_threshold is not None else settings.confidence_threshold
    max_lat = req.max_total_latency_ms if req.max_total_latency_ms is not None else settings.max_total_latency_ms
    max_cost = req.max_total_cost_usd if req.max_total_cost_usd is not None else settings.max_total_cost_usd
    max_esc = req.max_escalation_rounds if req.max_escalation_rounds is not None else settings.max_escalation_rounds

    eff_settings = settings.model_copy(
        update={
            "mode": req_mode,
            "provider": provider,
            "confidence_threshold": threshold,
            "max_total_latency_ms": max_lat,
            "max_total_cost_usd": max_cost,
            "max_escalation_rounds": max_esc,
        }
    )

    img_bytes = _decode_b64(req.image_base64)
    aud_bytes = _decode_b64(req.audio_base64)
    has_image = img_bytes is not None
    has_audio = aud_bytes is not None

    # 1. Trained ML Complexity & Capability Estimator
    t_ml0 = time.perf_counter()
    profile = estimate_complexity(
        req.query,
        has_image=has_image,
        has_audio=has_audio,
    )
    ml_prediction_ms = round((time.perf_counter() - t_ml0) * 1000.0, 2)
    from backend.embeddings import get_embedder
    emb_ms_acc = float(getattr(get_embedder(), "last_encode_ms", 0.0))

    # 1b. Central Operating Mode & Document Gate Assessment (MODE A vs MODE B)
    t_rag0 = time.perf_counter()
    uploaded_docs = list_uploaded_documents(session_id=req.session_id) if req.session_id else []
    rag_ctrl = get_rag_controller(NODE_REGISTRY["retrieval"].store)
    eff_doc_thresh = req.doc_relevance_threshold if req.doc_relevance_threshold is not None else settings.doc_relevance_threshold
    rag_decision = rag_ctrl.assess(
        query=req.query,
        session_id=req.session_id,
        active_doc_id=req.active_doc_id,
        use_document_rag=req.use_document_rag,
        ml_needs_retrieval=profile.needs_retrieval,
        top_k=4,
        doc_relevance_threshold=eff_doc_thresh,
    )
    rag_controller_ms = round((time.perf_counter() - t_rag0) * 1000.0, 2)
    emb_ms_acc += float(getattr(NODE_REGISTRY["retrieval"].store.embedder, "last_encode_ms", 0.0))

    # Determine operating mode & handle External Fallback after Hard Evidence Gate failure
    operating_mode = rag_decision.operating_mode
    doc_grounded_available: Optional[bool] = (
        rag_decision.document_grounded_answer_available
        if operating_mode == "STRICT_DOCUMENT_GROUNDED"
        else None
    )
    awaiting_consent = False
    external_fallback_available = False
    external_fallback_declined = False
    external_answer_used = False
    answer_source_label = "ML-Driven Adaptive Routing"
    hard_evidence_gate_stop = False
    initial_gate_escalation: Optional[EscalationEvent] = None

    if operating_mode == "STRICT_DOCUMENT_GROUNDED":
        if rag_decision.evidence_sufficient:
            profile.needs_retrieval = True
            profile.retrieval_prob = max(profile.retrieval_prob, max(0.85, rag_decision.max_relevance))
            profile.reasons.append(rag_decision.reason)
            answer_source_label = "Strictly Document-Grounded Answer (Uploaded Document)"
        else:
            # CASE B: Hard Evidence Gate Failed (NO_RELEVANT_EVIDENCE or PROCESSING_INCOMPLETE)
            external_fallback_available = rag_decision.state == "no_relevant_evidence"
            if req.allow_external_fallback is True and external_fallback_available:
                # User consented -> transition cleanly to EXTERNAL_FALLBACK without unrelated PDF chunks
                operating_mode = "EXTERNAL_FALLBACK"
                rag_decision.operating_mode = "EXTERNAL_FALLBACK"
                rag_decision.strict_doc_only = False
                rag_decision.document_context_included = False
                # Re-run KB check only for external general-knowledge fallback if ML requires KB
                kb_fallback = rag_ctrl._assess_kb_or_none(
                    query=req.query,
                    base_state="no_relevant_evidence",
                    reason="External fallback authorized after NO_RELEVANT_EVIDENCE in uploaded document.",
                    session_id=req.session_id,
                    ml_needs_retrieval=profile.needs_retrieval,
                    strict_doc_only=False,
                    top_k=3,
                    doc_relevance_threshold=eff_doc_thresh,
                )
                rag_decision.kb_rag_active = kb_fallback.kb_rag_active
                rag_decision.relevant_kb_chunks_found = kb_fallback.relevant_kb_chunks_found
                rag_decision.kb_chunk_count = kb_fallback.kb_chunk_count
                rag_decision.retrieved_chunk_count = kb_fallback.kb_chunk_count
                rag_decision.candidate_passages = kb_fallback.candidate_passages
                rag_decision.chunks = kb_fallback.chunks
                rag_decision.rag_mode = "kb" if kb_fallback.kb_rag_active else "none"
                external_answer_used = True
                answer_source_label = "External AI Answer – Not Found in Uploaded Document."
            else:
                # Hard stop BEFORE any Gemini LLM call!
                hard_evidence_gate_stop = True
                awaiting_consent = external_fallback_available and (req.allow_external_fallback is None)
                external_fallback_declined = external_fallback_available and (req.allow_external_fallback is False)
                profile.needs_retrieval = True
                answer_source_label = "No Relevant Evidence Found in Uploaded Document"
    else:
        if rag_decision.kb_rag_active:
            profile.needs_retrieval = True
            answer_source_label = "ML Adaptive Routing + Curated KB RAG"
        else:
            profile.needs_retrieval = False
            answer_source_label = "ML Adaptive Routing"

    rag_decision_dict = rag_decision.to_dict()
    await emit("estimator_done", {"profile": profile.model_dump(), "rag_decision": rag_decision_dict})

    # 2. History-aware Expected Utility Model Selection (still selects tier for CASE A or MODE A / EXTERNAL_FALLBACK)
    t_opt0 = time.perf_counter()
    tier_stats = get_tier_telemetry_stats()
    initial_tier, initial_verifier, utility_scores, evaluated_candidates = evaluate_candidate_pathways(
        profile, tier_stats=tier_stats, provider=provider, mode=resolved_mode
    )
    optimizer_ms = round((time.perf_counter() - t_opt0) * 1000.0, 2)
    if operating_mode == "STRICT_DOCUMENT_GROUNDED" and rag_decision.evidence_sufficient and initial_tier == 1:
        initial_tier = 2
        for c in evaluated_candidates:
            if c.candidate_key == "tier_1_small":
                c.selected = False
                c.reason = (
                    f"Not selected: MODE B strict document-grounded retrieval for {', '.join(rag_decision.active_filenames[:2])} "
                    f"matched relevant passages requiring Medium/Large synthesis."
                )
            elif c.candidate_key == "tier_2_medium":
                c.selected = True
                c.reason = (
                    f"Selected: MODE B strict document-grounded mode for {', '.join(rag_decision.active_filenames[:2])} "
                    f"(max_sim={rag_decision.max_relevance:.2f})."
                )
    current_tier = initial_tier
    include_verifier_flag: Optional[bool] = initial_verifier

    active_uploaded_docs = [
        d for d in uploaded_docs if d["doc_id"] in set(rag_decision.active_doc_ids)
    ] if rag_decision.active_doc_ids else []

    ctx = NodeContext(
        query=req.query,
        mode=resolved_mode,
        provider=provider,  # type: ignore[arg-type]
        image_bytes=img_bytes,
        image_mime=req.image_mime,
        audio_bytes=aud_bytes,
        audio_mime=req.audio_mime,
        media_filename=req.media_filename,
        simulate_delay=simulate_delay,
        extra={
            "session_id": req.session_id,
            "uploaded_docs": active_uploaded_docs,
            "active_doc_ids": rag_decision.active_doc_ids,
            "rag_mode": rag_decision.rag_mode,
            "is_overview_query": rag_decision.is_overview_query,
            "pre_retrieved_passages": rag_decision.candidate_passages if rag_decision.candidate_passages else None,
            "rag_decision": rag_decision_dict,
            "risk_score": profile.risk,
        },
    )

    all_node_metrics: List[NodeExecutionMetric] = []
    carried_metrics: Dict[str, NodeExecutionMetric] = {}
    escalations: List[EscalationEvent] = []
    model_calls: List[ModelCallRecord] = []
    probe_stages: List[ExecutedModelStage] = []
    injected_chunk_ids: set[str] = set()
    initial_confidence: Optional[float] = None
    correction_applied: bool = False
    correction_info: Optional[Dict[str, Any]] = None
    total_latency_ms = 0.0
    total_cost_usd = 0.0
    total_tokens_in = 0
    total_tokens_out = 0
    dag_build_ms = 0.0
    confidence_eval_ms = 0.0
    probe_api_ms = 0.0
    probe_call_count = 0
    last_graph: Optional[ExecutionGraph] = None
    last_confidence: Optional[ConfidenceBreakdown] = None
    has_error = False

    def _add_model_call(
        stage: str,
        model_tier: str,
        meta: Dict[str, Any],
        status: str,
        latency_ms: float,
        tok_in: int,
        tok_out: int,
        cost_usd: float,
        call_attempt: int,
    ) -> None:
        cfg_id = str(meta.get("configured_model_id") or meta.get("model_name") or model_tier.lower())
        conf_id = meta.get("confirmed_api_model_id")
        prov = str(meta.get("provider") or provider)
        disp = get_model_display_name(cfg_id, tier=model_tier.lower() if model_tier.lower() in ("small", "medium", "large", "verifier") else None)
        model_calls.append(
            ModelCallRecord(
                call_index=len(model_calls) + 1,
                stage=stage,
                provider=prov,
                configured_model_id=cfg_id,
                confirmed_api_model_id=str(conf_id) if conf_id else None,
                display_name=disp,
                model_tier=model_tier,
                attempt=call_attempt,
                tokens_in=tok_in,
                tokens_out=tok_out,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                status="failed" if status == "failed" else "completed",
                error=str(meta.get("error")) if meta.get("error") else None,
            )
        )

    t_dag_exec_start = time.perf_counter()
    attempt = 1

    if hard_evidence_gate_stop:
        t_db0 = time.perf_counter()
        _dag, exec_graph = build_execution_dag(
            profile=profile,
            tier=current_tier,
            settings=eff_settings,
            attempt=1,
            include_verifier_override=False,
            is_escalation=True,
            utility_scores=utility_scores,
            graph_id=f"graph-{run_id}-gate",
            execution_id=execution_id,
            query_id=run_id,
            session_id=req.session_id,
            query=req.query,
            resolved_mode=resolved_mode,
            uploaded_docs=active_uploaded_docs,
            rag_decision=rag_decision_dict,
            evaluated_candidates=evaluated_candidates,
        )
        dag_build_ms += round((time.perf_counter() - t_db0) * 1000.0, 2)
        last_graph = exec_graph
        await emit("graph_created", {"graph": exec_graph.model_dump(), "attempt": 1})

        # Emit metrics for executed Document Mode pre-gate nodes (Zero Gemini LLM calls!)
        pre_timings = rag_decision.timing_breakdown or {}
        for gn in exec_graph.nodes:
            if gn.included and gn.id in ("doc_extraction", "embedding", "retrieval", "evidence_validation", "external_escalation"):
                lat_val = (
                    float(pre_timings.get("embedding_ms", 0.0))
                    if gn.id == "embedding"
                    else float(pre_timings.get("retrieval_ms", 0.0))
                    if gn.id == "retrieval"
                    else float(pre_timings.get("validation_ms", 0.0))
                    if gn.id == "evidence_validation"
                    else 0.0
                )
                nm = NodeExecutionMetric(
                    node_id=gn.id,
                    name=gn.label,
                    node_type=gn.node_type,
                    status="failed" if gn.id == "evidence_validation" else "completed",
                    latency_ms=lat_val,
                    tokens_in=0,
                    tokens_out=0,
                    cost_usd=0.0,
                    output_snippet=gn.reason[:200],
                    reason=gn.reason,
                    attempt=1,
                    metadata=dict(gn.metadata or {}),
                )
                all_node_metrics.append(nm)
                total_latency_ms = round(total_latency_ms + lat_val, 2)
                gn.metrics = nm.model_dump()
                await emit("node_complete", {"node_id": gn.id, "metric": nm.model_dump(), "attempt": 1})

        ctx.candidate_answer = (
            "The uploaded document does not contain sufficient information to answer this question."
            if rag_decision.state == "no_relevant_evidence"
            else "The uploaded document has not finished text extraction and indexing yet; cannot generate a document-grounded answer."
        )
        esc_ev = EscalationEvent(
            round_number=1,
            from_tier=0,
            to_tier=0,
            from_label="Document Evidence Gate",
            to_label="External Fallback Declined (Document-Only)" if external_fallback_declined else "Awaiting User Consent (External Gemini Fallback)",
            confidence=float(rag_decision.max_relevance),
            threshold=float(eff_doc_thresh),
            reason=(
                f"Document RAG status={rag_decision.rag_status} (max_sim={rag_decision.max_relevance:.2f} < thresh={eff_doc_thresh:.2f}). "
                + ("User declined external fallback." if external_fallback_declined else "Blocked general LLM execution pending user consent.")
            ),
        )
        escalations.append(esc_ev)
        await emit("escalation", {"event": esc_ev.model_dump()})

        t_conf0 = time.perf_counter()
        conf = evaluate_confidence(
            query=req.query,
            answer=ctx.candidate_answer,
            tier=current_tier,
            profile=profile,
            threshold=threshold,
            weights=eff_settings.confidence_weights,
            verifier_score=None,
            retrieval_similarity=float(rag_decision.max_relevance),
            passages=[],
            tool_outputs=[],
            model_meta={"finish_reason": "EVIDENCE_GATE_STOP"},
            second_sample_answer=None,
            simulate_low_confidence=False,
            attempt=1,
            rag_decision=rag_decision_dict,
            verifier_meta={},
            verifier_attempted=False,
            model_status="evidence_missing",
        )
        confidence_eval_ms += round((time.perf_counter() - t_conf0) * 1000.0, 2)
        initial_confidence = conf.overall_score
        last_confidence = conf
        await emit("confidence_checked", {"confidence": conf.model_dump(), "attempt": 1})
    else:
        if operating_mode == "EXTERNAL_FALLBACK":
            esc_ext = EscalationEvent(
                round_number=1,
                from_tier=0,
                to_tier=current_tier,
                from_label="Document Evidence Gate (NO_RELEVANT_EVIDENCE)",
                to_label=f"{TIER_LABELS[current_tier]} (External Fallback)",
                confidence=float(rag_decision.max_relevance),
                threshold=float(eff_doc_thresh),
                reason=(
                    f"Uploaded document(s) yielded NO_RELEVANT_EVIDENCE (max_sim={rag_decision.max_relevance:.2f} < {eff_doc_thresh:.2f}); "
                    f"user consented to external general-knowledge fallback via {TIER_LABELS[current_tier]}."
                ),
            )
            escalations.append(esc_ext)
            await emit("escalation", {"event": esc_ext.model_dump()})

        while True:
            t_db0 = time.perf_counter()
            dag, exec_graph = build_execution_dag(
                profile=profile,
                tier=current_tier,
                settings=eff_settings,
                attempt=attempt,
                include_verifier_override=include_verifier_flag,
                is_escalation=(attempt > 1 or operating_mode == "EXTERNAL_FALLBACK"),
                utility_scores=utility_scores,
                graph_id=f"graph-{run_id}-a{attempt}",
                execution_id=execution_id,
                query_id=run_id,
                session_id=req.session_id,
                query=req.query,
                resolved_mode=resolved_mode,
                uploaded_docs=active_uploaded_docs,
                rag_decision=rag_decision_dict,
                evaluated_candidates=evaluated_candidates,
            )
            dag_build_ms += round((time.perf_counter() - t_db0) * 1000.0, 2)
            # Preserve already-executed preprocessing/tool node telemetry across escalation attempts
            for gnode in exec_graph.nodes:
                if gnode.id in carried_metrics:
                    cm = carried_metrics[gnode.id]
                    gnode.status = cm.status
                    gnode.metrics = cm.model_dump()
                    gnode.metadata = {**(gnode.metadata or {}), **(cm.metadata or {})}
                    gnode.error = str(cm.metadata.get("error")) if cm.metadata.get("error") else None
                    if cm.metadata.get("model_name") or cm.metadata.get("actual_model_version"):
                        gnode.model_id = str(cm.metadata.get("model_name") or cm.metadata.get("actual_model_version"))

            last_graph = exec_graph
            graph_snapshot = exec_graph.model_dump()
            logger.info(
                "Graph serialized & sent (graph_created): execution_id=%s graph_id=%s nodes=%d edges=%d",
                execution_id,
                exec_graph.graph_id,
                len(exec_graph.nodes),
                len(exec_graph.edges),
            )
            await emit("graph_created", {"graph": graph_snapshot, "attempt": attempt})

            ctx.attempt = attempt
            verifier_score: Optional[float] = None
            verifier_meta: Dict[str, Any] = {}
            verifier_attempted: bool = False
            retrieval_sim: Optional[float] = None
            model_meta: Dict[str, Any] = {}
            model_status: str = "completed"
            second_sample_answer: Optional[str] = None

            # Record pre-gate completed nodes in Mode B / External Fallback
            pre_timings = rag_decision.timing_breakdown or {}
            for gn in exec_graph.nodes:
                if attempt == 1 and gn.included and (
                    gn.id in ("doc_extraction", "embedding", "evidence_validation", "external_escalation")
                    or (gn.id == "retrieval" and operating_mode == "EXTERNAL_FALLBACK" and not rag_decision.kb_rag_active)
                ):
                    pre_lat = (
                        float(pre_timings.get("retrieval_ms", 0.0))
                        if gn.id == "retrieval"
                        else float((gn.metrics or {}).get("latency_ms", 0.0))
                    )
                    nm = NodeExecutionMetric(
                        node_id=gn.id,
                        name=gn.label,
                        node_type=gn.node_type,
                        status=gn.status,
                        latency_ms=pre_lat,
                        tokens_in=0,
                        tokens_out=0,
                        cost_usd=0.0,
                        output_snippet=gn.reason[:200],
                        reason=gn.reason,
                        attempt=attempt,
                        metadata=dict(gn.metadata or {}),
                    )
                    all_node_metrics.append(nm)
                    carried_metrics[gn.id] = nm
                    if gn.id == "retrieval":
                        _sync_unified_retrieval(
                            rag_decision=rag_decision,
                            rag_decision_dict=rag_decision_dict,
                            passages=ctx.retrieved_passages,
                            injected_chunk_ids=injected_chunk_ids,
                            all_node_metrics=all_node_metrics,
                            exec_graph=exec_graph,
                        )
                    await emit("node_complete", {"node_id": gn.id, "metric": nm.model_dump(), "attempt": attempt})

            # 3. Execute DAG in topological order
            for node_id in nx.topological_sort(dag):
                spec = dag.nodes[node_id]["spec"]
                if node_id in ("input", "estimator", "doc_extraction", "embedding", "evidence_validation", "external_escalation", "confidence", "output"):
                    continue
                if node_id == "retrieval" and (
                    (operating_mode == "STRICT_DOCUMENT_GROUNDED" and not rag_decision.evidence_sufficient)
                    or (operating_mode == "EXTERNAL_FALLBACK" and not rag_decision.kb_rag_active)
                ):
                    # Retrieval already completed in pre-gate with 0 chunks
                    continue
                if node_id in ("vision", "audio") and ctx.media_summary:
                    continue
                if node_id == "tool" and ctx.tool_outputs:
                    continue
                if node_id == "verifier" and any(
                    m.attempt == attempt and m.status == "failed" and m.node_type in ("small", "medium", "large")
                    for m in all_node_metrics
                ):
                    continue

                node_impl = NODE_REGISTRY[node_id]
                ctx.max_tokens = int(spec.compute_budget.get("max_tokens", 512))
                ctx.timeout_ms = int(spec.compute_budget.get("timeout_ms", 15000))

                await emit(
                    "node_start",
                    {
                        "node_id": node_id,
                        "node_type": spec.node_type,
                        "label": spec.label,
                        "attempt": attempt,
                    },
                )

                try:
                    node_timeout_s = 48.0 if node_id in ("small", "medium", "large", "verifier", "vision", "audio") else 15.0
                    res = await asyncio.wait_for(node_impl.execute(ctx), timeout=node_timeout_s)
                except asyncio.TimeoutError:
                    err_msg = f"TimeoutError: Node '{spec.label}' exceeded {node_timeout_s:.0f}s execution timeout."
                    res = NodeResult(
                        node_name=spec.label,
                        node_type=spec.node_type,
                        status="failed",
                        latency_ms=round(node_timeout_s * 1000.0, 2),
                        output_text=f"[API Error] {err_msg}",
                        output_snippet=f"[API Error] {err_msg}"[:200],
                        metadata={"error": err_msg},
                    )
                    if node_id in ("small", "medium", "large"):
                        ctx.candidate_answer = res.output_text
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
                    res = NodeResult(
                        node_name=spec.label,
                        node_type=spec.node_type,
                        status="failed",
                        latency_ms=0.0,
                        output_text=f"[API Error] {err_msg}",
                        output_snippet=f"[API Error] {err_msg}"[:200],
                        metadata={"error": err_msg},
                    )
                    if node_id in ("small", "medium", "large"):
                        ctx.candidate_answer = res.output_text

                if res.status == "failed":
                    has_error = True

                metric = NodeExecutionMetric(
                    node_id=node_id,
                    name=res.node_name,
                    node_type=res.node_type,
                    status=res.status,
                    latency_ms=res.latency_ms,
                    tokens_in=res.tokens_in,
                    tokens_out=res.tokens_out,
                    cost_usd=res.cost_usd,
                    output_snippet=res.output_snippet,
                    reason=spec.reason,
                    attempt=attempt,
                    metadata=res.metadata,
                )
                all_node_metrics.append(metric)
                if node_id in ("vision", "audio", "tool") and res.status == "completed":
                    carried_metrics[node_id] = metric

                total_latency_ms = round(total_latency_ms + res.latency_ms, 2)
                total_cost_usd = round(total_cost_usd + res.cost_usd, 8)
                total_tokens_in += res.tokens_in
                total_tokens_out += res.tokens_out

                if node_id == "retrieval":
                    retrieval_sim = float(res.metadata.get("top_similarity", 0.0))
                    _sync_unified_retrieval(
                        rag_decision=rag_decision,
                        rag_decision_dict=rag_decision_dict,
                        passages=ctx.retrieved_passages,
                        injected_chunk_ids=injected_chunk_ids,
                        all_node_metrics=all_node_metrics,
                        exec_graph=exec_graph,
                    )
                if node_id in ("vision", "audio"):
                    _add_model_call(
                        stage="Vision Preprocessing" if node_id == "vision" else "Audio Preprocessing",
                        model_tier=node_id.upper(),
                        meta=res.metadata,
                        status=res.status,
                        latency_ms=res.latency_ms,
                        tok_in=res.tokens_in,
                        tok_out=res.tokens_out,
                        cost_usd=res.cost_usd,
                        call_attempt=attempt,
                    )
                if node_id in ("small", "medium", "large"):
                    model_status = res.status
                    model_meta = res.metadata
                    injected_chunk_ids.update(str(cid) for cid in (res.metadata.get("injected_chunk_ids") or []) if cid)
                    _sync_unified_retrieval(
                        rag_decision=rag_decision,
                        rag_decision_dict=rag_decision_dict,
                        passages=ctx.retrieved_passages,
                        injected_chunk_ids=injected_chunk_ids,
                        all_node_metrics=all_node_metrics,
                        exec_graph=exec_graph,
                    )
                    stage_lbl = "Main Response" if attempt == 1 else f"Escalated Response (Attempt {attempt})"
                    _add_model_call(
                        stage=stage_lbl,
                        model_tier=node_id.upper(),
                        meta=res.metadata,
                        status=res.status,
                        latency_ms=res.latency_ms,
                        tok_in=res.tokens_in,
                        tok_out=res.tokens_out,
                        cost_usd=res.cost_usd,
                        call_attempt=attempt,
                    )
                    # Optional real consistency check when ML certainty on Tier 1 is borderline
                    if (
                        node_id == "small"
                        and res.status == "completed"
                        and resolved_mode == "real"
                        and profile.ml_confidence < 0.65
                    ):
                        probe = await call_llm_tier(
                            tier="small",
                            query=ctx.query,
                            passages=ctx.retrieved_passages,
                            tool_outputs=ctx.tool_outputs,
                            mode="real",
                            provider=ctx.provider,
                            max_tokens=ctx.max_tokens,
                            simulate_delay=False,
                            rag_decision=rag_decision_dict,
                            risk_score=profile.risk,
                        )
                        _add_model_call(
                            stage="Consistency Probe",
                            model_tier="SMALL",
                            meta=probe,
                            status="failed" if probe.get("error") else "completed",
                            latency_ms=float(probe.get("latency_ms", 0.0)),
                            tok_in=int(probe.get("tokens_in", 0)),
                            tok_out=int(probe.get("tokens_out", 0)),
                            cost_usd=float(probe.get("cost_usd", 0.0)),
                            call_attempt=attempt,
                        )
                        probe_call_count += 1
                        probe_api_ms = round(probe_api_ms + float(probe.get("latency_ms", 0.0)), 2)
                        total_latency_ms = round(total_latency_ms + float(probe.get("latency_ms", 0.0)), 2)
                        total_cost_usd = round(total_cost_usd + float(probe.get("cost_usd", 0.0)), 8)
                        total_tokens_in += int(probe.get("tokens_in", 0))
                        total_tokens_out += int(probe.get("tokens_out", 0))
                        probe_cfg_id = str(probe.get("configured_model_id") or probe.get("model_name") or "small")
                        probe_stages.append(
                            ExecutedModelStage(
                                stage="Consistency Probe",
                                model_id=probe_cfg_id,
                                configured_model_id=probe_cfg_id,
                                confirmed_api_model_id=probe.get("confirmed_api_model_id"),
                                display_name=get_model_display_name(probe_cfg_id, tier="small"),
                                tier="SMALL",
                                provider=str(probe.get("provider") or provider),
                                purpose="Second-sample consistency check when initial Tier-1 ML certainty < 0.65",
                                attempt=attempt,
                                latency_ms=float(probe.get("latency_ms", 0.0)),
                                tokens_in=int(probe.get("tokens_in", 0)),
                                tokens_out=int(probe.get("tokens_out", 0)),
                                cost_usd=float(probe.get("cost_usd", 0.0)),
                                status="failed" if probe.get("error") else "completed",
                            )
                        )
                        if not probe.get("error"):
                            second_sample_answer = probe["answer"]

                if node_id == "verifier":
                    verifier_attempted = True
                    verifier_meta = {**res.metadata, "status": res.status, "verdict": res.output_text}
                    if res.status == "completed" and res.metadata.get("agreement_score") is not None:
                        verifier_score = float(res.metadata["agreement_score"])
                    _add_model_call(
                        stage="Verification",
                        model_tier="VERIFIER",
                        meta=res.metadata,
                        status=res.status,
                        latency_ms=res.latency_ms,
                        tok_in=res.tokens_in,
                        tok_out=res.tokens_out,
                        cost_usd=res.cost_usd,
                        call_attempt=attempt,
                    )

                for gnode in exec_graph.nodes:
                    if gnode.id == node_id:
                        gnode.status = res.status
                        merged_meta = {**(gnode.metadata or {}), **(res.metadata or {})}
                        if res.metadata.get("model_name") or res.metadata.get("configured_model_id"):
                            gnode.model_id = str(res.metadata.get("configured_model_id") or res.metadata.get("model_name"))
                        diag = merged_meta.get("routing_diagnostics")
                        if isinstance(diag, dict):
                            diag = {**diag}
                            diag["final_selected_tier"] = TIER_LABELS.get(int(current_tier), f"Tier {current_tier}")
                            if gnode.model_id:
                                diag["actual_model_id"] = str(gnode.model_id)
                            diag["configured_model_id"] = res.metadata.get("configured_model_id", gnode.model_id)
                            diag["confirmed_api_model_id"] = res.metadata.get("confirmed_api_model_id")
                            merged_meta["routing_diagnostics"] = diag
                        gnode.metadata = merged_meta
                        metric.metadata = dict(merged_meta)
                        gnode.metrics = metric.model_dump()
                        gnode.error = str(merged_meta.get("error")) if merged_meta.get("error") else None

                await emit("node_complete", {"node_id": node_id, "metric": metric.model_dump(), "attempt": attempt})

                # 3b. Dynamic Answer Correction Stage whenever Verifier returns FAIL or NEEDS_CORRECTION
                if node_id == "verifier" and res.status == "completed" and res.metadata.get("corrections_required"):
                    ctx.extra["verifier_meta"] = verifier_meta
                    corr_cfg_model = str(
                        verifier_meta.get("correction_model_id")
                        or ("mock-correction" if resolved_mode == "mock" else get_model_display_name("gemini-2.5-flash"))
                    )
                    # Resolve configured correction model ID directly from provider settings
                    from backend.config import get_model_names
                    corr_cfg_id = (
                        "mock-correction"
                        if resolved_mode == "mock"
                        else get_model_names().get(provider, get_model_names()["gemini"]).get("large", "gemini-2.5-flash")
                    )
                    corr_spec = GraphNodeSpec(
                        id="correction",
                        node_type="correction",
                        label="Answer Correction",
                        category="model",
                        status="running",
                        included=True,
                        reason=(
                            f"Verifier returned {verifier_meta.get('verdict_status', 'NEEDS_CORRECTION')}; "
                            f"revising answer to resolve flagged issues."
                        ),
                        model_id=corr_cfg_id,
                        compute_budget={
                            "max_tokens": NODE_PRICING["correction"].default_max_tokens,
                            "timeout_ms": NODE_PRICING["correction"].default_timeout_ms,
                        },
                        attempt=attempt,
                    )
                    # Insert Answer Correction node into DAG & ExecGraph between verifier and confidence
                    if not any(n.id == "correction" for n in exec_graph.nodes):
                        conf_idx = next((idx for idx, n in enumerate(exec_graph.nodes) if n.id == "confidence"), len(exec_graph.nodes))
                        exec_graph.nodes.insert(conf_idx, corr_spec)
                        new_edges: List[GraphEdgeSpec] = []
                        for ed in exec_graph.edges:
                            if ed.source == "verifier" and ed.target == "confidence":
                                new_edges.append(GraphEdgeSpec(id="e-verifier-correction", source="verifier", target="correction", active=True, label="correct"))
                                new_edges.append(GraphEdgeSpec(id="e-correction-confidence", source="correction", target="confidence", active=True, label=""))
                            else:
                                new_edges.append(ed)
                        if not any(ed.target == "correction" for ed in new_edges):
                            new_edges.append(GraphEdgeSpec(id="e-verifier-correction", source="verifier", target="correction", active=True, label="correct"))
                            new_edges.append(GraphEdgeSpec(id="e-correction-confidence", source="correction", target="confidence", active=True, label=""))
                        exec_graph.edges = new_edges
                        if "Answer Correction" not in exec_graph.pathway_summary:
                            exec_graph.pathway_summary = exec_graph.pathway_summary.replace(
                                "Verifier Model", "Verifier Model → Answer Correction"
                            )
                        await emit("graph_created", {"graph": exec_graph.model_dump(), "attempt": attempt})

                    await emit("node_start", {"node_id": "correction", "node_type": "correction", "label": "Answer Correction", "attempt": attempt})
                    corr_res = await asyncio.wait_for(NODE_REGISTRY["correction"].execute(ctx), timeout=35.0)
                    if corr_res.status == "failed":
                        has_error = True
                    corr_metric = NodeExecutionMetric(
                        node_id="correction",
                        name=corr_res.node_name,
                        node_type="correction",
                        status=corr_res.status,
                        latency_ms=corr_res.latency_ms,
                        tokens_in=corr_res.tokens_in,
                        tokens_out=corr_res.tokens_out,
                        cost_usd=corr_res.cost_usd,
                        output_snippet=corr_res.output_snippet,
                        reason=corr_spec.reason,
                        attempt=attempt,
                        metadata=corr_res.metadata,
                    )
                    all_node_metrics.append(corr_metric)
                    total_latency_ms = round(total_latency_ms + corr_res.latency_ms, 2)
                    total_cost_usd = round(total_cost_usd + corr_res.cost_usd, 8)
                    total_tokens_in += corr_res.tokens_in
                    total_tokens_out += corr_res.tokens_out
                    _add_model_call(
                        stage="Answer Correction",
                        model_tier="CORRECTION",
                        meta=corr_res.metadata,
                        status=corr_res.status,
                        latency_ms=corr_res.latency_ms,
                        tok_in=corr_res.tokens_in,
                        tok_out=corr_res.tokens_out,
                        cost_usd=corr_res.cost_usd,
                        call_attempt=attempt,
                    )
                    if corr_res.status == "completed":
                        correction_applied = True
                        verifier_meta["correction_applied"] = True
                        correction_info = {
                            "model_id": corr_res.metadata.get("configured_model_id") or corr_res.metadata.get("model_name"),
                            "confirmed_api_model_id": corr_res.metadata.get("confirmed_api_model_id"),
                            "provider": corr_res.metadata.get("provider", provider),
                            "verdict_before_correction": verifier_meta.get("verdict_status"),
                            "resolved_findings": corr_res.metadata.get("resolved_findings", ""),
                            "latency_ms": corr_res.latency_ms,
                            "tokens_in": corr_res.tokens_in,
                            "tokens_out": corr_res.tokens_out,
                            "cost_usd": corr_res.cost_usd,
                        }
                    for gnode in exec_graph.nodes:
                        if gnode.id == "correction":
                            gnode.status = corr_res.status
                            gnode.model_id = str(corr_res.metadata.get("configured_model_id") or corr_res.metadata.get("model_name") or corr_cfg_id)
                            gnode.metadata = dict(corr_res.metadata)
                            gnode.metrics = corr_metric.model_dump()
                            gnode.error = str(corr_res.metadata.get("error")) if corr_res.metadata.get("error") else None
                    await emit("node_complete", {"node_id": "correction", "metric": corr_metric.model_dump(), "attempt": attempt})

            # Ensure retrieval metadata & rag_decision reflect exact prompt inclusions before confidence evaluation
            _sync_unified_retrieval(
                rag_decision=rag_decision,
                rag_decision_dict=rag_decision_dict,
                passages=ctx.retrieved_passages,
                injected_chunk_ids=injected_chunk_ids,
                all_node_metrics=all_node_metrics,
                exec_graph=exec_graph,
            )

            # 4. Confidence Evaluation
            t_conf0 = time.perf_counter()
            conf = evaluate_confidence(
                query=req.query,
                answer=ctx.candidate_answer,
                tier=current_tier,
                profile=profile,
                threshold=threshold,
                weights=eff_settings.confidence_weights,
                verifier_score=verifier_score,
                retrieval_similarity=retrieval_sim,
                passages=ctx.retrieved_passages,
                tool_outputs=ctx.tool_outputs,
                model_meta=model_meta,
                second_sample_answer=second_sample_answer,
                simulate_low_confidence=req.simulate_low_confidence,
                attempt=attempt,
                rag_decision=rag_decision_dict,
                verifier_meta=verifier_meta,
                verifier_attempted=verifier_attempted,
                model_status=model_status,
            )
            confidence_eval_ms += round((time.perf_counter() - t_conf0) * 1000.0, 2)
            if attempt == 1:
                initial_confidence = conf.overall_score
            last_confidence = conf

            for gnode in exec_graph.nodes:
                if gnode.id == "confidence":
                    gnode.status = "completed"
                    gnode.metrics = {
                        "overall_score": conf.overall_score,
                        "passed": conf.passed,
                        "is_calibrated": conf.is_calibrated,
                        "dimension_scores": conf.dimension_scores,
                        "formula_summary": conf.formula_summary,
                    }

            await emit("confidence_checked", {"confidence": conf.model_dump(), "attempt": attempt})

            # 5. Intelligent Escalation / Termination decision
            if conf.passed:
                break
            if any(
                str(m.metadata.get("error", "")).startswith(
                    ("AuthError:", "ModelError:", "RateLimitError:", "TimeoutError:", "TransientAPIError:", "APIError")
                )
                for m in all_node_metrics
                if m.attempt == attempt
            ):
                break
            if current_tier >= 3 and include_verifier_flag:
                break
            if len(escalations) >= max_esc:
                break
            if total_latency_ms >= max_lat or total_cost_usd >= max_cost:
                break

            # Choose escalation target intelligently
            if current_tier == 1 and (profile.risk >= 0.55 or profile.complexity >= 0.72):
                next_tier = 3
                include_verifier_flag = True
            elif current_tier < 3:
                next_tier = current_tier + 1
                include_verifier_flag = True if next_tier == 3 else False
            else:
                # Tier 3 without verifier -> add verifier
                next_tier = 3
                include_verifier_flag = True

            esc_reason = (
                f"Confidence {conf.overall_score:.2f} < {threshold:.2f}, "
                f"escalating from {TIER_LABELS[current_tier]} to {TIER_LABELS[next_tier]}"
            )
            esc_event = EscalationEvent(
                round_number=len(escalations) + 1,
                from_tier=current_tier,
                to_tier=next_tier,
                from_label=TIER_LABELS[current_tier],
                to_label=TIER_LABELS[next_tier],
                confidence=conf.overall_score,
                threshold=threshold,
                reason=esc_reason,
            )
            escalations.append(esc_event)
            await emit("escalation", {"event": esc_event.model_dump()})

            current_tier = next_tier
            attempt += 1

    assert last_graph is not None and last_confidence is not None
    dag_execution_ms = round((time.perf_counter() - t_dag_exec_start) * 1000.0, 2)
    retrieval_ms = round(sum(m.latency_ms for m in all_node_metrics if m.node_type == "retrieval"), 2)
    tool_ms = round(sum(m.latency_ms for m in all_node_metrics if m.node_type == "tool"), 2)
    llm_gen_ms = round(
        sum(m.latency_ms for m in all_node_metrics if m.node_type in ("small", "medium", "large", "vision", "audio", "correction"))
        + probe_api_ms,
        2,
    )
    verifier_ms = round(sum(m.latency_ms for m in all_node_metrics if m.node_type == "verifier"), 2)
    escalation_ms = round(sum(m.latency_ms for m in all_node_metrics if m.attempt > 1), 2)
    total_wall_ms = round((time.perf_counter() - t_run_start) * 1000.0, 2)
    api_total_ms = round(llm_gen_ms + verifier_ms, 2)
    routing_overhead_ms = round(max(0.0, total_wall_ms - api_total_ms), 2)
    gemini_call_count = (
        sum(1 for m in all_node_metrics if m.node_type in ("small", "medium", "large", "verifier", "vision", "audio", "correction"))
        + probe_call_count
    )
    stage_timings: Dict[str, Any] = {
        "ml_prediction_ms": ml_prediction_ms,
        "embedding_ms": round(emb_ms_acc, 2),
        "rag_controller_ms": rag_controller_ms,
        "optimizer_ms": optimizer_ms,
        "dag_build_ms": round(dag_build_ms, 2),
        "dag_execution_ms": dag_execution_ms,
        "retrieval_ms": retrieval_ms,
        "tool_ms": tool_ms,
        "gemini_api_ms": llm_gen_ms,
        "verifier_ms": verifier_ms,
        "escalation_ms": escalation_ms,
        "confidence_eval_ms": round(confidence_eval_ms, 2),
        "total_wall_ms": total_wall_ms,
        "routing_overhead_ms": routing_overhead_ms,
        "gemini_call_count": gemini_call_count,
    }
    for gnode in last_graph.nodes:
        if gnode.id == "output":
            gnode.status = "failed" if has_error else "completed"

    baseline_ref = _estimate_baseline_reference(total_tokens_in, total_tokens_out, tier_stats)
    b_cost = baseline_ref["baseline_cost_usd"]
    b_lat = baseline_ref["baseline_latency_ms"]
    cost_saved_pct = round(((b_cost - total_cost_usd) / b_cost) * 100.0, 1) if b_cost > 0 else 0.0
    lat_saved_pct = round(((b_lat - total_latency_ms) / b_lat) * 100.0, 1) if b_lat > 0 else 0.0

    baseline_comparison = {
        **baseline_ref,
        "cost_saved_usd": round(b_cost - total_cost_usd, 8),
        "cost_saved_pct": cost_saved_pct,
        "latency_saved_ms": round(b_lat - total_latency_ms, 2),
        "latency_saved_pct": lat_saved_pct,
    }

    why_this_path = _build_why_this_path(
        profile=profile,
        initial_tier=initial_tier,
        final_tier=current_tier,
        escalations=escalations,
        node_metrics=all_node_metrics,
        utility_scores=utility_scores,
    )

    # Build unified canonical retrieval telemetry object so every section matches 100%
    unified_retrieval = _sync_unified_retrieval(
        rag_decision=rag_decision,
        rag_decision_dict=rag_decision_dict,
        passages=ctx.retrieved_passages,
        injected_chunk_ids=injected_chunk_ids,
        all_node_metrics=all_node_metrics,
        exec_graph=last_graph,
    )

    # Build transparent Model Decision & Explainability strictly from actual executed nodes
    llm_metrics = [m for m in all_node_metrics if m.node_type in ("small", "medium", "large")]
    final_llm = llm_metrics[-1] if llm_metrics else None
    if hard_evidence_gate_stop:
        configured_model_id = "none (evidence gate stop)"
        confirmed_api_model_id = None
        actual_model_id = "none (evidence gate stop)"
        final_tier_key = "none"
        actual_display_name = "Blocked by Document Evidence Gate"
        selected_tier_str = "EVIDENCE_GATE"
    else:
        configured_model_id = (
            str(final_llm.metadata.get("configured_model_id") or final_llm.metadata.get("model_name") or f"mock-{final_llm.node_type}")
            if final_llm
            else "none"
        )
        confirmed_api_model_id = (
            str(final_llm.metadata["confirmed_api_model_id"])
            if (final_llm and final_llm.metadata.get("confirmed_api_model_id"))
            else None
        )
        actual_model_id = configured_model_id
        final_tier_key = final_llm.node_type if final_llm else {1: "small", 2: "medium", 3: "large"}[current_tier]
        actual_display_name = get_model_display_name(configured_model_id, tier=final_tier_key)
        selected_tier_str = final_tier_key.upper()

    if external_answer_used and not has_error:
        ext_prefix = "External AI Answer – Not Found in Uploaded Document."
        if not ctx.candidate_answer.startswith(ext_prefix):
            ctx.candidate_answer = f"{ext_prefix}\n\n{ctx.candidate_answer}"
    if hard_evidence_gate_stop:
        why_this_path = (
            f"MODE B Strict Document-Grounded pipeline blocked general LLM execution at Evidence Validation "
            f"({rag_decision.rag_status}, max_sim={rag_decision.max_relevance:.2f} < thresh={eff_doc_thresh:.2f}). "
            + ("User declined external fallback." if external_fallback_declined else "Awaiting user consent for external Gemini knowledge.")
        )
    elif external_answer_used:
        why_this_path = (
            f"MODE B Document Evidence Gate found {rag_decision.rag_status}; "
            f"escalated with user consent to external ML routing ({why_this_path})."
        )

    executed_stages: List[ExecutedModelStage] = []
    verifier_info: Optional[Dict[str, Any]] = None
    escalation_info: Optional[Dict[str, Any]] = None

    for m in all_node_metrics:
        if m.node_type == "tool":
            executed_stages.append(
                ExecutedModelStage(
                    stage="Tool Execution",
                    model_id="ast-calculator-unit-tool",
                    configured_model_id="ast-calculator-unit-tool",
                    display_name="Calculator & Unit Tool (AST)",
                    tier="TOOL",
                    provider="local",
                    purpose="Deterministic arithmetic & unit conversion",
                    attempt=m.attempt,
                    latency_ms=m.latency_ms,
                    tokens_in=m.tokens_in,
                    tokens_out=m.tokens_out,
                    cost_usd=m.cost_usd,
                    status=m.status,
                )
            )
        elif m.node_type == "retrieval":
            executed_stages.append(
                ExecutedModelStage(
                    stage="Retrieval",
                    model_id="faiss-all-minilm-l6-v2",
                    configured_model_id="faiss-all-minilm-l6-v2",
                    display_name="FAISS + all-MiniLM-L6-v2 RAG",
                    tier="RAG",
                    provider="local",
                    purpose=f"Retrieve passages ({unified_retrieval.rag_mode}: {unified_retrieval.total_retrieved_count} chunk(s))",
                    attempt=m.attempt,
                    latency_ms=m.latency_ms,
                    tokens_in=m.tokens_in,
                    tokens_out=m.tokens_out,
                    cost_usd=m.cost_usd,
                    status=m.status,
                )
            )
        elif m.node_type in ("vision", "audio"):
            m_id = str(m.metadata.get("configured_model_id") or m.metadata.get("model_name") or m.node_type)
            executed_stages.append(
                ExecutedModelStage(
                    stage="Vision Preprocessing" if m.node_type == "vision" else "Audio Preprocessing",
                    model_id=m_id,
                    configured_model_id=m_id,
                    confirmed_api_model_id=m.metadata.get("confirmed_api_model_id"),
                    display_name=get_model_display_name(m_id),
                    tier=m.node_type.upper(),
                    provider=str(m.metadata.get("provider") or provider),
                    purpose="Extract text/visual features or transcribe audio input",
                    attempt=m.attempt,
                    latency_ms=m.latency_ms,
                    tokens_in=m.tokens_in,
                    tokens_out=m.tokens_out,
                    cost_usd=m.cost_usd,
                    status=m.status,
                )
            )
        elif m.node_type in ("small", "medium", "large"):
            m_id = str(m.metadata.get("configured_model_id") or m.metadata.get("model_name") or m.node_type)
            disp = get_model_display_name(m_id, tier=m.node_type)
            if m.attempt == 1 and len(llm_metrics) == 1:
                stage_name = "Main response"
                purpose = f"Generate response using {disp}"
            elif m.attempt == 1:
                stage_name = "Initial response (escalated)"
                purpose = f"Initial attempt on {m.node_type.upper()} tier before confidence escalation"
            else:
                stage_name = "Escalation"
                esc_match = next((e for e in escalations if e.round_number == m.attempt - 1), None)
                purpose = esc_match.reason if esc_match else f"Escalated generation on {disp}"
                escalation_info = {
                    "model_id": m_id,
                    "confirmed_api_model_id": m.metadata.get("confirmed_api_model_id"),
                    "display_name": disp,
                    "tier": m.node_type.upper(),
                    "from_tier": esc_match.from_label if esc_match else f"Tier {initial_tier}",
                    "to_tier": esc_match.to_label if esc_match else TIER_LABELS[current_tier],
                    "initial_confidence": esc_match.confidence if esc_match else initial_confidence,
                    "threshold": esc_match.threshold if esc_match else threshold,
                    "final_confidence": last_confidence.overall_score,
                    "reason": purpose,
                    "latency_ms": m.latency_ms,
                    "tokens_in": m.tokens_in,
                    "tokens_out": m.tokens_out,
                    "cost_usd": m.cost_usd,
                }
            executed_stages.append(
                ExecutedModelStage(
                    stage=stage_name,
                    model_id=m_id,
                    configured_model_id=m_id,
                    confirmed_api_model_id=m.metadata.get("confirmed_api_model_id"),
                    display_name=disp,
                    tier=m.node_type.upper(),
                    provider=str(m.metadata.get("provider") or provider),
                    purpose=purpose,
                    attempt=m.attempt,
                    latency_ms=m.latency_ms,
                    tokens_in=m.tokens_in,
                    tokens_out=m.tokens_out,
                    cost_usd=m.cost_usd,
                    status=m.status,
                )
            )
            if m.attempt == 1 and probe_stages:
                executed_stages.extend(probe_stages)
        elif m.node_type == "verifier":
            v_id = str(m.metadata.get("configured_model_id") or m.metadata.get("model_name") or "verifier")
            v_disp = get_model_display_name(v_id, tier="verifier")
            agree = m.metadata.get("agreement_score")
            v_status = m.metadata.get("verdict_status", "PASS")
            verifier_info = {
                "model_id": v_id,
                "confirmed_api_model_id": m.metadata.get("confirmed_api_model_id"),
                "provider": m.metadata.get("provider", provider),
                "display_name": v_disp,
                "tier": "VERIFIER",
                "included_in_initial_pathway": bool(initial_verifier and m.attempt == 1),
                "verdict_status": v_status,
                "agreement_score": agree,
                "contradictions": m.metadata.get("contradictions", []),
                "factual_issues": m.metadata.get("factual_issues", []),
                "unsupported_claims": m.metadata.get("unsupported_claims", []),
                "missing_qualifications": m.metadata.get("missing_qualifications", []),
                "safety_flags": m.metadata.get("safety_flags", []),
                "grounding_status": m.metadata.get("grounding_status", "not_required"),
                "corrections_required": bool(m.metadata.get("corrections_required", False)),
                "correction_applied": correction_applied,
                "verdict": m.output_snippet,
                "latency_ms": m.latency_ms,
                "tokens_in": m.tokens_in,
                    "tokens_out": m.tokens_out,
                "cost_usd": m.cost_usd,
            }
            executed_stages.append(
                ExecutedModelStage(
                    stage="Verification",
                    model_id=v_id,
                    configured_model_id=v_id,
                    confirmed_api_model_id=m.metadata.get("confirmed_api_model_id"),
                    display_name=v_disp,
                    tier="VERIFIER",
                    provider=str(m.metadata.get("provider") or provider),
                    purpose=f"Independent audit [{v_status}] (agreement={agree})",
                    attempt=m.attempt,
                    latency_ms=m.latency_ms,
                    tokens_in=m.tokens_in,
                    tokens_out=m.tokens_out,
                    cost_usd=m.cost_usd,
                    status=m.status,
                )
            )
        elif m.node_type == "correction":
            c_id = str(m.metadata.get("configured_model_id") or m.metadata.get("model_name") or "correction")
            c_disp = get_model_display_name(c_id, tier="large")
            executed_stages.append(
                ExecutedModelStage(
                    stage="Answer Correction",
                    model_id=c_id,
                    configured_model_id=c_id,
                    confirmed_api_model_id=m.metadata.get("confirmed_api_model_id"),
                    display_name=c_disp,
                    tier="CORRECTION",
                    provider=str(m.metadata.get("provider") or provider),
                    purpose=f"Revise answer to resolve verifier issues ({m.metadata.get('resolved_findings', '')[:90]})",
                    attempt=m.attempt,
                    latency_ms=m.latency_ms,
                    tokens_in=m.tokens_in,
                    tokens_out=m.tokens_out,
                    cost_usd=m.cost_usd,
                    status=m.status,
                )
            )

    selected_cand = next((c for c in evaluated_candidates if c.selected), None)
    selection_reason = selected_cand.reason if selected_cand else why_this_path
    if escalations and escalation_info:
        selection_reason = (
            f"{selection_reason} Confidence escalation then promoted execution to "
            f"{actual_display_name} ({actual_model_id}): {escalation_info['reason']}."
        )

    cand_reason_map = {c.candidate_key: c.reason for c in evaluated_candidates}
    model_probs = dict(profile.features.get("class_probabilities") or {})

    model_decision = ModelDecisionExplainability(
        actual_model_id=actual_model_id,
        configured_model_id=configured_model_id,
        confirmed_api_model_id=confirmed_api_model_id,
        actual_model_display_name=actual_display_name,
        selected_tier=selected_tier_str,
        initial_tier=initial_tier,
        initial_tier_label=TIER_LABELS[initial_tier],
        verifier_included_initially=bool(initial_verifier),
        escalation_triggered=len(escalations) > 0,
        initial_confidence=initial_confidence,
        final_confidence=last_confidence.overall_score,
        selection_reason=selection_reason,
        predicted_complexity=profile.complexity,
        ml_confidence=profile.ml_confidence,
        model_probabilities=model_probs,
        evaluated_candidates=evaluated_candidates,
        candidate_selection_reasons=cand_reason_map,
        executed_models=executed_stages,
        model_calls=model_calls,
        verifier_model=verifier_info,
        escalation_model=escalation_info,
        correction_info=correction_info,
        actual_latency_ms=total_latency_ms,
        actual_tokens_in=total_tokens_in,
        actual_tokens_out=total_tokens_out,
        actual_total_tokens=total_tokens_in + total_tokens_out,
        actual_cost_usd=total_cost_usd,
    )

    response = RouteResponse(
        run_id=run_id,
        query=req.query,
        mode=resolved_mode,
        provider=provider,
        operating_mode=operating_mode,  # type: ignore[arg-type]
        success=not has_error,
        answer=ctx.candidate_answer,
        answer_source_label=answer_source_label,
        document_grounded_answer_available=doc_grounded_available,
        awaiting_external_consent=awaiting_consent,
        external_fallback_available=external_fallback_available,
        external_fallback_declined=external_fallback_declined,
        external_answer_used=external_answer_used,
        why_this_path=why_this_path,
        profile=profile,
        graph=last_graph,
        node_metrics=all_node_metrics,
        confidence=last_confidence,
        escalations=escalations,
        initial_tier=initial_tier,
        initial_tier_label=TIER_LABELS[initial_tier],
        verifier_included_initially=bool(initial_verifier),
        escalation_triggered=len(escalations) > 0,
        initial_confidence=initial_confidence,
        final_confidence=last_confidence.overall_score,
        final_tier=current_tier,
        final_tier_label=TIER_LABELS[current_tier],
        total_latency_ms=total_latency_ms,
        total_cost_usd=total_cost_usd,
        total_tokens_in=total_tokens_in,
        total_tokens_out=total_tokens_out,
        baseline_comparison=baseline_comparison,
        rag_decision=rag_decision_dict,
        retrieval_result=unified_retrieval,
        model_decision=model_decision,
        actual_model_id=actual_model_id,
        configured_model_id=configured_model_id,
        confirmed_api_model_id=confirmed_api_model_id,
        actual_model_display_name=actual_display_name,
        selected_tier=selected_tier_str,
        selection_reason=selection_reason,
        predicted_complexity=profile.complexity,
        model_probabilities=model_probs,
        evaluated_candidates=evaluated_candidates,
        candidate_selection_reasons=cand_reason_map,
        executed_models=executed_stages,
        model_calls=model_calls,
        verifier_model=verifier_info,
        escalation_model=escalation_info,
        correction_applied=correction_applied,
        correction_info=correction_info,
        stage_timings=stage_timings,
        created_at=created_at,
    )

    if persist:
        save_run(response.model_dump())

    ret_metrics = next((m for m in all_node_metrics if m.node_type == "retrieval" and m.status == "completed"), None)
    ret_meta = ret_metrics.metadata if ret_metrics else {}
    rag_logger.info(
        "RAG diagnostic | session_id=%s query_id=%s active_docs=%d active_doc_ids=%s "
        "rag_state=%s rag_activated=%s reason=%s retrieved_chunks=%d retrieved_doc_ids=%s "
        "relevance_scores=%s doc_context_in_prompt=%s model_id=%s status=%s",
        req.session_id or "none",
        run_id,
        rag_decision.active_doc_count,
        rag_decision.active_doc_ids,
        rag_decision.state,
        rag_decision.activate_rag,
        rag_decision.reason,
        int(ret_meta.get("retrieved_chunk_count", len(ctx.retrieved_passages))),
        ret_meta.get("retrieved_doc_ids", []),
        ret_meta.get("relevance_scores", []),
        any(p.get("is_uploaded") for p in ctx.retrieved_passages),
        actual_model_id,
        "success" if not has_error else "failed",
    )

    logger.info(
        "Graph serialized & sent (final_result): execution_id=%s graph_id=%s nodes=%d edges=%d pathway=%s",
        execution_id,
        last_graph.graph_id,
        len(last_graph.nodes),
        len(last_graph.edges),
        last_graph.pathway_summary,
    )
    await emit("final_result", {"response": response.model_dump()})
    return response


async def run_baseline(
    req: BaselineRequest,
    settings: RuntimeSettings,
    simulate_delay: bool = True,
) -> BaselineResponse:
    """Fixed-pipeline baseline sending EVERY query directly to the Large model."""
    req_mode = req.mode or settings.mode
    provider = req.provider or settings.provider
    resolved_mode = resolve_execution_mode(req_mode, provider)

    ctx = NodeContext(
        query=req.query,
        mode=resolved_mode,
        provider=provider,  # type: ignore[arg-type]
        max_tokens=NODE_PRICING["large"].default_max_tokens,
        image_bytes=_decode_b64(req.image_base64),
        image_mime=req.image_mime,
        audio_bytes=_decode_b64(req.audio_base64),
        audio_mime=req.audio_mime,
        simulate_delay=simulate_delay,
    )
    try:
        res = await asyncio.wait_for(NODE_REGISTRY["large"].execute(ctx), timeout=48.0)
        err = res.metadata.get("error")
        return BaselineResponse(
            query=req.query,
            mode=resolved_mode,
            provider=str(res.metadata.get("provider", provider)),
            model_name=str(res.metadata.get("model_name", "large")),
            success=(res.status == "completed" and not err),
            answer=res.output_text,
            latency_ms=res.latency_ms,
            tokens_in=res.tokens_in,
            tokens_out=res.tokens_out,
            cost_usd=res.cost_usd,
            error=err,
            retry_attempts=int(res.metadata.get("retry_attempts", 0)),
            http_status=res.metadata.get("http_status"),
            error_type=res.metadata.get("error_type"),
        )
    except Exception as exc:
        from backend.nodes.llm_providers import parse_error_details
        from backend.config import get_model_names
        parsed = parse_error_details(exc)
        m_id = get_model_names().get(provider, {}).get("large", "large")
        err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
        return BaselineResponse(
            query=req.query,
            mode=resolved_mode,
            provider=provider,
            model_name=m_id,
            success=False,
            answer=f"[API Error] {err_msg}",
            latency_ms=0.0,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
            error=err_msg,
            retry_attempts=int(getattr(exc, "retry_attempts", 0)),
            http_status=parsed["http_status"],
            error_type=parsed["error_type"],
        )
