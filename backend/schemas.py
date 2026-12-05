"""Pydantic schemas for NeuroRoute requests, ML profiles, graph structures, metrics, and API responses."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class FeatureInfluence(BaseModel):
    feature: str
    contribution: float
    description: str


class ComplexityProfile(BaseModel):
    complexity: float = Field(..., ge=0.0, le=1.0)
    risk: float = Field(..., ge=0.0, le=1.0)
    ml_confidence: float = Field(..., ge=0.0, le=1.0)
    retrieval_prob: float = Field(..., ge=0.0, le=1.0)
    tool_prob: float = Field(..., ge=0.0, le=1.0)
    needs_retrieval: bool
    needs_tool: bool
    needs_vision: bool = False
    needs_audio: bool = False
    modality: Literal["text", "image", "audio"] = "text"
    tier_hint: Literal["easy", "moderate", "hard", "high-risk"] = "easy"
    estimator_used: str = "ml_ensemble"
    reasons: List[str] = Field(default_factory=list)
    feature_influences: List[FeatureInfluence] = Field(default_factory=list)
    features: Dict[str, Any] = Field(default_factory=dict)


class GraphNodeSpec(BaseModel):
    id: str
    node_type: str
    label: str
    category: Literal["system", "preprocess", "tool", "retrieval", "model", "verifier", "control"]
    status: Literal["pending", "running", "completed", "skipped", "failed"] = "pending"
    included: bool = True
    reason: str
    model_id: Optional[str] = None
    error: Optional[str] = None
    compute_budget: Dict[str, Any] = Field(default_factory=dict)
    attempt: int = 1
    metrics: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdgeSpec(BaseModel):
    id: str
    source: str
    target: str
    active: bool = True
    is_escalation: bool = False
    label: str = ""


class ExecutionGraph(BaseModel):
    graph_id: str = ""
    execution_id: str = ""
    query_id: str = ""
    session_id: Optional[str] = None
    query: str = ""
    tier: int
    tier_label: str
    nodes: List[GraphNodeSpec]
    edges: List[GraphEdgeSpec]
    global_budget: Dict[str, Any]
    pathway_summary: str
    utility_scores: Dict[str, float] = Field(default_factory=dict)


class NodeExecutionMetric(BaseModel):
    node_id: str
    name: str
    node_type: str
    status: Literal["completed", "failed", "skipped"]
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    output_snippet: str = ""
    reason: str = ""
    attempt: int = 1
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConfidenceSignal(BaseModel):
    name: str
    label: str
    score: Optional[float] = None
    weight: float
    effective_weight: float
    active: bool = True
    status: Literal["evaluated", "not_applicable", "unavailable"] = "evaluated"
    category: Literal["execution_confidence", "answer_quality", "evidence_support", "safety_validation"] = "execution_confidence"
    is_estimate: bool = True
    signal_source: str = ""
    detail: str = ""
    details: Dict[str, Any] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    overall_score: float
    threshold: float
    passed: bool
    score_label: str = "Estimated Execution Confidence"
    is_calibrated: bool = False
    calibration_note: str = (
        "Weighted heuristic/evidence estimate over active execution signals; "
        "not a calibrated statistical probability unless empirically verified."
    )
    formula_summary: str = ""
    dimension_scores: Dict[str, Optional[float]] = Field(default_factory=dict)
    signals: List[ConfidenceSignal]


class EscalationEvent(BaseModel):
    round_number: int
    from_tier: int
    to_tier: int
    from_label: str
    to_label: str
    confidence: float
    threshold: float
    reason: str


class RouteRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    active_doc_id: Optional[str] = None
    use_document_rag: Optional[bool] = None
    allow_external_fallback: Optional[bool] = None
    doc_relevance_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    client_execution_id: Optional[str] = None
    confidence_threshold: Optional[float] = None
    max_total_latency_ms: Optional[int] = None
    max_total_cost_usd: Optional[float] = None
    max_escalation_rounds: Optional[int] = None
    mode: Optional[Literal["auto", "mock", "real"]] = None
    provider: Optional[Literal["gemini", "groq"]] = None
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None
    audio_base64: Optional[str] = None
    audio_mime: Optional[str] = None
    media_filename: Optional[str] = None
    simulate_low_confidence: bool = False


class UploadedDocumentInfo(BaseModel):
    doc_id: str
    session_id: str
    filename: str
    file_type: Literal["pdf", "image", "audio"]
    mime_type: str
    size_bytes: int
    page_count: int = 1
    ocr_pages: List[int] = Field(default_factory=list)
    chunk_count: int = 0
    extraction_method: str
    preview_text: str = ""
    status: Literal["processing", "indexed", "failed", "processed"] = "indexed"
    content_hash: Optional[str] = None
    mode: Literal["mock", "real"] = "real"
    created_at: str


class CandidateModelEvaluation(BaseModel):
    candidate_key: str
    model_id: str
    display_name: str
    tier: Literal["SMALL", "MEDIUM", "LARGE", "LARGE+VERIFIER"]
    evaluated: bool = True
    selected: bool = False
    utility_score: Optional[float] = None
    expected_quality: Optional[float] = None
    cost_penalty: Optional[float] = None
    latency_penalty: Optional[float] = None
    risk_penalty: Optional[float] = None
    reason: str


class RetrievedChunkRecord(BaseModel):
    source_type: Literal["uploaded_document", "knowledge_base"]
    doc_id: Optional[str] = None
    chunk_id: str
    page_number: Optional[int] = None
    similarity_score: float
    retrieved_text: str
    included_in_prompt: bool = False
    title: str = ""
    filename: Optional[str] = None
    session_id: Optional[str] = None


class RetrievalTelemetry(BaseModel):
    operating_mode: str = "GENERAL_ML_ROUTING"
    rag_status: str = "INACTIVE"
    uploaded_doc_rag_active: bool = False
    kb_rag_active: bool = False
    activate_rag: bool = False
    rag_mode: str = "none"  # none | uploaded_doc | kb | hybrid
    state: str = "no_document_uploaded"
    reason: str = ""
    session_id: Optional[str] = None
    active_doc_count: int = 0
    active_doc_ids: List[str] = Field(default_factory=list)
    active_filenames: List[str] = Field(default_factory=list)
    relevant_doc_chunks_found: bool = False
    relevant_kb_chunks_found: bool = False
    evidence_sufficient: bool = False
    partial_evidence: bool = False
    missing_query_terms: List[str] = Field(default_factory=list)
    doc_relevance_threshold: float = 0.25
    total_retrieved_count: int = 0
    prompt_included_count: int = 0
    uploaded_chunk_count: int = 0
    kb_chunk_count: int = 0
    document_context_included: bool = False
    strict_doc_only: bool = False
    is_overview_query: bool = False
    max_relevance: float = 0.0
    source_pages: List[str] = Field(default_factory=list)
    relevance_scores: List[float] = Field(default_factory=list)
    chunks: List[RetrievedChunkRecord] = Field(default_factory=list)


class ModelCallRecord(BaseModel):
    call_index: int
    stage: str
    provider: str
    configured_model_id: str
    confirmed_api_model_id: Optional[str] = None
    display_name: str
    model_tier: str
    attempt: int = 1
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    status: Literal["completed", "failed"] = "completed"
    error: Optional[str] = None


class ExecutedModelStage(BaseModel):
    stage: str
    model_id: str
    configured_model_id: Optional[str] = None
    confirmed_api_model_id: Optional[str] = None
    display_name: str
    tier: str
    provider: str = "gemini"
    purpose: str
    attempt: int = 1
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    status: str = "completed"


class ModelDecisionExplainability(BaseModel):
    actual_model_id: str
    configured_model_id: str = ""
    confirmed_api_model_id: Optional[str] = None
    actual_model_display_name: str
    selected_tier: str
    initial_tier: int = 1
    initial_tier_label: str = ""
    verifier_included_initially: bool = False
    escalation_triggered: bool = False
    initial_confidence: Optional[float] = None
    final_confidence: Optional[float] = None
    selection_reason: str
    predicted_complexity: float
    ml_confidence: float
    model_probabilities: Dict[str, float] = Field(default_factory=dict)
    evaluated_candidates: List[CandidateModelEvaluation] = Field(default_factory=list)
    candidate_selection_reasons: Dict[str, str] = Field(default_factory=dict)
    executed_models: List[ExecutedModelStage] = Field(default_factory=list)
    model_calls: List[ModelCallRecord] = Field(default_factory=list)
    verifier_model: Optional[Dict[str, Any]] = None
    escalation_model: Optional[Dict[str, Any]] = None
    correction_info: Optional[Dict[str, Any]] = None
    actual_latency_ms: float
    actual_tokens_in: int
    actual_tokens_out: int
    actual_total_tokens: int
    actual_cost_usd: float


class RouteResponse(BaseModel):
    run_id: str
    query: str
    mode: Literal["mock", "real"]
    provider: str
    operating_mode: Literal["GENERAL_ML_ROUTING", "STRICT_DOCUMENT_GROUNDED", "EXTERNAL_FALLBACK"] = "GENERAL_ML_ROUTING"
    success: bool = True
    answer: str
    answer_source_label: str = ""
    document_grounded_answer_available: Optional[bool] = None
    awaiting_external_consent: bool = False
    external_fallback_available: bool = False
    external_fallback_declined: bool = False
    external_answer_used: bool = False
    why_this_path: str
    profile: ComplexityProfile
    graph: ExecutionGraph
    node_metrics: List[NodeExecutionMetric]
    confidence: ConfidenceBreakdown
    escalations: List[EscalationEvent]
    initial_tier: int = 1
    initial_tier_label: str = ""
    verifier_included_initially: bool = False
    escalation_triggered: bool = False
    initial_confidence: Optional[float] = None
    final_confidence: Optional[float] = None
    final_tier: int
    final_tier_label: str
    total_latency_ms: float
    total_cost_usd: float
    total_tokens_in: int
    total_tokens_out: int
    baseline_comparison: Dict[str, Any]
    rag_decision: Optional[Dict[str, Any]] = None
    retrieval_result: Optional[RetrievalTelemetry] = None
    # Transparent Model Selection & Explainability fields
    model_decision: Optional[ModelDecisionExplainability] = None
    actual_model_id: str = ""
    configured_model_id: str = ""
    confirmed_api_model_id: Optional[str] = None
    actual_model_display_name: str = ""
    selected_tier: str = ""
    selection_reason: str = ""
    predicted_complexity: float = 0.0
    model_probabilities: Dict[str, float] = Field(default_factory=dict)
    evaluated_candidates: List[CandidateModelEvaluation] = Field(default_factory=list)
    candidate_selection_reasons: Dict[str, str] = Field(default_factory=dict)
    executed_models: List[ExecutedModelStage] = Field(default_factory=list)
    model_calls: List[ModelCallRecord] = Field(default_factory=list)
    verifier_model: Optional[Dict[str, Any]] = None
    escalation_model: Optional[Dict[str, Any]] = None
    correction_applied: bool = False
    correction_info: Optional[Dict[str, Any]] = None
    stage_timings: Dict[str, Any] = Field(default_factory=dict)
    feedback_rating: Optional[int] = None
    feedback_note: Optional[str] = None
    created_at: str


class BaselineRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: Optional[Literal["auto", "mock", "real"]] = None
    provider: Optional[Literal["gemini", "groq"]] = None
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None
    audio_base64: Optional[str] = None
    audio_mime: Optional[str] = None


class BaselineResponse(BaseModel):
    query: str
    mode: Literal["mock", "real"]
    provider: str
    model_name: str
    success: bool = True
    answer: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost_usd: float
    error: Optional[str] = None
    retry_attempts: int = 0
    http_status: Optional[int] = None
    error_type: Optional[str] = None


class BenchmarkRequest(BaseModel):
    mode: Optional[Literal["auto", "mock", "real"]] = "auto"
    sample_size: int = Field(default=20, ge=1, le=100)
    confidence_threshold: Optional[float] = None


class FeedbackRequest(BaseModel):
    run_id: str
    rating: Literal[-1, 0, 1]
    note: Optional[str] = None
