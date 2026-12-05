"""Pydantic schemas for Intelligent Query Decomposition & Multi-Route Execution."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from backend.schemas import CandidateModelEvaluation


TaskType = Literal[
    "retrieval",
    "calculation",
    "analysis",
    "reasoning",
    "verification",
    "synthesis",
    "general",
]

TaskStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "skipped",
    "redecomposed",
    "cancelled",
]

ExecutionStrategy = Literal[
    "direct",
    "parallel_dag",
    "sequential_dag",
    "hybrid_dag",
]


class SubtaskSpec(BaseModel):
    task_id: str
    parent_task_id: Optional[str] = None
    depth: int = 0
    title: str
    description: str
    task_type: TaskType = "general"
    depends_on: List[str] = Field(default_factory=list)
    required_information: str = ""
    expected_output: str = ""
    generation_reason: str = ""
    dependency_reason: str = ""
    can_run_parallel: bool = True

    # Independent ML predictions for this subtask
    complexity: float = 0.0
    risk: float = 0.0
    ml_tier_hint: str = "easy"
    ml_confidence: float = 0.0
    retrieval_prob: float = 0.0
    tool_prob: float = 0.0
    needs_retrieval: bool = False
    needs_tool: bool = False

    # Optimizer / Pathway assignment
    assigned_pathway: Literal["small", "medium", "large", "verifier", "retrieval", "tool"] = "small"
    assigned_tier_label: str = "Tier 1 (Small Model)"
    configured_model_id: str = ""
    confirmed_api_model_id: Optional[str] = None
    display_name: str = ""
    selection_reason: str = ""
    candidate_evaluations: List[CandidateModelEvaluation] = Field(default_factory=list)

    # Measured execution telemetry
    status: TaskStatus = "pending"
    output_text: str = ""
    output_snippet: str = ""
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    verification_status: Optional[str] = None
    verification_verdict: Optional[str] = None
    error: Optional[str] = None
    redecomposed_reason: Optional[str] = None
    child_task_ids: List[str] = Field(default_factory=list)
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DecompositionPlan(BaseModel):
    plan_id: str
    query: str
    session_id: Optional[str] = None
    main_objective: str
    should_decompose: bool
    decision_reason: str
    execution_strategy: ExecutionStrategy
    predicted_complexity: float
    predicted_risk: float
    ml_tier_hint: str
    ml_confidence: float = 0.0
    subtasks: List[SubtaskSpec] = Field(default_factory=list)
    dependency_edges: List[Dict[str, str]] = Field(default_factory=list)
    parallel_groups: List[List[str]] = Field(default_factory=list)
    max_depth: int = 2
    max_tasks: int = 8
    validated: bool = True
    validation_errors: List[str] = Field(default_factory=list)
    planning_latency_ms: float = 0.0
    planning_cost_usd: float = 0.0
    planning_tokens_in: int = 0
    planning_tokens_out: int = 0
    planner_model_id: Optional[str] = None


class DecompositionGraphNode(BaseModel):
    id: str
    node_type: str
    label: str
    status: TaskStatus = "pending"
    task_id: Optional[str] = None
    parent_task_id: Optional[str] = None
    assigned_pathway: Optional[str] = None
    model_id: Optional[str] = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    depth: int = 0
    is_parallel: bool = False
    is_redecomposed: bool = False
    reason: str = ""


class DecompositionGraphEdge(BaseModel):
    id: str
    source: str
    target: str
    edge_type: Literal["flow", "dependency", "parallel", "redecompose", "aggregate"] = "flow"
    label: str = ""


class DecompositionGraph(BaseModel):
    nodes: List[DecompositionGraphNode] = Field(default_factory=list)
    edges: List[DecompositionGraphEdge] = Field(default_factory=list)


class AggregationSummary(BaseModel):
    verified_facts: List[str] = Field(default_factory=list)
    calculations: List[str] = Field(default_factory=list)
    interpretations: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    contradictions_detected: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    verification_status: str = "not_run"
    verification_verdict: str = ""
    aggregator_model_id: Optional[str] = None


class DecompositionExecutionRecord(BaseModel):
    execution_id: str
    plan: DecompositionPlan
    graph: DecompositionGraph
    subtasks: List[SubtaskSpec] = Field(default_factory=list)
    aggregated_answer: str = ""
    aggregation_summary: AggregationSummary = Field(default_factory=AggregationSummary)
    completed_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    redecomposed_count: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    mode: Literal["mock", "real"] = "real"
    provider: str = "gemini"
    status: Literal["planned", "running", "completed", "partial", "failed", "cancelled"] = "planned"
    error: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None


class DecomposePlanRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    active_doc_id: Optional[str] = None
    use_document_rag: Optional[bool] = None
    mode: Optional[Literal["auto", "mock", "real"]] = None
    provider: Optional[Literal["gemini", "groq"]] = None
    max_tasks: int = Field(default=8, ge=2, le=12)
    max_depth: int = Field(default=2, ge=1, le=3)
    allow_adaptive_redecomposition: bool = True


class DecomposeExecuteRequest(DecomposePlanRequest):
    client_execution_id: Optional[str] = None
    max_total_latency_ms: Optional[int] = None
    max_total_cost_usd: Optional[float] = None
    plan_override: Optional[DecompositionPlan] = None
