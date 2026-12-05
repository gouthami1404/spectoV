export interface FeatureInfluence {
  feature: string;
  contribution: number;
  description: string;
}

export interface ComplexityProfile {
  complexity: number;
  risk: number;
  ml_confidence: number;
  retrieval_prob: number;
  tool_prob: number;
  needs_retrieval: boolean;
  needs_tool: boolean;
  needs_vision: boolean;
  needs_audio: boolean;
  modality: 'text' | 'image' | 'audio';
  tier_hint: 'easy' | 'moderate' | 'hard' | 'high-risk';
  estimator_used: string;
  reasons: string[];
  feature_influences: FeatureInfluence[];
  features: Record<string, any>;
}

export interface GraphNodeSpec {
  id: string;
  node_type: string;
  label: string;
  category: 'system' | 'preprocess' | 'tool' | 'retrieval' | 'model' | 'verifier' | 'control';
  status: 'pending' | 'running' | 'completed' | 'skipped' | 'failed';
  included: boolean;
  reason: string;
  model_id?: string | null;
  error?: string | null;
  compute_budget: Record<string, any>;
  attempt: number;
  metrics?: Record<string, any> | null;
  metadata?: Record<string, any>;
}

export interface GraphEdgeSpec {
  id: string;
  source: string;
  target: string;
  active: boolean;
  is_escalation: boolean;
  label: string;
}

export interface ExecutionGraph {
  graph_id?: string;
  execution_id?: string;
  query_id?: string;
  session_id?: string | null;
  query?: string;
  tier: number;
  tier_label: string;
  nodes: GraphNodeSpec[];
  edges: GraphEdgeSpec[];
  global_budget: Record<string, any>;
  pathway_summary: string;
  utility_scores?: Record<string, number>;
}

export interface NodeExecutionMetric {
  node_id: string;
  name: string;
  node_type: string;
  status: 'completed' | 'failed' | 'skipped';
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  output_snippet: string;
  reason: string;
  attempt: number;
  metadata: Record<string, any>;
}

export interface ConfidenceSignal {
  name: string;
  label: string;
  score: number | null;
  weight: number;
  effective_weight: number;
  active: boolean;
  status?: 'evaluated' | 'not_applicable' | 'unavailable';
  category?: 'execution_confidence' | 'answer_quality' | 'evidence_support' | 'safety_validation';
  is_estimate?: boolean;
  signal_source?: string;
  detail: string;
  details?: Record<string, any>;
}

export interface ConfidenceBreakdown {
  overall_score: number;
  threshold: number;
  passed: boolean;
  score_label?: string;
  is_calibrated?: boolean;
  calibration_note?: string;
  formula_summary?: string;
  dimension_scores?: Record<string, number | null>;
  signals: ConfidenceSignal[];
}

export interface EscalationEvent {
  round_number: number;
  from_tier: number;
  to_tier: number;
  from_label: string;
  to_label: string;
  confidence: number;
  threshold: number;
  reason: string;
}

export interface CandidateModelEvaluation {
  candidate_key: string;
  model_id: string;
  display_name: string;
  tier: 'SMALL' | 'MEDIUM' | 'LARGE' | 'LARGE+VERIFIER';
  evaluated: boolean;
  selected: boolean;
  utility_score?: number | null;
  expected_quality?: number | null;
  cost_penalty?: number | null;
  latency_penalty?: number | null;
  risk_penalty?: number | null;
  reason: string;
}

export interface RetrievedChunkRecord {
  source_type: 'uploaded_document' | 'knowledge_base';
  doc_id?: string | null;
  chunk_id: string;
  page_number?: number | null;
  similarity_score: number;
  retrieved_text: string;
  included_in_prompt: boolean;
  title?: string;
  filename?: string | null;
  session_id?: string | null;
}

export interface RetrievalTelemetry {
  operating_mode?: string;
  rag_status?: string;
  uploaded_doc_rag_active: boolean;
  kb_rag_active: boolean;
  activate_rag: boolean;
  rag_mode: 'none' | 'uploaded_doc' | 'kb' | 'hybrid' | string;
  state: string;
  reason: string;
  session_id?: string | null;
  active_doc_count: number;
  active_doc_ids: string[];
  active_filenames: string[];
  relevant_doc_chunks_found: boolean;
  relevant_kb_chunks_found: boolean;
  evidence_sufficient?: boolean;
  partial_evidence?: boolean;
  missing_query_terms?: string[];
  doc_relevance_threshold?: number;
  total_retrieved_count: number;
  prompt_included_count: number;
  uploaded_chunk_count: number;
  kb_chunk_count: number;
  document_context_included: boolean;
  strict_doc_only: boolean;
  is_overview_query: boolean;
  max_relevance: number;
  source_pages: string[];
  relevance_scores: number[];
  chunks: RetrievedChunkRecord[];
}

export interface ModelCallRecord {
  call_index: number;
  stage: string;
  provider: string;
  configured_model_id: string;
  confirmed_api_model_id?: string | null;
  display_name: string;
  model_tier: string;
  attempt: number;
  tokens_in: number;
  tokens_out: number;
  latency_ms: number;
  cost_usd: number;
  status: 'completed' | 'failed';
  error?: string | null;
}

export interface ExecutedModelStage {
  stage: string;
  model_id: string;
  configured_model_id?: string;
  confirmed_api_model_id?: string | null;
  display_name: string;
  tier: string;
  provider?: string;
  purpose: string;
  attempt: number;
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  status: string;
}

export interface ModelDecisionExplainability {
  actual_model_id: string;
  configured_model_id?: string;
  confirmed_api_model_id?: string | null;
  actual_model_display_name: string;
  selected_tier: string;
  initial_tier?: number;
  initial_tier_label?: string;
  verifier_included_initially?: boolean;
  escalation_triggered?: boolean;
  initial_confidence?: number | null;
  final_confidence?: number | null;
  selection_reason: string;
  predicted_complexity: number;
  ml_confidence: number;
  model_probabilities: Record<string, number>;
  evaluated_candidates: CandidateModelEvaluation[];
  candidate_selection_reasons: Record<string, string>;
  executed_models: ExecutedModelStage[];
  model_calls?: ModelCallRecord[];
  verifier_model?: Record<string, any> | null;
  escalation_model?: Record<string, any> | null;
  correction_info?: Record<string, any> | null;
  actual_latency_ms: number;
  actual_tokens_in: number;
  actual_tokens_out: number;
  actual_total_tokens: number;
  actual_cost_usd: number;
}

export interface RAGDecisionInfo {
  operating_mode?: string;
  rag_status?: string;
  evidence_sufficient?: boolean;
  partial_evidence?: boolean;
  missing_query_terms?: string[];
  doc_relevance_threshold?: number;
  state: string;
  activate_rag: boolean;
  rag_mode: 'none' | 'uploaded_doc' | 'kb' | 'hybrid' | string;
  reason: string;
  session_id?: string | null;
  uploaded_doc_rag_active?: boolean;
  kb_rag_active?: boolean;
  relevant_doc_chunks_found?: boolean;
  relevant_kb_chunks_found?: boolean;
  active_doc_count: number;
  active_doc_ids: string[];
  active_filenames: string[];
  retrieved_doc_ids: string[];
  retrieved_chunk_count: number;
  total_retrieved_count?: number;
  prompt_included_count?: number;
  uploaded_chunk_count?: number;
  kb_chunk_count?: number;
  source_pages: string[];
  relevance_scores: number[];
  max_relevance: number;
  is_overview_query: boolean;
  strict_doc_only: boolean;
  document_context_included: boolean;
  chunks?: RetrievedChunkRecord[];
}

export interface RouteResponse {
  run_id: string;
  query: string;
  mode: 'mock' | 'real';
  provider: string;
  operating_mode?: 'GENERAL_ML_ROUTING' | 'STRICT_DOCUMENT_GROUNDED' | 'EXTERNAL_FALLBACK' | string;
  success: boolean;
  answer: string;
  answer_source_label?: string;
  document_grounded_answer_available?: boolean | null;
  awaiting_external_consent?: boolean;
  external_fallback_available?: boolean;
  external_fallback_declined?: boolean;
  external_answer_used?: boolean;
  why_this_path: string;
  profile: ComplexityProfile;
  graph: ExecutionGraph;
  node_metrics: NodeExecutionMetric[];
  confidence: ConfidenceBreakdown;
  escalations: EscalationEvent[];
  initial_tier?: number;
  initial_tier_label?: string;
  verifier_included_initially?: boolean;
  escalation_triggered?: boolean;
  initial_confidence?: number | null;
  final_confidence?: number | null;
  final_tier: number;
  final_tier_label: string;
  total_latency_ms: number;
  total_cost_usd: number;
  total_tokens_in: number;
  total_tokens_out: number;
  baseline_comparison: {
    baseline_model: string;
    baseline_estimated?: boolean;
    baseline_latency_ms: number;
    baseline_cost_usd: number;
    cost_saved_usd: number;
    cost_saved_pct: number;
    latency_saved_ms: number;
    latency_saved_pct: number;
  };
  model_decision?: ModelDecisionExplainability | null;
  actual_model_id?: string;
  configured_model_id?: string;
  confirmed_api_model_id?: string | null;
  actual_model_display_name?: string;
  selected_tier?: string;
  selection_reason?: string;
  predicted_complexity?: number;
  model_probabilities?: Record<string, number>;
  evaluated_candidates?: CandidateModelEvaluation[];
  candidate_selection_reasons?: Record<string, string>;
  executed_models?: ExecutedModelStage[];
  model_calls?: ModelCallRecord[];
  verifier_model?: Record<string, any> | null;
  escalation_model?: Record<string, any> | null;
  correction_applied?: boolean;
  correction_info?: Record<string, any> | null;
  rag_decision?: RAGDecisionInfo | null;
  retrieval_result?: RetrievalTelemetry | null;
  feedback_rating?: number | null;
  feedback_note?: string | null;
  created_at: string;
}

export interface RuntimeSettings {
  mode: 'auto' | 'mock' | 'real';
  provider: 'gemini' | 'groq';
  estimator_version: 'ml_ensemble';
  confidence_threshold: number;
  max_total_latency_ms: number;
  max_total_cost_usd: number;
  max_escalation_rounds: number;
  confidence_weights: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  active_mode: 'mock' | 'real';
  api_keys_available: { gemini: boolean; groq: boolean };
  models: Record<string, Record<string, string>>;
  pricing: Record<string, any>;
  settings: RuntimeSettings;
  embedding_backend: string;
  ml_eval_metrics: Record<string, number>;
  tier_telemetry: Record<string, Record<string, number>>;
}

export interface UploadedDocumentInfo {
  doc_id: string;
  session_id: string;
  filename: string;
  file_type: 'pdf' | 'image' | 'audio';
  mime_type: string;
  size_bytes: number;
  page_count: number;
  ocr_pages: number[];
  chunk_count: number;
  extraction_method: string;
  preview_text: string;
  status: 'processing' | 'indexed' | 'processed' | 'failed';
  content_hash?: string | null;
  mode: 'mock' | 'real';
  created_at: string;
}

export interface BenchmarkRow {
  id: string;
  category: string;
  query: string;
  nr_tier: number;
  nr_tier_label: string;
  nr_model_id?: string;
  nr_pathway: string;
  nr_latency_ms: number;
  nr_api_latency_ms?: number;
  nr_routing_overhead_ms?: number;
  nr_gemini_calls?: number;
  nr_verified?: boolean;
  stage_timings?: Record<string, number>;
  nr_cost_usd: number;
  nr_tokens_in?: number;
  nr_tokens_out?: number;
  nr_tokens_total?: number;
  nr_confidence: number;
  nr_escalations: number;
  nr_accuracy: number | null;
  nr_success: boolean;
  nr_error?: string | null;
  nr_failure_stage?: string | null;
  nr_http_status?: number | null;
  nr_error_type?: string | null;
  nr_retry_attempts?: number;
  baseline_model_id?: string;
  baseline_latency_ms: number;
  baseline_cost_usd: number;
  baseline_tokens_in?: number;
  baseline_tokens_out?: number;
  baseline_tokens_total?: number;
  baseline_accuracy: number | null;
  baseline_success: boolean;
  baseline_error?: string | null;
  baseline_failure_stage?: string | null;
  baseline_http_status?: number | null;
  baseline_error_type?: string | null;
  baseline_retry_attempts?: number;
  cost_saved_pct: number | null;
  latency_saved_pct: number | null;
}

export interface BenchmarkFailureRecord {
  query_id: string;
  category: string;
  query: string;
  system: string;
  selected_tier: string;
  actual_model_id: string;
  failure_stage: string;
  http_status?: number | null;
  error_type: string;
  error_message: string;
  retry_attempts: number;
  final_status: string;
  incurred_cost_usd?: number;
  elapsed_ms?: number;
}

export interface BenchmarkLatencyStats {
  count: number;
  avg_ms: number;
  median_ms: number;
  p95_ms: number | null;
  min_ms: number | null;
  max_ms: number | null;
}

export interface BenchmarkProgress {
  benchmark_id?: string;
  total_queries: number;
  completed_queries: number;
  neuroroute_completed: number;
  baseline_completed: number;
  failed_queries: number;
  progress_pct: number;
  current_stage: string;
  mode?: 'mock' | 'real';
  provider?: string;
}

export interface BenchmarkResult {
  benchmark_id?: string;
  created_at?: string;
  summary: {
    total_queries: number;
    successful_queries?: number;
    failed_queries?: number;
    paired_evaluated_queries?: number;
    sufficient_comparable_samples?: boolean;
    comparable_status?: string;
    is_partial?: boolean;
    quality_criteria?: string;
    mode: 'mock' | 'real';
    provider?: string;
    estimator_version: string;
    equal_cohort?: {
      query_count: number;
      query_ids: string[];
      sufficient_comparable: boolean;
      status_label: string;
      neuroroute_total_cost_usd: number;
      baseline_total_cost_usd: number;
      neuroroute_avg_cost_usd: number;
      baseline_avg_cost_usd: number;
      cost_reduction_pct: number | null;
      neuroroute_latency: BenchmarkLatencyStats;
      neuroroute_api_avg_ms?: number;
      neuroroute_routing_overhead_ms?: number;
      verification_rate_pct?: number;
      total_gemini_calls?: number;
      baseline_latency: BenchmarkLatencyStats;
      latency_improvement_pct: number | null;
      neuroroute_accuracy_pct: number | null;
      baseline_accuracy_pct: number | null;
      accuracy_delta_pct: number | null;
    };
    full_run?: {
      total_attempted: number;
      neuroroute_successful: number;
      neuroroute_failures: number;
      baseline_successful: number;
      baseline_failures: number;
      neuroroute_total_cost_usd: number;
      baseline_total_cost_usd: number;
      neuroroute_cost_per_attempted_usd: number;
      baseline_cost_per_attempted_usd: number;
      neuroroute_cost_per_successful_usd: number;
      baseline_cost_per_successful_usd: number;
      operational_cost_reduction_pct: number | null;
      neuroroute_latency: BenchmarkLatencyStats;
      baseline_latency: BenchmarkLatencyStats;
      total_retries: number;
      neuroroute_retries: number;
      baseline_retries: number;
    };
    neuroroute: {
      avg_latency_ms: number;
      median_latency_ms?: number;
      p95_latency_ms?: number | null;
      min_latency_ms?: number | null;
      max_latency_ms?: number | null;
      avg_cost_usd: number;
      cost_per_attempted_usd?: number;
      cost_per_successful_usd?: number;
      total_cost_usd: number;
      total_tokens_in?: number;
      total_tokens_out?: number;
      total_tokens?: number;
      accuracy_pct: number | null;
      accuracy_evaluated?: boolean;
      evaluated_queries?: number;
      escalation_rate_pct: number;
      successful?: number;
      failures?: number;
      retry_attempts?: number;
      tier_distribution: Record<string, number>;
    };
    baseline: {
      avg_latency_ms: number;
      median_latency_ms?: number;
      p95_latency_ms?: number | null;
      min_latency_ms?: number | null;
      max_latency_ms?: number | null;
      avg_cost_usd: number;
      cost_per_attempted_usd?: number;
      cost_per_successful_usd?: number;
      total_cost_usd: number;
      total_tokens_in?: number;
      total_tokens_out?: number;
      total_tokens?: number;
      accuracy_pct: number | null;
      accuracy_evaluated?: boolean;
      evaluated_queries?: number;
      successful?: number;
      failures?: number;
      retry_attempts?: number;
    };
    improvements: {
      cost_reduction_pct: number | null;
      latency_reduction_pct: number | null;
      accuracy_delta_pct: number | null;
      operational_cost_reduction_pct?: number | null;
    };
  };
  per_category: Array<{
    category: string;
    count: number;
    paired_count?: number;
    nr_successful?: number;
    baseline_successful?: number;
    nr_avg_latency_ms: number;
    nr_median_latency_ms?: number;
    nr_p95_latency_ms?: number | null;
    nr_api_avg_latency_ms?: number;
    nr_routing_overhead_ms?: number;
    baseline_avg_latency_ms: number;
    baseline_median_latency_ms?: number;
    baseline_p95_latency_ms?: number | null;
    nr_avg_cost_usd: number;
    baseline_avg_cost_usd: number;
    nr_accuracy_pct: number | null;
    baseline_accuracy_pct: number | null;
  }>;
  failures?: BenchmarkFailureRecord[];
  results: BenchmarkRow[];
}
