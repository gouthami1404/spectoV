export type TaskType =
  | 'retrieval'
  | 'calculation'
  | 'analysis'
  | 'reasoning'
  | 'verification'
  | 'synthesis'
  | 'general';

export type TaskStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'failed'
  | 'skipped'
  | 'redecomposed'
  | 'cancelled';

export interface CandidateEvaluation {
  candidate_key: string;
  model_id: string;
  display_name: string;
  tier: string;
  evaluated: boolean;
  selected: boolean;
  utility_score?: number | null;
  expected_quality?: number | null;
  cost_penalty?: number | null;
  latency_penalty?: number | null;
  risk_penalty?: number | null;
  reason: string;
}

export interface SubtaskSpec {
  task_id: string;
  parent_task_id?: string | null;
  depth: number;
  title: string;
  description: string;
  task_type: TaskType;
  depends_on: string[];
  required_information: string;
  expected_output: string;
  generation_reason: string;
  dependency_reason: string;
  can_run_parallel: boolean;
  complexity: number;
  risk: number;
  ml_tier_hint: string;
  ml_confidence: number;
  retrieval_prob: number;
  tool_prob: number;
  needs_retrieval: boolean;
  needs_tool: boolean;
  assigned_pathway: 'small' | 'medium' | 'large' | 'verifier' | 'retrieval' | 'tool';
  assigned_tier_label: string;
  configured_model_id: string;
  confirmed_api_model_id?: string | null;
  display_name: string;
  selection_reason: string;
  candidate_evaluations: CandidateEvaluation[];
  status: TaskStatus;
  output_text: string;
  output_snippet: string;
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  verification_status?: string | null;
  verification_verdict?: string | null;
  error?: string | null;
  redecomposed_reason?: string | null;
  child_task_ids: string[];
  started_at?: string | null;
  completed_at?: string | null;
  metadata?: Record<string, any>;
}

export interface DecompositionPlan {
  plan_id: string;
  query: string;
  session_id?: string | null;
  main_objective: string;
  should_decompose: boolean;
  decision_reason: string;
  execution_strategy: 'direct' | 'parallel_dag' | 'sequential_dag' | 'hybrid_dag';
  predicted_complexity: number;
  predicted_risk: number;
  ml_tier_hint: string;
  ml_confidence: number;
  subtasks: SubtaskSpec[];
  dependency_edges: Array<{ source: string; target: string }>;
  parallel_groups: string[][];
  max_depth: number;
  max_tasks: number;
  validated: boolean;
  validation_errors: string[];
  planning_latency_ms: number;
  planning_cost_usd: number;
  planning_tokens_in: number;
  planning_tokens_out: number;
  planner_model_id?: string | null;
}

export interface DecompositionGraphNode {
  id: string;
  node_type: string;
  label: string;
  status: TaskStatus;
  task_id?: string | null;
  parent_task_id?: string | null;
  assigned_pathway?: string | null;
  model_id?: string | null;
  latency_ms: number;
  cost_usd: number;
  depth: number;
  is_parallel: boolean;
  is_redecomposed: boolean;
  reason: string;
}

export interface DecompositionGraphEdge {
  id: string;
  source: string;
  target: string;
  edge_type: 'flow' | 'dependency' | 'parallel' | 'redecompose' | 'aggregate';
  label: string;
}

export interface DecompositionGraph {
  nodes: DecompositionGraphNode[];
  edges: DecompositionGraphEdge[];
}

export interface AggregationSummary {
  verified_facts: string[];
  calculations: string[];
  interpretations: string[];
  recommendations: string[];
  contradictions_detected: string[];
  limitations: string[];
  verification_status: string;
  verification_verdict: string;
  aggregator_model_id?: string | null;
}

export interface DecompositionExecutionRecord {
  execution_id: string;
  plan: DecompositionPlan;
  graph: DecompositionGraph;
  subtasks: SubtaskSpec[];
  aggregated_answer: string;
  aggregation_summary: AggregationSummary;
  completed_count: number;
  failed_count: number;
  skipped_count: number;
  redecomposed_count: number;
  total_latency_ms: number;
  total_cost_usd: number;
  total_tokens_in: number;
  total_tokens_out: number;
  mode: 'mock' | 'real';
  provider: string;
  status: 'planned' | 'running' | 'completed' | 'partial' | 'failed' | 'cancelled';
  error?: string | null;
  created_at: string;
  completed_at?: string | null;
}

export interface DecompositionHistorySummary {
  execution_id: string;
  created_at: string;
  completed_at?: string | null;
  query: string;
  session_id?: string | null;
  should_decompose: boolean;
  execution_strategy: string;
  mode: string;
  provider: string;
  status: string;
  subtask_count: number;
  completed_count: number;
  failed_count: number;
  redecomposed_count: number;
  total_latency_ms: number;
  total_cost_usd: number;
  total_tokens_in: number;
  total_tokens_out: number;
}
