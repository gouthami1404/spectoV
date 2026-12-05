import React from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  DollarSign,
  Eye,
  FileText,
  GitBranch,
  History,
  Info,
  Layers,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  Split,
  StopCircle,
  Trash2,
  Upload,
  XCircle,
} from 'lucide-react';
import { RuntimeSettings, UploadedDocumentInfo } from '../../types';
import {
  clearSessionUploadsApi,
  deleteUploadedDocApi,
  fetchSessionUploadsApi,
  uploadDocumentApi,
} from '../../api';
import {
  cancelDecompositionApi,
  createDecompositionPlanApi,
  fetchDecompositionHistoryApi,
  fetchDecompositionHistoryItemApi,
  runDecompositionStreamApi,
} from '../../api/decomposition';
import {
  DecompositionExecutionRecord,
  DecompositionGraph as DecompositionGraphData,
  DecompositionGraphNode,
  DecompositionHistorySummary,
  DecompositionPlan,
  SubtaskSpec,
} from '../../types/decomposition';
import { DecompositionGraph } from './DecompositionGraph';

interface Props {
  settings: RuntimeSettings;
  activeMode: 'mock' | 'real';
}

const EXAMPLE_QUERIES = [
  {
    label: 'Complex Multi-Route Business Analysis',
    query:
      'Analyse the growth of a company with revenue rising from $120M in 2022 to $195M in 2025, calculate its overall percentage growth, identify the key performance factors and recommend three strategies to improve its revenue.',
  },
  {
    label: 'Architecture + Trade-offs + Failure Handling',
    query:
      'Design a scalable distributed machine learning inference system, compare synchronous vs asynchronous batching trade-offs, and explain failure handling strategies.',
  },
  {
    label: 'Direct Simple (No Decomposition)',
    query: 'What is NLP?',
  },
  {
    label: 'Direct Calculation (Tool)',
    query: 'Calculate 25 * 48',
  },
];

function statusBadgeCls(status: string): string {
  switch (status) {
    case 'completed':
      return 'bg-[#a2cca8] text-[#241630]';
    case 'running':
      return 'bg-[#f9d67a] text-[#241630]';
    case 'failed':
      return 'bg-[#b42625] text-white';
    case 'redecomposed':
      return 'bg-[#462f5b] text-[#d5d4ff]';
    case 'skipped':
    case 'cancelled':
      return 'bg-[#462f5b]/15 text-[#462f5b] dark:bg-white/10 dark:text-[#d5d4ff]';
    default:
      return 'bg-[#d5d4ff] text-[#462f5b]';
  }
}

export const QueryDecompositionPage: React.FC<Props> = ({ settings, activeMode }) => {
  const [sessionId] = React.useState<string>(() => `decomp-${Math.random().toString(36).slice(2, 10)}`);
  const [query, setQuery] = React.useState('');
  const [loading, setLoading] = React.useState(false);
  const [planningOnly, setPlanningOnly] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const [plan, setPlan] = React.useState<DecompositionPlan | null>(null);
  const [graph, setGraph] = React.useState<DecompositionGraphData | null>(null);
  const [subtasks, setSubtasks] = React.useState<SubtaskSpec[]>([]);
  const [record, setRecord] = React.useState<DecompositionExecutionRecord | null>(null);
  const [activeExecutionId, setActiveExecutionId] = React.useState<string | null>(null);
  const [selectedTaskId, setSelectedTaskId] = React.useState<string | null>(null);

  const [allowAdaptive, setAllowAdaptive] = React.useState(true);
  const [maxTasks, setMaxTasks] = React.useState(8);
  const [maxDepth, setMaxDepth] = React.useState(2);

  // Separate Decomposition History state
  const [showHistory, setShowHistory] = React.useState(false);
  const [historyItems, setHistoryItems] = React.useState<DecompositionHistorySummary[]>([]);
  const [historyLoading, setHistoryLoading] = React.useState(false);

  // Optional compatible document upload state
  const [uploadedDocs, setUploadedDocs] = React.useState<UploadedDocumentInfo[]>([]);
  const [uploadPct, setUploadPct] = React.useState<number | null>(null);
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const abortRef = React.useRef<AbortController | null>(null);

  const loadHistory = React.useCallback(async () => {
    setHistoryLoading(true);
    try {
      const items = await fetchDecompositionHistoryApi(30);
      setHistoryItems(items);
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  React.useEffect(() => {
    loadHistory();
    fetchSessionUploadsApi(sessionId).then(setUploadedDocs).catch(() => {});
  }, [loadHistory, sessionId]);

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setError(null);
    setUploadPct(10);
    try {
      const uploaded = await uploadDocumentApi(files[0], sessionId, settings.mode, (pct) => setUploadPct(pct));
      setUploadedDocs((prev) => [uploaded, ...prev]);
    } catch (err: any) {
      setError(err?.message || 'Document upload failed');
    } finally {
      setUploadPct(null);
    }
  };

  const handlePreviewPlan = async () => {
    if (!query.trim() || loading) return;
    setError(null);
    setPlanningOnly(true);
    setPlan(null);
    setGraph(null);
    setSubtasks([]);
    setSelectedTaskId(null);
    setRecord(null);
    try {
      const p = await createDecompositionPlanApi({
        query: query.trim(),
        session_id: sessionId,
        active_doc_id: uploadedDocs[0]?.doc_id ?? null,
        use_document_rag: uploadedDocs.length > 0 ? true : null,
        mode: settings.mode,
        provider: settings.provider,
        max_tasks: maxTasks,
        max_depth: maxDepth,
        allow_adaptive_redecomposition: allowAdaptive,
      });
      setPlan(p);
      setSubtasks(p.subtasks);
      setSelectedTaskId(p.subtasks[0]?.task_id ?? null);
      // Build initial preview graph locally from plan
      setGraph({
        nodes: [
          { id: 'origin_query', node_type: 'origin', label: 'Original Query', status: 'completed', latency_ms: 0, cost_usd: 0, depth: 0, is_parallel: false, is_redecomposed: false, reason: p.query },
          { id: 'decomp_decision', node_type: 'decision', label: p.should_decompose ? 'Decomposer' : 'Direct Router', status: 'completed', model_id: p.planner_model_id, latency_ms: p.planning_latency_ms, cost_usd: p.planning_cost_usd, depth: 0, is_parallel: false, is_redecomposed: false, reason: p.decision_reason },
          ...p.subtasks.map((t) => ({
            id: t.task_id,
            node_type: t.task_type,
            label: t.title,
            status: t.status,
            task_id: t.task_id,
            parent_task_id: t.parent_task_id,
            assigned_pathway: t.assigned_pathway,
            model_id: t.configured_model_id,
            latency_ms: t.latency_ms,
            cost_usd: t.cost_usd,
            depth: t.depth,
            is_parallel: t.can_run_parallel,
            is_redecomposed: false,
            reason: t.selection_reason,
          })),
          { id: 'result_aggregation', node_type: 'aggregation', label: 'Result Aggregation', status: 'pending', latency_ms: 0, cost_usd: 0, depth: 0, is_parallel: false, is_redecomposed: false, reason: 'Pending subtask completion.' },
          { id: 'final_answer', node_type: 'output', label: 'Final Answer', status: 'pending', latency_ms: 0, cost_usd: 0, depth: 0, is_parallel: false, is_redecomposed: false, reason: 'Pending aggregation.' },
        ],
        edges: [
          { id: 'e-origin-decision', source: 'origin_query', target: 'decomp_decision', edge_type: 'flow', label: '' },
          ...p.subtasks.filter((t) => t.depends_on.length === 0).map((t) => ({
            id: `e-dec-${t.task_id}`,
            source: 'decomp_decision',
            target: t.task_id,
            edge_type: (t.can_run_parallel ? 'parallel' : 'flow') as 'parallel' | 'flow',
            label: '',
          })),
          ...p.dependency_edges.map((d) => ({
            id: `e-dep-${d.source}-${d.target}`,
            source: d.source,
            target: d.target,
            edge_type: 'dependency' as const,
            label: '',
          })),
          ...p.subtasks
            .filter((t) => !p.dependency_edges.some((d) => d.source === t.task_id))
            .map((t) => ({
              id: `e-agg-${t.task_id}`,
              source: t.task_id,
              target: 'result_aggregation',
              edge_type: 'aggregate' as const,
              label: '',
            })),
          { id: 'e-agg-final', source: 'result_aggregation', target: 'final_answer', edge_type: 'flow', label: '' },
        ],
      });
    } catch (err: any) {
      setError(err?.message || 'Failed to generate decomposition plan');
    } finally {
      setPlanningOnly(false);
    }
  };

  const handleExecute = async () => {
    if (!query.trim() || loading) return;
    if (abortRef.current) abortRef.current.abort();
    const ac = new AbortController();
    abortRef.current = ac;

    const execId = `dec-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
    setActiveExecutionId(execId);
    setLoading(true);
    setError(null);
    setPlan(null);
    setGraph(null);
    setSubtasks([]);
    setSelectedTaskId(null);
    setRecord(null);

    try {
      const finalRec = await runDecompositionStreamApi(
        {
          query: query.trim(),
          session_id: sessionId,
          active_doc_id: uploadedDocs[0]?.doc_id ?? null,
          use_document_rag: uploadedDocs.length > 0 ? true : null,
          mode: settings.mode,
          provider: settings.provider,
          max_tasks: maxTasks,
          max_depth: maxDepth,
          allow_adaptive_redecomposition: allowAdaptive,
          client_execution_id: execId,
          max_total_latency_ms: settings.max_total_latency_ms,
          max_total_cost_usd: settings.max_total_cost_usd,
        },
        (evType, data) => {
          if (evType === 'plan_ready') {
            setPlan(data.plan);
            setSubtasks(data.plan.subtasks || []);
            setGraph(data.graph);
            setSelectedTaskId(data.plan.subtasks?.[0]?.task_id ?? null);
          } else if (evType === 'task_started' || evType === 'task_completed' || evType === 'task_failed') {
            if (data.graph) setGraph(data.graph);
            if (data.task) {
              setSubtasks((prev) => prev.map((t) => (t.task_id === data.task.task_id ? data.task : t)));
            }
          } else if (evType === 'task_redecomposed') {
            if (data.graph) setGraph(data.graph);
            setSubtasks((prev) => {
              const updated = prev.map((t) => (t.task_id === data.parent.task_id ? data.parent : t));
              const existingIds = new Set(updated.map((t) => t.task_id));
              const additions = (data.children || []).filter((c: SubtaskSpec) => !existingIds.has(c.task_id));
              return [...updated, ...additions];
            });
          } else if (evType === 'aggregation_started') {
            if (data.graph) setGraph(data.graph);
          } else if (evType === 'error') {
            setError(data.message || 'Decomposition execution failed');
            if (data.record?.plan && data.record.plan.validated === false) {
              setPlan(null);
              setSubtasks([]);
              setGraph(null);
            }
          } else if (evType === 'final_result' && data.record) {
            const rec = data.record as DecompositionExecutionRecord;
            if (rec.plan && rec.plan.validated === false) {
              setError(rec.error || rec.plan.decision_reason || 'Decomposition planning failed');
              setPlan(null);
              setSubtasks([]);
              setGraph(null);
              setRecord(null);
            } else {
              if (rec.status === 'failed' && rec.error) {
                setError(rec.error);
              }
              setRecord(rec);
              setPlan(rec.plan);
              setSubtasks(rec.subtasks);
              setGraph(rec.graph);
            }
          }
        },
        ac.signal
      );
      if (finalRec.plan && finalRec.plan.validated === false) {
        setError(finalRec.error || finalRec.plan.decision_reason || 'Decomposition planning failed');
      } else {
        if (finalRec.status === 'failed' && finalRec.error) {
          setError(finalRec.error);
        }
        setRecord(finalRec);
      }
      loadHistory();
    } catch (err: any) {
      if (err?.name !== 'AbortError') {
        setError(err?.message || 'Execution failed');
      }
    } finally {
      setLoading(false);
      setActiveExecutionId(null);
    }
  };

  const handleCancel = async () => {
    if (activeExecutionId) {
      await cancelDecompositionApi(activeExecutionId).catch(() => {});
    }
    if (abortRef.current) {
      abortRef.current.abort();
    }
    setLoading(false);
  };

  const handleClear = () => {
    setQuery('');
    setPlan(null);
    setGraph(null);
    setSubtasks([]);
    setRecord(null);
    setSelectedTaskId(null);
    setError(null);
  };

  const handleOpenHistory = async (execId: string) => {
    setError(null);
    try {
      const loaded = await fetchDecompositionHistoryItemApi(execId);
      setRecord(loaded);
      setPlan(loaded.plan);
      setSubtasks(loaded.subtasks);
      setGraph(loaded.graph);
      setQuery(loaded.plan.query);
      setSelectedTaskId(loaded.subtasks[0]?.task_id ?? null);
      setShowHistory(false);
    } catch (err: any) {
      setError(err?.message || 'Failed to load execution history item');
    }
  };

  const selectedTask = subtasks.find((t) => t.task_id === selectedTaskId) ?? null;

  return (
    <div className="space-y-6">
      {/* A. Header */}
      <div className="nr-animate-in flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#462f5b] text-[#d5d4ff] shadow-sm">
              <GitBranch className="h-5 w-5" />
            </span>
            <h2 className="text-lg font-extrabold tracking-tight text-[#462f5b] dark:text-white">
              Intelligent Query Decomposition
            </h2>
          </div>
          <p className="text-xs text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
            Breaks complex multi-step requests into a validated NetworkX DAG, routes each subtask independently via ML &amp; Utility Optimization, executes parallel &amp; sequential branches, supports Adaptive Re-Decomposition, and synthesizes a verified final report.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`rounded-full px-3 py-1 text-[11px] font-bold ${
              activeMode === 'real' ? 'bg-[#a2cca8] text-[#241630]' : 'bg-[#f9d67a] text-[#462f5b]'
            }`}
          >
            {activeMode === 'real' ? `REAL API (${settings.provider.toUpperCase()})` : 'MOCK MODE'}
          </span>
          <button
            type="button"
            onClick={() => {
              setShowHistory((v) => !v);
              if (!showHistory) loadHistory();
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#462f5b]/25 bg-[#d5d4ff]/45 px-3 py-1.5 text-xs font-bold text-[#462f5b] transition hover:bg-[#d5d4ff] dark:border-[#d5d4ff]/25 dark:bg-[#1a1124] dark:text-[#d5d4ff]"
          >
            <History className="h-3.5 w-3.5" />
            Decomposition History ({historyItems.length})
          </button>
        </div>
      </div>

      {/* Optional History Drawer / Panel */}
      {showHistory && (
        <div className="nr-animate-in rounded-2xl border border-[#462f5b]/20 bg-white/95 p-4 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
              Saved Query Decomposition Executions
            </h3>
            <button
              type="button"
              onClick={() => setShowHistory(false)}
              className="text-xs font-semibold text-[#462f5b]/70 hover:text-[#462f5b] dark:text-[#d5d4ff]/70"
            >
              Close
            </button>
          </div>
          {historyLoading ? (
            <div className="py-4 text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Loading decomposition history...</div>
          ) : historyItems.length === 0 ? (
            <div className="py-4 text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
              No decomposition runs recorded yet. Execute a query to persist its full DAG and outputs.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {historyItems.map((h) => (
                <button
                  key={h.execution_id}
                  type="button"
                  onClick={() => handleOpenHistory(h.execution_id)}
                  className="flex flex-col items-start gap-1.5 rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 text-left transition hover:border-[#462f5b]/45 hover:bg-[#d5d4ff]/40 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124] dark:hover:border-[#d5d4ff]/40"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusBadgeCls(h.status)}`}>
                      {h.status}
                    </span>
                    <span className="font-mono text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                      {h.execution_strategy} · {h.subtask_count} task(s)
                    </span>
                  </div>
                  <div className="line-clamp-2 text-xs font-semibold text-[#241630] dark:text-white">{h.query}</div>
                  <div className="flex flex-wrap gap-3 font-mono text-[10px] text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                    <span>{Math.round(h.total_latency_ms)} ms</span>
                    <span>${h.total_cost_usd.toFixed(6)}</span>
                    <span>{h.completed_count}/{h.subtask_count} done</span>
                    {h.redecomposed_count > 0 && <span>{h.redecomposed_count} split</span>}
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* B. Query Input & Safeguard Controls */}
      <div className="nr-animate-in rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730] space-y-4">
        <div className="flex flex-wrap gap-2">
          {EXAMPLE_QUERIES.map((ex) => (
            <button
              key={ex.label}
              type="button"
              onClick={() => setQuery(ex.query)}
              className="rounded-full border border-[#462f5b]/20 bg-[#d5d4ff]/35 px-3 py-1 text-[11px] font-semibold text-[#462f5b] transition hover:bg-[#462f5b] hover:text-white dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-[#d5d4ff] dark:hover:bg-[#d5d4ff] dark:hover:text-[#241630]"
            >
              {ex.label}
            </button>
          ))}
        </div>

        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          rows={3}
          placeholder="Enter a complex multi-step query (or a simple query to verify NeuroRoute skips unnecessary decomposition)..."
          className="w-full rounded-xl border border-[#462f5b]/25 bg-[#f8f7ff] p-3.5 text-sm text-[#241630] placeholder-[#462f5b]/50 focus:border-[#462f5b] focus:outline-none dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-white dark:placeholder-[#d5d4ff]/45"
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="inline-flex items-center gap-1.5 font-semibold text-[#462f5b] dark:text-[#d5d4ff]">
              <input
                type="checkbox"
                checked={allowAdaptive}
                onChange={(e) => setAllowAdaptive(e.target.checked)}
                className="rounded border-[#462f5b]"
              />
              Adaptive Re-Decomposition
            </label>
            <label className="inline-flex items-center gap-1.5 text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
              Max Tasks:
              <select
                value={maxTasks}
                onChange={(e) => setMaxTasks(Number(e.target.value))}
                className="rounded-lg border border-[#462f5b]/25 bg-white px-2 py-1 font-mono text-xs dark:bg-[#1a1124]"
              >
                {[4, 6, 8, 10, 12].map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </label>
            <label className="inline-flex items-center gap-1.5 text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
              Max Depth:
              <select
                value={maxDepth}
                onChange={(e) => setMaxDepth(Number(e.target.value))}
                className="rounded-lg border border-[#462f5b]/25 bg-white px-2 py-1 font-mono text-xs dark:bg-[#1a1124]"
              >
                {[1, 2, 3].map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </label>

            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,image/*,audio/*"
              className="hidden"
              onChange={(e) => handleFileUpload(e.target.files)}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#462f5b]/25 bg-[#d5d4ff]/30 px-2.5 py-1 text-xs font-semibold text-[#462f5b] hover:bg-[#d5d4ff]/60 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-[#d5d4ff]"
            >
              <Upload className="h-3.5 w-3.5" />
              {uploadPct !== null ? `Uploading ${uploadPct}%` : 'Attach Doc'}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleClear}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#462f5b]/25 px-3 py-2 text-xs font-semibold text-[#462f5b] hover:bg-[#d5d4ff]/35 disabled:opacity-50 dark:border-[#d5d4ff]/20 dark:text-[#d5d4ff]"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear
            </button>
            <button
              type="button"
              onClick={handlePreviewPlan}
              disabled={loading || planningOnly || !query.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#462f5b] bg-[#d5d4ff]/50 px-3.5 py-2 text-xs font-bold text-[#462f5b] transition hover:bg-[#d5d4ff] disabled:opacity-50 dark:border-[#d5d4ff]/40 dark:bg-[#1a1124] dark:text-[#d5d4ff]"
            >
              {planningOnly ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Eye className="h-3.5 w-3.5" />}
              Preview Plan
            </button>
            {loading ? (
              <button
                type="button"
                onClick={handleCancel}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#b42625] px-4 py-2 text-xs font-bold text-white shadow-sm transition hover:bg-[#961d1c]"
              >
                <StopCircle className="h-4 w-4" />
                Cancel Execution
              </button>
            ) : (
              <button
                type="button"
                onClick={handleExecute}
                disabled={!query.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#462f5b] px-4 py-2 text-xs font-bold text-white shadow-sm transition hover:bg-[#352246] disabled:opacity-50"
              >
                <Play className="h-4 w-4 text-[#f9d67a]" />
                Decompose &amp; Execute
              </button>
            )}
          </div>
        </div>

        {uploadedDocs.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 border-t border-[#462f5b]/10 pt-2.5 text-xs">
            <span className="font-semibold text-[#462f5b] dark:text-[#d5d4ff]">Active Session Docs:</span>
            {uploadedDocs.map((d) => (
              <span
                key={d.doc_id}
                className="inline-flex items-center gap-1.5 rounded-full border border-[#a2cca8] bg-[#a2cca8]/25 px-2.5 py-0.5 font-medium text-[#241630] dark:text-[#a2cca8]"
              >
                <FileText className="h-3 w-3" />
                {d.filename}
                <button
                  type="button"
                  onClick={() => {
                    deleteUploadedDocApi(d.doc_id).then(() =>
                      setUploadedDocs((prev) => prev.filter((x) => x.doc_id !== d.doc_id))
                    );
                  }}
                  className="text-[#b42625] hover:opacity-75"
                >
                  ×
                </button>
              </span>
            ))}
            <button
              type="button"
              onClick={() => clearSessionUploadsApi(sessionId).then(() => setUploadedDocs([]))}
              className="text-[11px] font-semibold text-[#b42625] hover:underline"
            >
              Clear All
            </button>
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-[#b42625] bg-[#b42625]/10 px-3.5 py-2.5 text-xs font-semibold text-[#b42625] dark:text-[#ffb4b3]">
            {error}
          </div>
        )}
      </div>

      {/* C. Query Intelligence Panel */}
      {plan && (
        <div className="nr-animate-in rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730] space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
              Query Intelligence &amp; Decomposition Decision
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`rounded-full px-3 py-0.5 text-[11px] font-bold ${
                  !plan.validated
                    ? 'bg-[#b42625] text-white'
                    : plan.should_decompose
                    ? 'bg-[#462f5b] text-[#f9d67a]'
                    : 'bg-[#a2cca8] text-[#241630]'
                }`}
              >
                {!plan.validated
                  ? 'PLANNING FAILED'
                  : plan.should_decompose
                  ? 'DECOMPOSED EXECUTION'
                  : 'DIRECT EXECUTION (NO DECOMPOSITION)'}
              </span>
              <span className="rounded-full border border-[#462f5b]/25 bg-[#d5d4ff]/45 px-2.5 py-0.5 font-mono text-[11px] font-bold text-[#462f5b] dark:bg-[#1a1124] dark:text-[#d5d4ff]">
                Strategy: {plan.execution_strategy}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:bg-[#1a1124]">
              <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">ML Complexity</div>
              <div className="font-mono text-base font-extrabold text-[#462f5b] dark:text-white">
                {plan.predicted_complexity.toFixed(2)} ({plan.ml_tier_hint})
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:bg-[#1a1124]">
              <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Predicted Risk</div>
              <div className={`font-mono text-base font-extrabold ${plan.predicted_risk >= 0.6 ? 'text-[#b42625]' : 'text-[#462f5b] dark:text-[#a2cca8]'}`}>
                {plan.predicted_risk.toFixed(2)}
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:bg-[#1a1124]">
              <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Subtasks</div>
              <div className="font-mono text-base font-extrabold text-[#462f5b] dark:text-white">
                {subtasks.length}
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:bg-[#1a1124]">
              <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Dependencies</div>
              <div className="font-mono text-base font-extrabold text-[#462f5b] dark:text-white">
                {plan.dependency_edges.length}
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:bg-[#1a1124]">
              <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Parallel Waves</div>
              <div className="font-mono text-base font-extrabold text-[#462f5b] dark:text-white">
                {plan.parallel_groups.length}
              </div>
            </div>
          </div>

          <p className="rounded-xl border border-[#462f5b]/15 bg-[#f8f7ff] px-3.5 py-2.5 text-xs text-[#241630] dark:border-[#d5d4ff]/15 dark:bg-[#1a1124] dark:text-[#f3f2ff]">
            <strong className="text-[#462f5b] dark:text-[#d5d4ff]">Decision Rationale: </strong>
            {plan.decision_reason}
          </p>
        </div>
      )}

      {/* E. Execution Graph + F. Task Inspector */}
      {(graph || subtasks.length > 0) && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
          <div className="lg:col-span-2 space-y-2.5">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                Multi-Route Execution DAG (Click any task node to inspect)
              </h3>
              {record && (
                <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold uppercase ${statusBadgeCls(record.status)}`}>
                  {record.status}
                </span>
              )}
            </div>
            <DecompositionGraph
              graph={graph}
              selectedNodeId={selectedTaskId}
              onSelectNode={(n: DecompositionGraphNode) => {
                if (n.task_id) setSelectedTaskId(n.task_id);
              }}
            />
          </div>

          {/* F. Task Inspector */}
          <div className="rounded-2xl border border-[#462f5b]/20 bg-white/95 p-4 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730] space-y-3">
            <div className="flex items-center gap-2 border-b border-[#462f5b]/15 pb-2.5">
              <Info className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
              <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Task Inspector</h3>
            </div>
            {!selectedTask ? (
              <p className="text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                Click any task node in the execution graph or Task Breakdown table to inspect its ML predictions, optimizer selection, dependencies, model ID, and output.
              </p>
            ) : (
              <div className="space-y-2.5 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-bold text-[#462f5b] dark:text-white">
                    [{selectedTask.task_id}] {selectedTask.title}
                  </span>
                  <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusBadgeCls(selectedTask.status)}`}>
                    {selectedTask.status}
                  </span>
                </div>

                <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:bg-[#1a1124]">
                  <div className="text-[10px] font-bold uppercase text-[#462f5b] dark:text-[#d5d4ff]">Full Task Description</div>
                  <p className="mt-0.5 text-[#241630] dark:text-[#f3f2ff]">{selectedTask.description}</p>
                </div>

                {selectedTask.redecomposed_reason && (
                  <div className="rounded-xl border border-[#462f5b] bg-[#462f5b]/10 p-2.5 text-[#462f5b] dark:text-[#d5d4ff]">
                    <div className="flex items-center gap-1 text-[10px] font-bold uppercase">
                      <Split className="h-3 w-3" /> Adaptive Re-Decomposition
                    </div>
                    <p className="mt-0.5">{selectedTask.redecomposed_reason}</p>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">ML Predicted</div>
                    <div className="font-bold">{selectedTask.ml_tier_hint} ({selectedTask.complexity.toFixed(2)})</div>
                  </div>
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Assigned Pathway</div>
                    <div className="font-bold uppercase">{selectedTask.assigned_pathway}</div>
                  </div>
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Measured Latency</div>
                    <div className="font-bold">{Math.round(selectedTask.latency_ms)} ms</div>
                  </div>
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Actual Cost</div>
                    <div className="font-bold">${selectedTask.cost_usd.toFixed(6)}</div>
                  </div>
                </div>

                <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 font-mono text-[11px] dark:bg-[#1a1124]">
                  <div><span className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Configured Model ID: </span><strong>{selectedTask.configured_model_id || '—'}</strong></div>
                  {selectedTask.confirmed_api_model_id && (
                    <div><span className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Confirmed API ID: </span><strong>{selectedTask.confirmed_api_model_id}</strong></div>
                  )}
                  <div><span className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Tokens (in/out): </span><strong>{selectedTask.tokens_in} / {selectedTask.tokens_out}</strong></div>
                </div>

                <div className="rounded-lg border border-[#462f5b]/15 bg-[#f8f7ff] p-2.5 text-[11px] dark:bg-[#1a1124] space-y-1">
                  <div><strong>Why Generated:</strong> {selectedTask.generation_reason}</div>
                  <div><strong>Dependencies:</strong> {selectedTask.depends_on.length > 0 ? selectedTask.depends_on.join(', ') : 'None (parallel ready)'} — {selectedTask.dependency_reason}</div>
                  <div><strong>Why Selected:</strong> {selectedTask.selection_reason}</div>
                </div>

                {selectedTask.candidate_evaluations?.length > 0 && (
                  <div className="space-y-1">
                    <div className="text-[10px] font-bold uppercase text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                      Optimizer Candidate Scores
                    </div>
                    {selectedTask.candidate_evaluations.map((c) => (
                      <div
                        key={c.candidate_key}
                        className={`flex items-center justify-between rounded px-2 py-1 font-mono text-[10px] ${
                          c.selected ? 'border border-[#a2cca8] bg-[#a2cca8]/25 font-bold' : 'bg-[#d5d4ff]/20 dark:bg-[#1a1124]'
                        }`}
                      >
                        <span className="truncate pr-2">{c.display_name}</span>
                        <span>U={Number(c.utility_score ?? 0).toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                )}

                {selectedTask.error && (
                  <div className="rounded-lg border border-[#b42625] bg-[#b42625]/10 p-2 text-[11px] text-[#b42625] dark:text-[#ffb4b3]">
                    <strong>Error:</strong> {selectedTask.error}
                  </div>
                )}

                {selectedTask.output_text && (
                  <div className="rounded-lg border border-[#462f5b]/15 p-2.5 dark:border-[#d5d4ff]/15">
                    <div className="mb-1 text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Task Output</div>
                    <div className="max-h-48 overflow-y-auto whitespace-pre-wrap text-[11px] text-[#241630] dark:text-[#f3f2ff]">
                      {selectedTask.output_text}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* D. Task Breakdown Panel */}
      {subtasks.length > 0 && (
        <div className="nr-animate-in rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
            Subtask Breakdown &amp; Independent Model Assignment
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#462f5b]/15 text-[11px] uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                  <th className="py-2 pr-3">Task ID</th>
                  <th className="py-2 pr-3">Description</th>
                  <th className="py-2 pr-3">Type</th>
                  <th className="py-2 pr-3">Complexity</th>
                  <th className="py-2 pr-3">Assigned Pathway</th>
                  <th className="py-2 pr-3">Actual Model ID</th>
                  <th className="py-2 pr-3">Dependencies</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#462f5b]/10 dark:divide-[#d5d4ff]/10">
                {subtasks.map((t) => (
                  <tr
                    key={t.task_id}
                    onClick={() => setSelectedTaskId(t.task_id)}
                    className={`cursor-pointer transition hover:bg-[#d5d4ff]/25 dark:hover:bg-[#1a1124] ${
                      selectedTaskId === t.task_id ? 'bg-[#d5d4ff]/40 dark:bg-[#462f5b]/40' : ''
                    }`}
                  >
                    <td className="py-2.5 pr-3 font-mono font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                      {t.task_id}
                      {t.parent_task_id && (
                        <span className="ml-1 rounded bg-[#f9d67a] px-1 text-[9px] text-[#241630]">
                          sub:{t.parent_task_id}
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-3 max-w-xs">
                      <div className="font-semibold text-[#241630] dark:text-white">{t.title}</div>
                      <div className="line-clamp-1 text-[11px] text-[#462f5b]/75 dark:text-[#d5d4ff]/70">{t.description}</div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono uppercase">{t.task_type}</td>
                    <td className="py-2.5 pr-3 font-mono">{t.complexity.toFixed(2)}</td>
                    <td className="py-2.5 pr-3 font-semibold">{t.display_name || t.assigned_pathway}</td>
                    <td className="py-2.5 pr-3 font-mono text-[11px]">{t.configured_model_id}</td>
                    <td className="py-2.5 pr-3 font-mono text-[11px]">
                      {t.depends_on.length > 0 ? t.depends_on.join(', ') : 'Parallel'}
                    </td>
                    <td className="py-2.5">
                      <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${statusBadgeCls(t.status)}`}>
                        {t.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* G. Final Result Panel */}
      {record && (
        <div className="nr-animate-in rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#462f5b] dark:text-[#f9d67a]" />
              <h3 className="text-sm font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                Aggregated Final Result
              </h3>
            </div>
            <span className="rounded-full border border-[#a2cca8] bg-[#a2cca8]/25 px-3 py-0.5 font-mono text-[11px] font-bold text-[#241630] dark:text-[#a2cca8]">
              Verification: {record.aggregation_summary.verification_status}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 dark:bg-[#1a1124]">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                <CheckCircle2 className="h-3 w-3 text-[#2f6f3b]" /> Tasks Summary
              </div>
              <div className="mt-0.5 font-mono text-xs font-bold">
                {record.completed_count} done · {record.failed_count} failed · {record.skipped_count} skipped
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 dark:bg-[#1a1124]">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                <Clock className="h-3 w-3" /> Total Time
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold">{Math.round(record.total_latency_ms)} ms</div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 dark:bg-[#1a1124]">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                <DollarSign className="h-3 w-3" /> Actual API Cost
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold">${record.total_cost_usd.toFixed(6)}</div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 dark:bg-[#1a1124]">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                <Cpu className="h-3 w-3" /> Total Tokens
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold">
                {record.total_tokens_in} in / {record.total_tokens_out} out
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 dark:bg-[#1a1124]">
              <div className="flex items-center gap-1 text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                <Layers className="h-3 w-3" /> Re-Decomposed
              </div>
              <div className="mt-0.5 font-mono text-sm font-bold">{record.redecomposed_count} split(s)</div>
            </div>
          </div>

          {record.aggregation_summary.limitations.length > 0 && (
            <div className="rounded-xl border border-[#f9d67a] bg-[#f9d67a]/25 p-3 text-xs text-[#241630] dark:bg-[#f9d67a]/15 dark:text-[#f9d67a]">
              <div className="mb-1 flex items-center gap-1.5 font-bold">
                <AlertTriangle className="h-4 w-4" /> Evidence &amp; Task Limitations
              </div>
              <ul className="list-disc pl-5 space-y-0.5">
                {record.aggregation_summary.limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="whitespace-pre-wrap rounded-xl border border-[#462f5b]/15 bg-[#f8f7ff] p-4 text-sm leading-relaxed text-[#241630] dark:border-[#d5d4ff]/15 dark:bg-[#1a1124] dark:text-[#f3f2ff]">
            {record.aggregated_answer}
          </div>

          {record.aggregation_summary.verification_verdict && (
            <div className="flex items-start gap-2 rounded-xl border border-[#a2cca8] bg-[#a2cca8]/20 p-3 text-xs text-[#241630] dark:text-[#a2cca8]">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <strong>Verification Check: </strong>
                {record.aggregation_summary.verification_verdict}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
