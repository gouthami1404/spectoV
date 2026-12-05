import React from 'react';
import { RefreshCw, ChevronDown, ChevronRight, Sparkles, CheckCircle2, BarChart3 } from 'lucide-react';
import { fetchBenchmarksApi, fetchHistoryApi, retrainEstimatorApi } from '../api';
import { BenchmarkResult, RouteResponse } from '../types';
import { PathGraph } from './PathGraph';

export const HistoryPage: React.FC = () => {
  const [runs, setRuns] = React.useState<RouteResponse[]>([]);
  const [benchmarks, setBenchmarks] = React.useState<BenchmarkResult[]>([]);
  const [tierTelemetry, setTierTelemetry] = React.useState<Record<string, Record<string, number>>>({});
  const [loading, setLoading] = React.useState(true);
  const [expandedId, setExpandedId] = React.useState<string | null>(null);
  const [expandedBenchId, setExpandedBenchId] = React.useState<string | null>(null);
  const [retrainLoading, setRetrainLoading] = React.useState(false);
  const [retrainResult, setRetrainResult] = React.useState<any>(null);

  const loadHistory = async () => {
    setLoading(true);
    try {
      const [histRes, benchRes] = await Promise.all([
        fetchHistoryApi(),
        fetchBenchmarksApi().catch(() => ({ count: 0, benchmarks: [] })),
      ]);
      setRuns(histRes.runs);
      setTierTelemetry(histRes.tier_telemetry || {});
      setBenchmarks(benchRes.benchmarks || []);
    } finally {
      setLoading(false);
    }
  };

  React.useEffect(() => {
    loadHistory();
  }, []);

  const handleRetrain = async () => {
    setRetrainLoading(true);
    try {
      const res = await retrainEstimatorApi();
      setRetrainResult(res);
    } finally {
      setRetrainLoading(false);
    }
  };

  return (
    <div className="nr-animate-in space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/20 dark:bg-[#231730]">
        <div>
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#d5d4ff] text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
              <Sparkles className="h-4 w-4" />
            </div>
            <h2 className="text-lg font-bold text-[#462f5b] dark:text-[#d5d4ff]">Controlled Self-Optimization &amp; Retraining</h2>
          </div>
          <p className="mt-1 text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
            Only validated successful runs (passing confidence gate or user-verified) are incorporated
            into retraining, evaluated strictly on the held-out test split.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={loadHistory}
            className="rounded-xl border border-[#462f5b]/25 bg-[#d5d4ff]/40 px-3.5 py-2 text-xs font-semibold text-[#462f5b] transition hover:bg-[#d5d4ff] dark:border-[#d5d4ff]/25 dark:bg-[#1a1124] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]"
          >
            Refresh Logs
          </button>
          <button
            onClick={handleRetrain}
            disabled={retrainLoading}
            className="inline-flex items-center gap-2 rounded-xl bg-[#462f5b] px-4 py-2.5 text-sm font-semibold text-white shadow-md shadow-[#462f5b]/25 transition hover:bg-[#573b71] disabled:opacity-50 dark:bg-[#d5d4ff] dark:text-[#462f5b] dark:hover:bg-white"
          >
            <RefreshCw className={`h-4 w-4 ${retrainLoading ? 'animate-spin' : ''}`} />
            {retrainLoading ? 'Retraining...' : 'Retrain ML Estimator'}
          </button>
        </div>
      </div>

      {Object.keys(tierTelemetry).length > 0 && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {Object.entries(tierTelemetry).map(([tier, stat]) => (
            <div
              key={tier}
              className="rounded-xl border border-[#462f5b]/15 bg-white/95 p-4 text-xs shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/15 dark:bg-[#231730]"
            >
              <div className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">Tier {tier} Observed Telemetry</div>
              <div className="mt-2 grid grid-cols-2 gap-2 font-mono text-[#241630] dark:text-[#f3f2ff]">
                <div>Runs: {stat.count}</div>
                <div>Success: {(stat.success_rate * 100).toFixed(0)}%</div>
                <div>Avg Lat: {Math.round(stat.avg_latency_ms)} ms</div>
                <div>Avg Conf: {(stat.avg_confidence * 100).toFixed(0)}%</div>
              </div>
            </div>
          ))}
        </div>
      )}

      {retrainResult && (
        <div className="rounded-2xl border-2 border-[#a2cca8] bg-[#a2cca8]/25 p-5 text-xs dark:bg-[#a2cca8]/15">
          <div className="flex items-center gap-2 text-sm font-bold text-[#462f5b] dark:text-[#a2cca8]">
            <CheckCircle2 className="h-4 w-4" />
            <span>ML Estimator Retrained &amp; Evaluated on Held-Out Split</span>
          </div>
          <div className="mt-3 grid grid-cols-2 gap-4 sm:grid-cols-5 font-mono">
            <div>
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Before Test Acc</div>
              <div className="text-lg font-bold">{retrainResult.before_test_accuracy_pct}%</div>
            </div>
            <div>
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">After Test Acc</div>
              <div className="text-lg font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                {retrainResult.after_test_accuracy_pct}%
              </div>
            </div>
            <div>
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Macro-F1</div>
              <div className="text-lg font-bold">{retrainResult.after_macro_f1}</div>
            </div>
            <div>
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Validated Runs Used</div>
              <div className="text-lg font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                {retrainResult.validated_runs_incorporated}
              </div>
            </div>
            <div>
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Unverified Rejected</div>
              <div className="text-lg font-bold text-[#8a5d00] dark:text-[#f9d67a]">
                {retrainResult.rejected_unverified_runs}
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
        <div className="mb-4 flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
          <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Saved Benchmark Runs ({benchmarks.length})</h3>
        </div>
        {loading ? (
          <p className="text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Loading saved benchmarks...</p>
        ) : benchmarks.length === 0 ? (
          <p className="text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
            No benchmark runs saved yet. Run a benchmark in the Benchmark tab to save results here.
          </p>
        ) : (
          <div className="space-y-2">
            {benchmarks.map((b, idx) => {
              const bid = b.benchmark_id || `bench-hist-${idx}`;
              const expanded = expandedBenchId === bid;
              const sum = b.summary;
              const imp = sum.improvements;
              return (
                <div key={bid} className="rounded-xl border border-[#462f5b]/15 dark:border-[#d5d4ff]/15">
                  <button
                    onClick={() => setExpandedBenchId(expanded ? null : bid)}
                    className="flex w-full flex-wrap items-center justify-between gap-3 px-4 py-3 text-left text-xs transition hover:bg-[#d5d4ff]/30 dark:hover:bg-[#462f5b]/40"
                  >
                    <div className="flex items-center gap-2">
                      {expanded ? (
                        <ChevronDown className="h-4 w-4 text-[#462f5b]/70 dark:text-[#d5d4ff]/70" />
                      ) : (
                        <ChevronRight className="h-4 w-4 text-[#462f5b]/70 dark:text-[#d5d4ff]/70" />
                      )}
                      <span className="font-mono font-bold text-[#462f5b] dark:text-[#d5d4ff]">{bid}</span>
                      <span className="rounded bg-[#d5d4ff] px-2 py-0.5 text-[10px] font-bold uppercase text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
                        {sum.mode} · {sum.total_queries} queries
                      </span>
                      {b.created_at && (
                        <span className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                          {new Date(b.created_at).toLocaleString()}
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                      <span className="font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                        Cost: {imp.cost_reduction_pct === null ? 'N/A' : `-${imp.cost_reduction_pct}%`}
                      </span>
                      <span className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                        NR Lat: {Math.round(sum.neuroroute.avg_latency_ms)} ms
                      </span>
                      <span>
                        OK: {sum.successful_queries ?? sum.total_queries}/{sum.total_queries}
                      </span>
                      {(sum.failed_queries ?? 0) > 0 && (
                        <span className="rounded bg-[#b42625] px-2 py-0.5 font-bold text-white">
                          {sum.failed_queries} failed
                        </span>
                      )}
                    </div>
                  </button>
                  {expanded && (
                    <div className="border-t border-[#462f5b]/15 p-4 text-xs dark:border-[#d5d4ff]/15">
                      <div className="mb-3 grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono">
                        <div>NR Cost: ${sum.neuroroute.total_cost_usd.toFixed(5)}</div>
                        <div>Base Cost: ${sum.baseline.total_cost_usd.toFixed(5)}</div>
                        <div>
                          NR Quality:{' '}
                          {sum.neuroroute.accuracy_pct !== null ? `${sum.neuroroute.accuracy_pct}%` : 'Not evaluated'}
                        </div>
                        <div>
                          NR Tokens: {(sum.neuroroute.total_tokens ?? 0).toLocaleString()}
                        </div>
                      </div>
                      <div className="max-h-56 overflow-auto">
                        <table className="w-full text-left text-[11px]">
                          <thead className="text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                            <tr className="border-b border-[#462f5b]/15 dark:border-[#d5d4ff]/15">
                              <th className="py-1 pr-2">ID</th>
                              <th className="py-1 pr-2">Query</th>
                              <th className="py-1 pr-2">Pathway</th>
                              <th className="py-1 pr-2">NR Lat</th>
                              <th className="py-1 pr-2">Status</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#462f5b]/10 dark:divide-[#d5d4ff]/10">
                            {b.results.map((r) => (
                              <tr key={r.id}>
                                <td className="py-1 pr-2 font-mono">{r.id}</td>
                                <td className="max-w-xs truncate py-1 pr-2">{r.query}</td>
                                <td className="py-1 pr-2 font-mono font-semibold text-[#462f5b] dark:text-[#d5d4ff]">{r.nr_pathway}</td>
                                <td className="py-1 pr-2 font-mono">{Math.round(r.nr_latency_ms)} ms</td>
                                <td className="py-1 pr-2 font-mono font-bold">
                                  {r.nr_success && r.baseline_success ? (
                                    <span className="text-[#2f6f3b] dark:text-[#a2cca8]">OK</span>
                                  ) : (
                                    <span className="text-[#b42625]">Fail</span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
        <h3 className="mb-4 text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Logged Execution History ({runs.length})</h3>
        {loading ? (
          <p className="text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Loading history...</p>
        ) : runs.length === 0 ? (
          <p className="text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
            No runs logged yet. Execute queries in the Live Router tab to populate history.
          </p>
        ) : (
          <div className="space-y-2">
            {runs.map((run) => {
              const expanded = expandedId === run.run_id;
              return (
                <div
                  key={run.run_id}
                  className="rounded-xl border border-[#462f5b]/15 dark:border-[#d5d4ff]/15"
                >
                  <button
                    onClick={() => setExpandedId(expanded ? null : run.run_id)}
                    className="flex w-full flex-wrap items-center justify-between gap-3 px-4 py-3 text-left text-xs transition hover:bg-[#d5d4ff]/30 dark:hover:bg-[#462f5b]/40"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-2">
                      {expanded ? (
                        <ChevronDown className="h-4 w-4 shrink-0 text-[#462f5b]/70 dark:text-[#d5d4ff]/70" />
                      ) : (
                        <ChevronRight className="h-4 w-4 shrink-0 text-[#462f5b]/70 dark:text-[#d5d4ff]/70" />
                      )}
                      <span className="truncate font-semibold text-[#241630] dark:text-white">
                        {run.query}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                      <span className="rounded bg-[#d5d4ff] px-2 py-0.5 font-bold text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
                        {run.final_tier_label}
                      </span>
                      <span>{Math.round(run.total_latency_ms)} ms</span>
                      <span>${run.total_cost_usd.toFixed(6)}</span>
                      <span className="font-bold text-[#462f5b] dark:text-[#a2cca8]">
                        {Math.round(run.confidence.overall_score * 100)}% conf
                      </span>
                      {!run.success && (
                        <span className="rounded bg-[#b42625] px-2 py-0.5 font-bold text-white">
                          failed
                        </span>
                      )}
                      {run.escalations.length > 0 && (
                        <span className="rounded bg-[#f9d67a] px-2 py-0.5 font-bold text-[#462f5b]">
                          {run.escalations.length} esc
                        </span>
                      )}
                    </div>
                  </button>

                  {expanded && (
                    <div className="space-y-4 border-t border-[#462f5b]/15 p-4 dark:border-[#d5d4ff]/15">
                      <p className="text-xs text-[#462f5b]/85 dark:text-[#d5d4ff]/85">
                        <strong>Decision:</strong> {run.why_this_path}
                      </p>
                      <PathGraph
                        graph={run.graph}
                        runningNodeId={null}
                        selectedNodeId={null}
                        onSelectNode={() => {}}
                      />
                      <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/30 p-3 text-xs dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
                        <div className="mb-1 font-bold text-[#462f5b] dark:text-[#d5d4ff]">Final Answer</div>
                        <div className="whitespace-pre-wrap">{run.answer}</div>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
