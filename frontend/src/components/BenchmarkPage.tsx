import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import {
  Play,
  TrendingDown,
  Award,
  Zap,
  Layers,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Loader2,
  Coins,
} from 'lucide-react';
import { fetchBenchmarksApi, runBenchmarkStreamApi } from '../api';
import { BenchmarkProgress, BenchmarkResult, BenchmarkRow, RuntimeSettings } from '../types';

const TIER_COLORS = ['#a2cca8', '#d5d4ff', '#462f5b'];

interface BenchmarkPageProps {
  settings: RuntimeSettings;
}

export const BenchmarkPage: React.FC<BenchmarkPageProps> = ({ settings }) => {
  const [data, setData] = React.useState<BenchmarkResult | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [progress, setProgress] = React.useState<BenchmarkProgress | null>(null);
  const [liveRows, setLiveRows] = React.useState<BenchmarkRow[]>([]);
  const [filterCat, setFilterCat] = React.useState<string>('all');
  const [sampleSize, setSampleSize] = React.useState<number>(20);
  const [showFailuresTable, setShowFailuresTable] = React.useState<boolean>(true);
  const [cohortView, setCohortView] = React.useState<'equal' | 'full'>('equal');

  const runningRef = React.useRef(false);
  const abortRef = React.useRef<AbortController | null>(null);

  React.useEffect(() => {
    let active = true;
    fetchBenchmarksApi()
      .then((res) => {
        if (active && !runningRef.current && res.benchmarks && res.benchmarks.length > 0) {
          setData((prev) => prev ?? res.benchmarks[0]);
        }
      })
      .catch(() => {
        // Backend may still be starting; keep blank idle prompt without false error
      });
    return () => {
      active = false;
    };
  }, []);

  const runBenchmark = async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    setLoading(true);
    setError(null);
    setData(null);
    setLiveRows([]);
    setFilterCat('all');
    setProgress({
      total_queries: sampleSize,
      completed_queries: 0,
      neuroroute_completed: 0,
      baseline_completed: 0,
      failed_queries: 0,
      progress_pct: 0,
      current_stage: `Starting ${sampleSize}-query benchmark...`,
      mode: settings.mode === 'mock' ? 'mock' : 'real',
      provider: settings.provider,
    });

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await runBenchmarkStreamApi(
        {
          mode: settings.mode,
          sample_size: sampleSize,
          confidence_threshold: settings.confidence_threshold,
        },
        {
          onProgress: (p) => setProgress(p),
          onRow: (row) => {
            setLiveRows((prev) => {
              const exists = prev.some((r) => r.id === row.id);
              return exists ? prev.map((r) => (r.id === row.id ? row : r)) : [...prev, row];
            });
          },
        },
        controller.signal
      );
      setData(res);
      setProgress(null);
    } catch (err: any) {
      setError(err?.message || 'Benchmark execution failed');
    } finally {
      runningRef.current = false;
      abortRef.current = null;
      setLoading(false);
    }
  };

  const tierPieData = React.useMemo(() => {
    if (!data) return [];
    return Object.entries(data.summary.neuroroute.tier_distribution)
      .filter(([, value]) => value > 0)
      .map(([name, value]) => ({
        name,
        value,
      }));
  }, [data]);

  const filteredRows = React.useMemo(() => {
    if (!data) return [];
    if (filterCat === 'all') return data.results;
    if (filterCat === 'failed') {
      return data.results.filter((r) => !r.nr_success || !r.baseline_success);
    }
    return data.results.filter((r) => r.category === filterCat);
  }, [data, filterCat]);

  const nr = data?.summary.neuroroute;
  const base = data?.summary.baseline;
  const imp = data?.summary.improvements;
  const eq = data?.summary.equal_cohort;
  const fullRun = data?.summary.full_run;

  const nrOkCount = nr?.successful ?? (data ? data.results.filter((r) => r.nr_success).length : 0);
  const nrFailCount = nr?.failures ?? 0;
  const baseOkCount = base?.successful ?? (data ? data.results.filter((r) => r.baseline_success).length : 0);
  const baseFailCount = base?.failures ?? 0;
  const pairedOkCount = data?.summary.paired_evaluated_queries ?? eq?.query_count ?? Math.min(nrOkCount, baseOkCount);
  const sufficientComparable =
    data?.summary.sufficient_comparable_samples ?? eq?.sufficient_comparable ?? pairedOkCount > 0;
  const isPartial = Boolean(data?.summary.is_partial || nrFailCount > 0 || baseFailCount > 0);
  const totalRetries =
    fullRun?.total_retries ?? ((nr?.retry_attempts ?? 0) + (base?.retry_attempts ?? 0));

  const failureRecords = React.useMemo(() => {
    if (!data) return [];
    if (data.failures && data.failures.length > 0) return data.failures;
    const derived: any[] = [];
    for (const r of data.results) {
      if (!r.nr_success) {
        derived.push({
          query_id: r.id,
          category: r.category,
          query: r.query,
          system: 'NeuroRoute',
          selected_tier: r.nr_tier_label,
          actual_model_id: r.nr_model_id || 'unknown',
          failure_stage: r.nr_failure_stage || 'DAG Execution',
          http_status: r.nr_http_status ?? null,
          error_type: r.nr_error_type || 'ExecutionError',
          error_message: r.nr_error || 'Failed',
          retry_attempts: r.nr_retry_attempts ?? 0,
          final_status: 'failed',
        });
      }
      if (!r.baseline_success) {
        derived.push({
          query_id: r.id,
          category: r.category,
          query: r.query,
          system: 'Fixed Large Baseline',
          selected_tier: 'Tier 3 (Fixed Large Baseline)',
          actual_model_id: r.baseline_model_id || 'large',
          failure_stage: r.baseline_failure_stage || 'Baseline Large Model',
          http_status: r.baseline_http_status ?? null,
          error_type: r.baseline_error_type || 'ExecutionError',
          error_message: r.baseline_error || 'Failed',
          retry_attempts: r.baseline_retry_attempts ?? 0,
          final_status: 'failed',
        });
      }
    }
    return derived;
  }, [data]);

  const nrTokensIn = nr?.total_tokens_in ?? (data ? data.results.reduce((a, r) => a + (r.nr_tokens_in ?? 0), 0) : 0);
  const nrTokensOut = nr?.total_tokens_out ?? (data ? data.results.reduce((a, r) => a + (r.nr_tokens_out ?? 0), 0) : 0);
  const nrTokensTotal =
    nr?.total_tokens ?? (data ? data.results.reduce((a, r) => a + (r.nr_tokens_total ?? 0), 0) : 0);
  const baseTokensIn =
    base?.total_tokens_in ?? (data ? data.results.reduce((a, r) => a + (r.baseline_tokens_in ?? 0), 0) : 0);
  const baseTokensOut =
    base?.total_tokens_out ?? (data ? data.results.reduce((a, r) => a + (r.baseline_tokens_out ?? 0), 0) : 0);
  const baseTokensTotal =
    base?.total_tokens ?? (data ? data.results.reduce((a, r) => a + (r.baseline_tokens_total ?? 0), 0) : 0);

  const eqNrAcc = eq?.neuroroute_accuracy_pct ?? nr?.accuracy_pct ?? null;
  const eqBaseAcc = eq?.baseline_accuracy_pct ?? base?.accuracy_pct ?? null;
  const eqAccDelta = eq?.accuracy_delta_pct ?? imp?.accuracy_delta_pct ?? null;
  const accuracyEvaluated = Boolean(
    data &&
      sufficientComparable &&
      eqNrAcc !== null &&
      eqBaseAcc !== null
  );

  const displayedCostPct =
    cohortView === 'equal'
      ? sufficientComparable
        ? (eq?.cost_reduction_pct ?? imp?.cost_reduction_pct ?? null)
        : null
      : (fullRun?.operational_cost_reduction_pct ?? imp?.operational_cost_reduction_pct ?? null);

  const displayedNrTotalCost =
    cohortView === 'equal' && eq ? eq.neuroroute_total_cost_usd : (fullRun?.neuroroute_total_cost_usd ?? nr?.total_cost_usd ?? 0);
  const displayedBaseTotalCost =
    cohortView === 'equal' && eq ? eq.baseline_total_cost_usd : (fullRun?.baseline_total_cost_usd ?? base?.total_cost_usd ?? 0);
  const displayedNrAvgCost =
    cohortView === 'equal' && eq ? eq.neuroroute_avg_cost_usd : (fullRun?.neuroroute_cost_per_attempted_usd ?? nr?.avg_cost_usd ?? 0);
  const displayedBaseAvgCost =
    cohortView === 'equal' && eq ? eq.baseline_avg_cost_usd : (fullRun?.baseline_cost_per_attempted_usd ?? base?.avg_cost_usd ?? 0);

  const displayedNrLat =
    cohortView === 'equal' && eq ? eq.neuroroute_latency : fullRun?.neuroroute_latency;
  const displayedBaseLat =
    cohortView === 'equal' && eq ? eq.baseline_latency : fullRun?.baseline_latency;
  const displayedLatImpPct =
    cohortView === 'equal'
      ? sufficientComparable
        ? (eq?.latency_improvement_pct ?? imp?.latency_reduction_pct ?? null)
        : null
      : displayedNrLat && displayedBaseLat && displayedBaseLat.avg_ms > 0 && displayedNrLat.count > 0 && displayedBaseLat.count > 0
      ? Number((((displayedBaseLat.avg_ms - displayedNrLat.avg_ms) / displayedBaseLat.avg_ms) * 100).toFixed(1))
      : null;

  return (
    <div className="nr-animate-in space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#462f5b]/20 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/20 dark:bg-[#231730]">
        <div>
          <h2 className="text-lg font-bold text-[#462f5b] dark:text-[#d5d4ff]">NeuroRoute vs Fixed Large-Model Baseline</h2>
          <p className="text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
            Compares ML-routed NeuroRoute vs fixed Large model on identical stratified queries ({settings.mode.toUpperCase()} mode).
          </p>
        </div>
        <div className="flex items-center gap-3">
          <select
            aria-label="Benchmark query count"
            value={sampleSize}
            disabled={loading}
            onChange={(e) => setSampleSize(Number(e.target.value))}
            className="rounded-xl border border-[#462f5b]/25 bg-[#d5d4ff]/35 px-3 py-2 text-xs font-semibold text-[#462f5b] focus:border-[#462f5b] focus:outline-none disabled:opacity-50 dark:border-[#d5d4ff]/25 dark:bg-[#1a1124] dark:text-[#d5d4ff]"
          >
            <option value={5}>5 Queries (Quick Test)</option>
            <option value={20}>20 Queries (Fast Real API)</option>
            <option value={40}>40 Queries (Stratified)</option>
            <option value={100}>Full 100 Queries</option>
          </select>
          <button
            onClick={runBenchmark}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-[#462f5b] px-5 py-2.5 text-sm font-semibold text-white shadow-md shadow-[#462f5b]/25 transition hover:bg-[#573b71] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[#d5d4ff] dark:text-[#462f5b] dark:hover:bg-white"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {loading ? 'Running Benchmark...' : 'Run Benchmark'}
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border-2 border-[#b42625] bg-[#b42625]/10 p-4 text-sm text-[#b42625] dark:bg-[#b42625]/20 dark:text-[#ffb4b3]"
        >
          <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-[#b42625]" />
          <div>
            <div className="font-bold">Benchmark Error</div>
            <div className="mt-0.5 text-xs opacity-90">{error}</div>
          </div>
        </div>
      )}

      {loading && progress && (
        <div className="space-y-4 rounded-2xl border-2 border-[#f9d67a] bg-white/95 p-5 shadow-sm dark:border-[#f9d67a]/60 dark:bg-[#231730]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2 text-sm font-bold text-[#462f5b] dark:text-[#f9d67a]">
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>
                  {progress.completed_queries}/{progress.total_queries} queries completed ({progress.progress_pct}%)
                </span>
              </div>
              <p className="mt-1 text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">{progress.current_stage}</p>
            </div>
            <div className="rounded-full bg-[#f9d67a] px-3 py-1 font-mono text-xs font-bold text-[#462f5b]">
              {progress.progress_pct}%
            </div>
          </div>

          <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#d5d4ff]/60 dark:bg-[#1a1124]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-[#462f5b] via-[#f9d67a] to-[#a2cca8] transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(2, progress.progress_pct))}%` }}
            />
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-5">
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/30 p-3 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Total Queries</div>
              <div className="mt-1 font-mono text-base font-bold text-[#462f5b] dark:text-white">{progress.total_queries}</div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-[#f9d67a]/25 p-3 dark:border-[#f9d67a]/30 dark:bg-[#f9d67a]/10">
              <div className="text-[#462f5b]/75 dark:text-[#f9d67a]">Completed</div>
              <div className="mt-1 font-mono text-base font-bold text-[#462f5b] dark:text-[#f9d67a]">
                {progress.completed_queries}/{progress.total_queries}
              </div>
            </div>
            <div className="rounded-xl border border-[#a2cca8] bg-[#a2cca8]/25 p-3 dark:bg-[#a2cca8]/15">
              <div className="text-[#241630]/75 dark:text-[#a2cca8]">NeuroRoute Done</div>
              <div className="mt-1 font-mono text-base font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                {progress.neuroroute_completed}/{progress.total_queries}
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/50 p-3 dark:border-[#d5d4ff]/20 dark:bg-[#462f5b]/50">
              <div className="text-[#462f5b]/75 dark:text-[#d5d4ff]">Baseline Done</div>
              <div className="mt-1 font-mono text-base font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                {progress.baseline_completed}/{progress.total_queries}
              </div>
            </div>
            <div className="rounded-xl border border-[#462f5b]/15 bg-white p-3 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
              <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Failed Queries</div>
              <div
                className={`mt-1 font-mono text-base font-bold ${
                  progress.failed_queries > 0 ? 'text-[#b42625]' : 'text-[#462f5b] dark:text-white'
                }`}
              >
                {progress.failed_queries}
              </div>
            </div>
          </div>

          {liveRows.length > 0 && (
            <div className="max-h-56 overflow-auto rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/20 p-3 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
              <div className="mb-2 text-[11px] font-bold uppercase tracking-wide text-[#462f5b] dark:text-[#d5d4ff]">
                Live Completed Queries ({liveRows.length})
              </div>
              <table className="w-full text-left text-xs">
                <thead className="text-[11px] text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                  <tr className="border-b border-[#462f5b]/15 dark:border-[#d5d4ff]/15">
                    <th className="py-1.5 pr-3">ID</th>
                    <th className="py-1.5 pr-3">Query</th>
                    <th className="py-1.5 pr-3">Pathway</th>
                    <th className="py-1.5 pr-3">NR Latency</th>
                    <th className="py-1.5 pr-3">Base Latency</th>
                    <th className="py-1.5 pr-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#462f5b]/10 dark:divide-[#d5d4ff]/10">
                  {liveRows.map((row) => (
                    <tr key={row.id}>
                      <td className="py-1.5 pr-3 font-mono text-[11px]">{row.id}</td>
                      <td className="max-w-xs truncate py-1.5 pr-3">{row.query}</td>
                      <td className="py-1.5 pr-3 font-mono text-[11px] font-semibold text-[#462f5b] dark:text-[#d5d4ff]">{row.nr_pathway}</td>
                      <td className="py-1.5 pr-3 font-mono">{Math.round(row.nr_latency_ms)} ms</td>
                      <td className="py-1.5 pr-3 font-mono">{Math.round(row.baseline_latency_ms)} ms</td>
                      <td className="py-1.5 pr-3 font-mono font-bold">
                        {row.nr_success && row.baseline_success ? (
                          <span className="text-[#2f6f3b] dark:text-[#a2cca8]">OK</span>
                        ) : (
                          <span className="text-[#b42625]">Error</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {!data && !loading && (
        <div className="rounded-2xl border-2 border-dashed border-[#462f5b]/30 bg-white/80 p-12 text-center text-sm text-[#462f5b]/80 dark:border-[#d5d4ff]/25 dark:bg-[#231730]/70 dark:text-[#d5d4ff]/80">
          Click <strong>Run Benchmark</strong> to measure live cost, latency, token usage, quality, escalation rate, and failures across both systems.
        </div>
      )}

      {data && nr && base && imp && (
        <>
          {isPartial && (
            <div className="flex flex-wrap items-start justify-between gap-3 rounded-xl border-2 border-[#f9d67a] bg-[#f9d67a]/25 p-4 text-xs text-[#462f5b] dark:border-[#f9d67a]/60 dark:bg-[#f9d67a]/15 dark:text-[#f9d67a]">
              <div className="flex items-start gap-3">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#b42625] dark:text-[#f9d67a]" />
                <div>
                  <div className="font-bold">
                    Partial Benchmark Warning — Failures Preserved Honestly
                  </div>
                  <div className="mt-0.5 opacity-90">
                    Attempted {data.summary.total_queries} queries · NeuroRoute succeeded {nrOkCount}/{data.summary.total_queries} ({nrFailCount} failed) · Baseline succeeded {baseOkCount}/{data.summary.total_queries} ({baseFailCount} failed) · Matched equal-cohort: {pairedOkCount}/{data.summary.total_queries}.
                    {!sufficientComparable && ' Insufficient comparable samples for percentage deltas.'}
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setShowFailuresTable((v) => !v)}
                className="rounded-lg border border-[#462f5b]/30 bg-white px-3 py-1 font-bold text-[#462f5b] transition hover:bg-[#d5d4ff] dark:border-[#f9d67a]/40 dark:bg-[#462f5b] dark:text-[#f9d67a]"
              >
                {showFailuresTable ? 'Hide Failure Details' : `Show Failures (${failureRecords.length})`}
              </button>
            </div>
          )}

          {/* Cohort Switcher Banner: Equal-Cohort vs Full-Run Operational */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#462f5b]/15 bg-white/95 px-4 py-3 text-xs shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
            <div className="space-y-0.5">
              <div className="font-semibold text-[#241630] dark:text-[#f3f2ff]">
                Cohort Scope:{' '}
                <span className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                  {cohortView === 'equal'
                    ? `Equal-Cohort Fair Comparison (${pairedOkCount}/${data.summary.total_queries} identical queries succeeded in both systems)`
                    : `Full-Run Operational Comparison (all ${data.summary.total_queries} attempted queries, including incurred failure costs)`}
                </span>
              </div>
              <div className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                Status: {data.summary.comparable_status || (isPartial ? 'Partial matched cohort' : 'Full matched cohort')} · Retries: {totalRetries} (NR {nr.retry_attempts ?? 0} / Base {base.retry_attempts ?? 0})
              </div>
            </div>
            <div className="inline-flex rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/40 p-1 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124]">
              <button
                type="button"
                onClick={() => setCohortView('equal')}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  cohortView === 'equal'
                    ? 'bg-[#462f5b] text-white dark:bg-[#d5d4ff] dark:text-[#462f5b]'
                    : 'text-[#462f5b]/80 hover:text-[#462f5b] dark:text-[#d5d4ff]/80 dark:hover:text-white'
                }`}
              >
                Equal Cohort ({pairedOkCount})
              </button>
              <button
                type="button"
                onClick={() => setCohortView('full')}
                className={`rounded-lg px-3 py-1 font-semibold transition ${
                  cohortView === 'full'
                    ? 'bg-[#462f5b] text-white dark:bg-[#d5d4ff] dark:text-[#462f5b]'
                    : 'text-[#462f5b]/80 hover:text-[#462f5b] dark:text-[#d5d4ff]/80 dark:hover:text-white'
                }`}
              >
                Full Run ({data.summary.total_queries})
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <div
              title="Cost Reduction (%) = ((Baseline Cost - NeuroRoute Cost) / Baseline Cost) * 100 on consistent query population."
              className="rounded-2xl border-2 border-[#a2cca8] bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#a2cca8]/70 dark:bg-[#231730]"
            >
              <div className="flex items-center justify-between text-xs font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                <span>Cost Reduction</span>
                <TrendingDown className="h-4 w-4" />
              </div>
              <div
                className={`mt-1 font-mono text-2xl font-bold ${
                  displayedCostPct === null
                    ? 'text-[#462f5b] dark:text-[#d5d4ff]'
                    : displayedCostPct >= 0
                    ? 'text-[#2f6f3b] dark:text-[#a2cca8]'
                    : 'text-[#b42625]'
                }`}
              >
                {displayedCostPct === null
                  ? 'Insufficient samples'
                  : displayedCostPct >= 0
                  ? `${displayedCostPct}% saved`
                  : `${displayedCostPct}%`}
              </div>
              <div className="mt-1 text-[11px] text-[#462f5b]/85 dark:text-[#d5d4ff]/85">
                {cohortView === 'equal' ? `Cohort (${pairedOkCount}q)` : `All (${data.summary.total_queries}q)`}: $
                {displayedNrTotalCost.toFixed(5)} vs ${displayedBaseTotalCost.toFixed(5)}
              </div>
              <div className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                {cohortView === 'equal' ? 'Avg/matched' : 'Cost/attempted'}: ${displayedNrAvgCost.toFixed(6)} vs $
                {displayedBaseAvgCost.toFixed(6)}
              </div>
              {fullRun && (
                <div className="text-[10px] text-[#462f5b]/60 dark:text-[#d5d4ff]/60">
                  Cost/ok query: ${fullRun.neuroroute_cost_per_successful_usd.toFixed(6)} vs $
                  {fullRun.baseline_cost_per_successful_usd.toFixed(6)}
                </div>
              )}
            </div>

            <div
              title="Latency Improvement (%) = ((Baseline Avg Latency - NeuroRoute Avg Latency) / Baseline Avg Latency) * 100 over successful queries (failed 0ms runs excluded)."
              className="rounded-2xl border-2 border-[#462f5b]/35 bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/30 dark:bg-[#231730]"
            >
              <div className="flex items-center justify-between text-xs font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                <span>Latency Improvement</span>
                <Zap className="h-4 w-4" />
              </div>
              <div
                className={`mt-1 font-mono text-2xl font-bold ${
                  displayedLatImpPct === null
                    ? 'text-[#462f5b] dark:text-[#d5d4ff]'
                    : displayedLatImpPct >= 0
                    ? 'text-[#462f5b] dark:text-[#a2cca8]'
                    : 'text-[#b42625]'
                }`}
              >
                {displayedLatImpPct === null
                  ? 'Insufficient samples'
                  : displayedLatImpPct >= 0
                  ? `${displayedLatImpPct}% faster`
                  : `${displayedLatImpPct}% slower`}
              </div>
              <div className="mt-1 text-[11px] text-[#462f5b]/85 dark:text-[#d5d4ff]/85">
                Avg: {Math.round(displayedNrLat?.avg_ms ?? nr.avg_latency_ms)} vs{' '}
                {Math.round(displayedBaseLat?.avg_ms ?? base.avg_latency_ms)} ms
              </div>
              <div className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                Median: {Math.round(displayedNrLat?.median_ms ?? nr.median_latency_ms ?? 0)} vs{' '}
                {Math.round(displayedBaseLat?.median_ms ?? base.median_latency_ms ?? 0)} ms
              </div>
              <div className="text-[10px] text-[#462f5b]/60 dark:text-[#d5d4ff]/60">
                {displayedNrLat?.p95_ms != null && displayedBaseLat?.p95_ms != null
                  ? `P95: ${Math.round(displayedNrLat.p95_ms)} vs ${Math.round(displayedBaseLat.p95_ms)} ms`
                  : `Min/Max NR: ${Math.round(displayedNrLat?.min_ms ?? 0)}–${Math.round(displayedNrLat?.max_ms ?? 0)} ms`}
              </div>
              {eq?.neuroroute_api_avg_ms !== undefined && (
                <div className="text-[10px] text-[#462f5b]/60 dark:text-[#d5d4ff]/60">
                  API: {Math.round(eq.neuroroute_api_avg_ms)} ms · Overhead: {Math.round(eq.neuroroute_routing_overhead_ms ?? 0)} ms
                </div>
              )}
            </div>

            <div
              title={data.summary.quality_criteria || 'Evaluated identically on matched successful query IDs; failed answers excluded.'}
              className="rounded-2xl border-2 border-[#d5d4ff] bg-[#462f5b] p-4 text-white shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/40 dark:bg-[#462f5b]/80"
            >
              <div className="flex items-center justify-between text-xs font-bold text-[#d5d4ff]">
                <span>Answer Quality</span>
                <Award className="h-4 w-4" />
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-[#a2cca8]">
                {accuracyEvaluated && eqNrAcc !== null ? `${eqNrAcc}%` : 'Insufficient samples'}
              </div>
              <div className="mt-1 text-[11px] text-[#d5d4ff]/90">
                {accuracyEvaluated && eqBaseAcc !== null && eqAccDelta !== null
                  ? `Matched Baseline: ${eqBaseAcc}% (${eqAccDelta >= 0 ? '+' : ''}${eqAccDelta}%)`
                  : 'Need matched successful queries in both systems'}
              </div>
              <div className="text-[11px] text-[#d5d4ff]/75">
                Matched IDs: {pairedOkCount}/{data.summary.total_queries} · Fails excluded: NR {nrFailCount}, Base {baseFailCount}
              </div>
            </div>

            <div
              title="Measured API prompt + completion tokens across all executed queries."
              className="rounded-2xl border border-[#462f5b]/25 bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/20 dark:bg-[#231730]"
            >
              <div className="flex items-center justify-between text-xs font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                <span>Token Usage</span>
                <Coins className="h-4 w-4" />
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-[#462f5b] dark:text-white">
                {nrTokensTotal.toLocaleString()}
              </div>
              <div className="mt-1 text-[11px] text-[#462f5b]/85 dark:text-[#d5d4ff]/85">
                NR: {nrTokensIn.toLocaleString()} in / {nrTokensOut.toLocaleString()} out
              </div>
              <div className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                Base: {baseTokensIn.toLocaleString()} in / {baseTokensOut.toLocaleString()} out ({baseTokensTotal.toLocaleString()})
              </div>
            </div>

            <div
              title="Matched successful query IDs vs total attempted, individual system outcomes, and retry counts."
              className="rounded-2xl border-2 border-[#f9d67a] bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#f9d67a]/60 dark:bg-[#231730]"
            >
              <div className="flex items-center justify-between text-xs font-bold text-[#462f5b] dark:text-[#f9d67a]">
                <span>Success &amp; Retries</span>
                <Layers className="h-4 w-4" />
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-[#462f5b] dark:text-[#f9d67a]">
                {pairedOkCount}/{data.summary.total_queries}
              </div>
              <div className="mt-1 text-[11px] text-[#462f5b]/85 dark:text-[#d5d4ff]/85">
                NR: {nrOkCount} ok / {nrFailCount} fail · Base: {baseOkCount} ok / {baseFailCount} fail
              </div>
              <div className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                Retries: {totalRetries} · Escalations: {nr.escalation_rate_pct}% ({data.summary.mode.toUpperCase()})
              </div>
            </div>
          </div>

          {showFailuresTable && failureRecords.length > 0 && (
            <div className="rounded-2xl border-2 border-[#b42625] bg-[#b42625]/10 p-5 dark:bg-[#b42625]/20">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-bold text-[#b42625] dark:text-[#ffb4b3]">
                  <XCircle className="h-4 w-4" />
                  <span>Failed Query Diagnostics ({failureRecords.length})</span>
                </div>
                <span className="text-[11px] text-[#b42625]/85 dark:text-[#ffb4b3]/85">
                  Every failure preserves raw error type, HTTP status, model ID, stage, and retries.
                </span>
              </div>
              <div className="max-h-72 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#b42625]/30 text-[11px] text-[#b42625] dark:text-[#ffb4b3]">
                    <tr>
                      <th className="py-2 pr-3">Query ID</th>
                      <th className="py-2 pr-3">Cat</th>
                      <th className="py-2 pr-3">System / Tier</th>
                      <th className="py-2 pr-3">Model ID</th>
                      <th className="py-2 pr-3">Failure Stage</th>
                      <th className="py-2 pr-3">HTTP / Type</th>
                      <th className="py-2 pr-3">Retries</th>
                      <th className="py-2 pr-3">Error Message</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#b42625]/20">
                    {failureRecords.map((f, i) => (
                      <tr key={`${f.query_id}-${f.system}-${i}`} className="align-top">
                        <td className="py-2 pr-3 font-mono text-[11px] font-bold text-[#b42625] dark:text-[#ffb4b3]">{f.query_id}</td>
                        <td className="py-2 pr-3 uppercase text-[10px]">{f.category}</td>
                        <td className="py-2 pr-3 text-[11px]">
                          <div className="font-semibold">{f.system}</div>
                          <div className="text-[10px] opacity-75">{f.selected_tier}</div>
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px] font-semibold text-[#462f5b] dark:text-[#f9d67a]">{f.actual_model_id}</td>
                        <td className="py-2 pr-3 text-[11px]">{f.failure_stage}</td>
                        <td className="py-2 pr-3 font-mono text-[11px] font-bold text-[#b42625] dark:text-[#ffb4b3]">
                          {f.http_status ? `${f.http_status} ` : ''}
                          {f.error_type}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px]">{f.retry_attempts}</td>
                        <td className="max-w-sm py-2 pr-3 text-[11px] break-words">
                          {f.error_message}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
              <h3 className="mb-3 text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Average Latency by Category (ms)</h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.per_category}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(70, 47, 91, 0.18)" />
                    <XAxis dataKey="category" tick={{ fill: '#462f5b', fontSize: 12 }} />
                    <YAxis tick={{ fill: '#462f5b', fontSize: 12 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#462f5b', borderColor: '#d5d4ff', borderRadius: '0.75rem', fontSize: 12, color: '#f3f2ff' }}
                    />
                    <Legend />
                    <Bar dataKey="nr_avg_latency_ms" name="NeuroRoute" fill="#462f5b" radius={[5, 5, 0, 0]} />
                    <Bar dataKey="baseline_avg_latency_ms" name="Fixed Large" fill="#d5d4ff" stroke="#462f5b" strokeWidth={1} radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
              <h3 className="mb-3 text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                {accuracyEvaluated ? 'Quality Score by Category (%)' : 'Average Cost per Query by Category (USD)'}
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  {accuracyEvaluated ? (
                    <BarChart data={data.per_category}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(70, 47, 91, 0.18)" />
                      <XAxis dataKey="category" tick={{ fill: '#462f5b', fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fill: '#462f5b', fontSize: 12 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#462f5b', borderColor: '#d5d4ff', borderRadius: '0.75rem', fontSize: 12, color: '#f3f2ff' }}
                      />
                      <Legend />
                      <Bar dataKey="nr_accuracy_pct" name="NeuroRoute %" fill="#a2cca8" stroke="#462f5b" strokeWidth={0.8} radius={[5, 5, 0, 0]} />
                      <Bar dataKey="baseline_accuracy_pct" name="Fixed Large %" fill="#462f5b" radius={[5, 5, 0, 0]} />
                    </BarChart>
                  ) : (
                    <BarChart data={data.per_category}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(70, 47, 91, 0.18)" />
                      <XAxis dataKey="category" tick={{ fill: '#462f5b', fontSize: 12 }} />
                      <YAxis tick={{ fill: '#462f5b', fontSize: 12 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#462f5b', borderColor: '#d5d4ff', borderRadius: '0.75rem', fontSize: 12, color: '#f3f2ff' }}
                      />
                      <Legend />
                      <Bar dataKey="nr_avg_cost_usd" name="NeuroRoute $" fill="#a2cca8" stroke="#462f5b" strokeWidth={0.8} radius={[5, 5, 0, 0]} />
                      <Bar dataKey="baseline_avg_cost_usd" name="Fixed Large $" fill="#462f5b" radius={[5, 5, 0, 0]} />
                    </BarChart>
                  )}
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
              <h3 className="mb-3 text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Query Tier Distribution</h3>
              <div className="h-64">
                {tierPieData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={tierPieData}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={48}
                        outerRadius={78}
                        paddingAngle={4}
                        stroke="#462f5b"
                        strokeWidth={1}
                      >
                        {tierPieData.map((_entry, idx) => (
                          <Cell key={idx} fill={TIER_COLORS[idx % TIER_COLORS.length]} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{ backgroundColor: '#462f5b', borderColor: '#d5d4ff', borderRadius: '0.75rem', fontSize: 12, color: '#f3f2ff' }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                    </PieChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                    No successful NeuroRoute queries to chart tier distribution.
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Category Latency &amp; Routing Overhead Breakdown</h3>
              <span className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                End-to-end vs Gemini API latency vs NeuroRoute ML/DAG overhead (matched cohort; 0 ms failures excluded)
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#462f5b]/15 text-[11px] text-[#462f5b]/75 dark:border-[#d5d4ff]/15 dark:text-[#d5d4ff]/75">
                  <tr>
                    <th className="py-2 pr-3">Category</th>
                    <th className="py-2 pr-3">Matched</th>
                    <th className="py-2 pr-3">NR Avg (API + Overhead)</th>
                    <th className="py-2 pr-3">NR Median / P95</th>
                    <th className="py-2 pr-3">Base Avg</th>
                    <th className="py-2 pr-3">Base Median / P95</th>
                    <th className="py-2 pr-3">Quality (NR / Base)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#462f5b]/10 font-mono dark:divide-[#d5d4ff]/10">
                  {data.per_category.map((cat) => (
                    <tr key={cat.category} className="hover:bg-[#d5d4ff]/20 dark:hover:bg-[#462f5b]/30">
                      <td className="py-2 pr-3 font-sans uppercase font-bold text-[#462f5b] dark:text-white">{cat.category}</td>
                      <td className="py-2 pr-3">{cat.paired_count ?? cat.nr_successful ?? cat.count}/{cat.count}</td>
                      <td className="py-2 pr-3 font-semibold text-[#462f5b] dark:text-[#d5d4ff]">
                        {Math.round(cat.nr_avg_latency_ms)} ms
                        {cat.nr_api_avg_latency_ms !== undefined && (
                          <span className="ml-1 text-[10px] font-normal opacity-75">
                            ({Math.round(cat.nr_api_avg_latency_ms)} + {Math.round(cat.nr_routing_overhead_ms ?? 0)})
                          </span>
                        )}
                      </td>
                      <td className="py-2 pr-3">
                        {cat.nr_median_latency_ms !== undefined ? `${Math.round(cat.nr_median_latency_ms)} ms` : '—'}
                        {' / '}
                        {cat.nr_p95_latency_ms != null ? `${Math.round(cat.nr_p95_latency_ms)} ms` : 'n<5'}
                      </td>
                      <td className="py-2 pr-3">{Math.round(cat.baseline_avg_latency_ms)} ms</td>
                      <td className="py-2 pr-3 opacity-80">
                        {cat.baseline_median_latency_ms !== undefined ? `${Math.round(cat.baseline_median_latency_ms)} ms` : '—'}
                        {' / '}
                        {cat.baseline_p95_latency_ms != null ? `${Math.round(cat.baseline_p95_latency_ms)} ms` : 'n<5'}
                      </td>
                      <td className="py-2 pr-3 font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                        {cat.nr_accuracy_pct !== null ? `${cat.nr_accuracy_pct}%` : '—'} /{' '}
                        {cat.baseline_accuracy_pct !== null ? `${cat.baseline_accuracy_pct}%` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Per-Query Comparison ({filteredRows.length})</h3>
                {data.created_at && (
                  <p className="text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                    Saved benchmark {data.benchmark_id} · {new Date(data.created_at).toLocaleString()}
                  </p>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                {['all', 'easy', 'moderate', 'hard', 'high-risk', 'failed'].map((cat) => (
                  <button
                    key={cat}
                    onClick={() => setFilterCat(cat)}
                    className={`rounded-full px-3 py-1 text-xs font-semibold capitalize transition ${
                      filterCat === cat
                        ? 'bg-[#462f5b] text-white dark:bg-[#d5d4ff] dark:text-[#462f5b]'
                        : 'bg-[#d5d4ff]/50 text-[#462f5b] hover:bg-[#d5d4ff] dark:bg-[#1a1124] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            <div className="max-h-[30rem] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[#462f5b] text-[#d5d4ff]">
                  <tr>
                    <th className="py-2.5 pl-3 pr-3">ID</th>
                    <th className="py-2.5 pr-3">Category</th>
                    <th className="py-2.5 pr-3">Query</th>
                    <th className="py-2.5 pr-3">Pathway</th>
                    <th className="py-2.5 pr-3">NR / Base Latency</th>
                    <th className="py-2.5 pr-3">NR / Base Cost</th>
                    <th className="py-2.5 pr-3">Tokens (NR / Base)</th>
                    <th className="py-2.5 pr-3">Cost Saved</th>
                    <th className="py-2.5 pr-3">Quality</th>
                    <th className="py-2.5 pr-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#462f5b]/10 dark:divide-[#d5d4ff]/10">
                  {filteredRows.map((row) => {
                    const bothOk = row.nr_success && row.baseline_success;
                    const errSummary = [
                      row.nr_error ? `NR: ${row.nr_error}` : null,
                      row.baseline_error ? `Base: ${row.baseline_error}` : null,
                    ]
                      .filter(Boolean)
                      .join(' | ');

                    return (
                      <tr key={row.id} className="hover:bg-[#d5d4ff]/25 dark:hover:bg-[#462f5b]/30">
                        <td className="py-2 pl-3 pr-3 font-mono text-[11px]">{row.id}</td>
                        <td className="py-2 pr-3">
                          <span className="rounded-full bg-[#d5d4ff] px-2 py-0.5 text-[10px] font-bold uppercase text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
                            {row.category}
                          </span>
                        </td>
                        <td className="max-w-xs py-2 pr-3" title={row.query}>
                          <div className="truncate">{row.query}</div>
                          {errSummary && (
                            <div className="mt-0.5 truncate text-[10px] text-[#b42625]" title={errSummary}>
                              {errSummary}
                            </div>
                          )}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px] font-semibold text-[#462f5b] dark:text-[#d5d4ff]">
                          {row.nr_pathway}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px]">
                          {Math.round(row.nr_latency_ms)} / {Math.round(row.baseline_latency_ms)} ms
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px]">
                          ${row.nr_cost_usd.toFixed(5)} / ${row.baseline_cost_usd.toFixed(5)}
                        </td>
                        <td className="py-2 pr-3 font-mono text-[11px]">
                          {(row.nr_tokens_in ?? 0) + (row.nr_tokens_out ?? 0) || row.nr_tokens_total || 0} /{' '}
                          {(row.baseline_tokens_in ?? 0) + (row.baseline_tokens_out ?? 0) ||
                            row.baseline_tokens_total ||
                            0}
                        </td>
                        <td className="py-2 pr-3 font-mono font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                          {row.cost_saved_pct === null ? '—' : `${row.cost_saved_pct}%`}
                        </td>
                        <td className="py-2 pr-3 font-mono">
                          {row.nr_accuracy === null ? '—' : `${row.nr_accuracy}%`}
                        </td>
                        <td className="py-2 pr-3">
                          {bothOk ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-[#a2cca8] px-2 py-0.5 text-[10px] font-bold text-[#241630]">
                              <CheckCircle2 className="h-3 w-3" /> OK
                            </span>
                          ) : (
                            <span
                              className="inline-flex items-center gap-1 rounded-full bg-[#b42625] px-2 py-0.5 text-[10px] font-bold text-white"
                              title={errSummary}
                            >
                              <XCircle className="h-3 w-3" /> Fail
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
