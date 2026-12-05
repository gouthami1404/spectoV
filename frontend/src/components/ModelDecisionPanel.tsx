import React from 'react';
import {
  ChevronDown,
  ChevronRight,
  Cpu,
  CheckCircle2,
  XCircle,
  ShieldCheck,
  ArrowUpRight,
  Layers,
} from 'lucide-react';
import { RouteResponse } from '../types';

interface ModelDecisionPanelProps {
  result: RouteResponse;
}

const TIER_BADGE_STYLES: Record<string, string> = {
  SMALL: 'bg-[#a2cca8] text-[#241630] border-[#a2cca8]',
  MEDIUM: 'bg-[#d5d4ff] text-[#462f5b] border-[#462f5b]/30',
  LARGE: 'bg-[#462f5b] text-[#d5d4ff] border-[#462f5b]',
  'LARGE+VERIFIER': 'bg-[#462f5b] text-[#a2cca8] border-[#a2cca8]/60',
  VERIFIER: 'bg-[#b42625]/15 text-[#b42625] border-[#b42625]/40 dark:text-[#ffb4b3]',
  CORRECTION: 'bg-[#f9d67a] text-[#462f5b] border-[#462f5b]/25',
  RAG: 'bg-[#d5d4ff] text-[#462f5b] border-[#462f5b]/25',
  TOOL: 'bg-[#f9d67a] text-[#462f5b] border-[#462f5b]/25',
};

export const ModelDecisionPanel: React.FC<ModelDecisionPanelProps> = ({ result }) => {
  const [expanded, setExpanded] = React.useState(true);

  const md = result.model_decision;
  const configuredModelId = md?.configured_model_id ?? result.configured_model_id ?? md?.actual_model_id ?? result.actual_model_id ?? 'unknown';
  const confirmedApiModelId = md?.confirmed_api_model_id ?? result.confirmed_api_model_id ?? null;
  const actualDisplay = md?.actual_model_display_name ?? result.actual_model_display_name ?? configuredModelId;
  const selectedTier = md?.selected_tier ?? result.selected_tier ?? 'MEDIUM';
  const selectionReason = md?.selection_reason ?? result.selection_reason ?? result.why_this_path;
  const complexity = md?.predicted_complexity ?? result.predicted_complexity ?? result.profile.complexity;
  const mlConfidence = md?.ml_confidence ?? result.profile.ml_confidence;
  const probs = md?.model_probabilities ?? result.model_probabilities ?? {};
  const candidates = md?.evaluated_candidates ?? result.evaluated_candidates ?? [];
  const executedStages = md?.executed_models ?? result.executed_models ?? [];
  const modelCalls = md?.model_calls ?? result.model_calls ?? [];
  const verifier = md?.verifier_model ?? result.verifier_model;
  const escalation = md?.escalation_model ?? result.escalation_model;
  const correctionInfo = md?.correction_info ?? result.correction_info;
  const verifierInitially = md?.verifier_included_initially ?? result.verifier_included_initially ?? false;
  const escTriggered = md?.escalation_triggered ?? result.escalation_triggered ?? ((result.escalations?.length ?? 0) > 0);

  return (
    <div
      data-testid="model-decision-panel"
      className="nr-animate-in rounded-2xl border border-[#462f5b]/15 bg-white/95 shadow-sm transition-shadow hover:shadow-md dark:border-[#d5d4ff]/15 dark:bg-[#231730]"
    >
      {/* Expandable Header */}
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="flex w-full flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-4 text-left transition hover:bg-[#d5d4ff]/35 dark:hover:bg-[#462f5b]/40"
      >
        <div className="flex items-center gap-3">
          {expanded ? (
            <ChevronDown className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
          ) : (
            <ChevronRight className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
          )}
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#d5d4ff] text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">
              Model Decision &amp; Explainability
            </h3>
            <p className="text-xs text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
              Why NeuroRoute Chose This Model • Candidate Comparison • Execution Stages
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`rounded-full border px-2.5 py-0.5 font-mono text-xs font-bold ${
              TIER_BADGE_STYLES[selectedTier] || 'border-[#462f5b]/30 bg-[#d5d4ff] text-[#462f5b]'
            }`}
          >
            {selectedTier}
          </span>
          <span className="rounded-lg border border-[#462f5b]/15 bg-[#d5d4ff]/45 px-2.5 py-1 font-mono text-xs font-semibold text-[#462f5b] dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-[#d5d4ff]">
            {actualDisplay} · {confirmedApiModelId ? `API: ${confirmedApiModelId}` : `Cfg: ${configuredModelId}`}
          </span>
        </div>
      </button>

      {expanded && (
        <div className="space-y-5 border-t border-[#462f5b]/15 p-5 dark:border-[#d5d4ff]/15">
          {/* 1. Why NeuroRoute Chose This Model */}
          <div className="rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/35 p-4 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124]/80">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                Why NeuroRoute Chose This Model
              </h4>
              <span className="font-mono text-[11px] font-semibold text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                Mode: {result.mode.toUpperCase()} ({result.provider})
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-[#462f5b]/15 bg-white p-3 dark:border-[#d5d4ff]/15 dark:bg-[#2a1c38]">
                <div className="text-[11px] font-medium text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Selected Model &amp; Identity</div>
                <div className="mt-0.5 text-sm font-bold text-[#462f5b] dark:text-white">
                  {actualDisplay}
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
                  Configured: <span className="font-semibold text-[#462f5b] dark:text-[#d5d4ff]">{configuredModelId}</span>
                </div>
                <div className="font-mono text-[11px] text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
                  Confirmed API ID:{' '}
                  <span className={confirmedApiModelId ? 'font-bold text-[#2f6f3b] dark:text-[#a2cca8]' : 'font-bold text-[#8a5d00] dark:text-[#f9d67a]'}>
                    {confirmedApiModelId || (result.mode === 'mock' ? 'Simulated (Mock)' : 'Unconfirmed')}
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-[#462f5b]/15 bg-white p-3 dark:border-[#d5d4ff]/15 dark:bg-[#2a1c38]">
                <div className="text-[11px] font-medium text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Model Tier &amp; ML Prediction</div>
                <div className="mt-0.5 flex items-center gap-2">
                  <span className="font-mono text-sm font-bold text-[#462f5b] dark:text-white">
                    Tier: {selectedTier}
                  </span>
                  <span className="rounded bg-[#462f5b] px-1.5 py-0.5 font-mono text-[10px] font-bold text-[#d5d4ff]">
                    ML Conf {(mlConfidence * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                  Complexity: {complexity.toFixed(3)} • Risk: {result.profile.risk.toFixed(3)}
                </div>
              </div>

              <div className="rounded-lg border border-[#462f5b]/15 bg-white p-3 dark:border-[#d5d4ff]/15 dark:bg-[#2a1c38]">
                <div className="text-[11px] font-medium text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Measured Execution Telemetry</div>
                <div className="mt-0.5 font-mono text-sm font-bold text-[#462f5b] dark:text-white">
                  {result.total_latency_ms.toFixed(1)} ms • ${result.total_cost_usd.toFixed(6)}
                </div>
                <div className="mt-0.5 font-mono text-[11px] text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                  Tokens: {result.total_tokens_in} in / {result.total_tokens_out} out (
                  {result.total_tokens_in + result.total_tokens_out} total)
                </div>
              </div>
            </div>

            <div className="mt-3 rounded-lg border border-[#462f5b]/15 bg-white p-3 text-xs leading-relaxed text-[#241630] dark:border-[#d5d4ff]/15 dark:bg-[#2a1c38] dark:text-[#f3f2ff]">
              <span className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">Why selected: </span>
              {selectionReason}
            </div>

            {Object.keys(probs).length > 0 && (
              <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px]">
                <span className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">ML Class Probabilities:</span>
                {Object.entries(probs).map(([cls, p]) => (
                  <span
                    key={cls}
                    className="rounded-md border border-[#462f5b]/20 bg-white px-2 py-0.5 font-mono font-semibold text-[#462f5b] dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38] dark:text-[#d5d4ff]"
                  >
                    {cls}: {(Number(p) * 100).toFixed(1)}%
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* 2. Execution Stages Actually Executed */}
          {executedStages.length > 0 && (
            <div>
              <div className="mb-2 flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                <Layers className="h-3.5 w-3.5 text-[#462f5b] dark:text-[#a2cca8]" />
                <span>Models &amp; Components Executed by Stage</span>
              </div>
              <div className="overflow-x-auto rounded-xl border border-[#462f5b]/15 dark:border-[#d5d4ff]/15">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#462f5b] text-[#d5d4ff]">
                    <tr>
                      <th className="px-3 py-2.5">Execution Stage</th>
                      <th className="px-3 py-2.5">Configured / Confirmed Model ID</th>
                      <th className="px-3 py-2.5">Tier</th>
                      <th className="px-3 py-2.5">Purpose</th>
                      <th className="px-3 py-2.5 text-right">Latency</th>
                      <th className="px-3 py-2.5 text-right">Tokens (In/Out)</th>
                      <th className="px-3 py-2.5 text-right">Cost</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#462f5b]/10 dark:divide-[#d5d4ff]/10">
                    {executedStages.map((st, idx) => (
                      <tr key={`${st.stage}-${st.attempt}-${idx}`} className="hover:bg-[#d5d4ff]/25 dark:hover:bg-[#462f5b]/30">
                        <td className="px-3 py-2 font-bold text-[#462f5b] dark:text-white">
                          {st.stage}
                        </td>
                        <td className="px-3 py-2">
                          <div className="font-semibold text-[#241630] dark:text-[#f3f2ff]">
                            {st.display_name}
                          </div>
                          <div className="font-mono text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                            Cfg: {st.configured_model_id || st.model_id}
                            {st.confirmed_api_model_id ? ` • API: ${st.confirmed_api_model_id}` : ''}
                          </div>
                        </td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                              TIER_BADGE_STYLES[st.tier] || 'border-[#462f5b]/25 bg-[#d5d4ff]/40 text-[#462f5b]'
                            }`}
                          >
                            {st.tier}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-[#462f5b]/80 dark:text-[#d5d4ff]/80">{st.purpose}</td>
                        <td className="px-3 py-2 text-right font-mono font-semibold">{st.latency_ms.toFixed(1)} ms</td>
                        <td className="px-3 py-2 text-right font-mono">
                          {st.tokens_in} / {st.tokens_out}
                        </td>
                        <td className="px-3 py-2 text-right font-mono font-semibold">${st.cost_usd.toFixed(6)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 2b. Per-Call Actual Model API Telemetry */}
          {modelCalls.length > 0 && (
            <div>
              <div className="mb-2 text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                Actual Model Call Telemetry ({modelCalls.length} call{modelCalls.length === 1 ? '' : 's'})
              </div>
              <div className="overflow-x-auto rounded-xl border border-[#462f5b]/15 dark:border-[#d5d4ff]/15">
                <table className="w-full text-left text-[11px]">
                  <thead className="bg-[#d5d4ff]/60 text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
                    <tr>
                      <th className="px-2.5 py-2">#</th>
                      <th className="px-2.5 py-2">Stage</th>
                      <th className="px-2.5 py-2">Provider</th>
                      <th className="px-2.5 py-2">Confirmed API ID</th>
                      <th className="px-2.5 py-2">Tier</th>
                      <th className="px-2.5 py-2 text-right">Tokens In/Out</th>
                      <th className="px-2.5 py-2 text-right">Latency</th>
                      <th className="px-2.5 py-2 text-right">Cost</th>
                      <th className="px-2.5 py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#462f5b]/10 font-mono dark:divide-[#d5d4ff]/10">
                    {modelCalls.map((mc) => (
                      <tr key={mc.call_index}>
                        <td className="px-2.5 py-1.5 text-[#462f5b]/70 dark:text-[#d5d4ff]/70">{mc.call_index}</td>
                        <td className="px-2.5 py-1.5 font-sans font-semibold text-[#241630] dark:text-white">{mc.stage}</td>
                        <td className="px-2.5 py-1.5 uppercase">{mc.provider}</td>
                        <td className="px-2.5 py-1.5">
                          <span className={mc.confirmed_api_model_id ? 'font-bold text-[#2f6f3b] dark:text-[#a2cca8]' : 'font-bold text-[#8a5d00] dark:text-[#f9d67a]'}>
                            {mc.confirmed_api_model_id || 'unconfirmed'}
                          </span>
                          <div className="text-[9px] text-[#462f5b]/65 dark:text-[#d5d4ff]/65">cfg: {mc.configured_model_id}</div>
                        </td>
                        <td className="px-2.5 py-1.5">{mc.model_tier}</td>
                        <td className="px-2.5 py-1.5 text-right">{mc.tokens_in} / {mc.tokens_out}</td>
                        <td className="px-2.5 py-1.5 text-right">{mc.latency_ms.toFixed(1)} ms</td>
                        <td className="px-2.5 py-1.5 text-right">${mc.cost_usd.toFixed(6)}</td>
                        <td className="px-2.5 py-1.5">
                          <span className={mc.status === 'completed' ? 'font-bold text-[#2f6f3b] dark:text-[#a2cca8]' : 'font-bold text-[#b42625]'}>
                            {mc.status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* 3. Candidate Models Evaluated & Why Others Were Not Selected */}
          {candidates.length > 0 && (
            <div>
              <h4 className="mb-2 text-xs font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                Candidate Models Evaluated by Routing Optimizer
              </h4>
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                {candidates.map((cand) => (
                  <div
                    key={cand.candidate_key}
                    className={`rounded-xl border p-3 text-xs transition ${
                      cand.selected
                        ? 'border-[#a2cca8] bg-[#a2cca8]/25 dark:border-[#a2cca8]/70 dark:bg-[#a2cca8]/15'
                        : 'border-[#462f5b]/15 bg-[#d5d4ff]/25 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/60'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        {cand.selected ? (
                          <CheckCircle2 className="h-4 w-4 shrink-0 text-[#462f5b] dark:text-[#a2cca8]" />
                        ) : (
                          <XCircle className="h-4 w-4 shrink-0 text-[#462f5b]/50 dark:text-[#d5d4ff]/50" />
                        )}
                        <div>
                          <span className="font-bold text-[#241630] dark:text-white">
                            {cand.display_name}
                          </span>
                          <span className="ml-2 font-mono text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                            [{cand.model_id}]
                          </span>
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5 font-mono text-[10px]">
                        <span
                          className={`rounded border px-1.5 py-0.5 font-bold ${
                            TIER_BADGE_STYLES[cand.tier] || 'border-[#462f5b]/30 text-[#462f5b]'
                          }`}
                        >
                          {cand.tier}
                        </span>
                        {cand.utility_score !== null && cand.utility_score !== undefined && (
                          <span className="rounded bg-[#462f5b] px-1.5 py-0.5 font-bold text-[#d5d4ff]">
                            U={cand.utility_score.toFixed(3)}
                          </span>
                        )}
                      </div>
                    </div>
                    <p className="mt-1.5 leading-relaxed text-[#241630]/85 dark:text-[#d5d4ff]/85">
                      {cand.reason}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* 4. Verification, Correction & Escalation Summaries (clearly separated) */}
          {(verifier || escalation || correctionInfo) && (
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              {verifier && (
                <div className="rounded-xl border border-[#b42625]/35 bg-[#b42625]/8 p-3 text-xs dark:bg-[#b42625]/15">
                  <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-bold text-[#b42625] dark:text-[#ffb4b3]">
                    <span className="flex items-center gap-1.5">
                      <ShieldCheck className="h-4 w-4" />
                      Verification: {verifier.display_name}
                    </span>
                    <span className="rounded bg-[#b42625] px-1.5 py-0.5 font-mono text-[10px] text-white">
                      {verifier.verdict_status || 'PASS'}
                    </span>
                  </div>
                  <p className="text-[#241630] dark:text-[#f3f2ff]">
                    Role: <strong>{verifierInitially ? 'Included in initial pathway (not an escalation)' : 'Added via escalation'}</strong>
                  </p>
                  <p className="text-[#241630] dark:text-[#f3f2ff]">
                    Agreement Estimate: <strong className="font-mono">{verifier.agreement_score}</strong> •{' '}
                    {verifier.latency_ms?.toFixed(1)} ms • ${Number(verifier.cost_usd || 0).toFixed(6)}
                  </p>
                  <p className="font-mono text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                    Cfg: {verifier.model_id} · Confirmed API: {verifier.confirmed_api_model_id || 'unconfirmed'}
                  </p>
                  {correctionInfo && (
                    <div className="mt-1.5 rounded border border-[#f9d67a] bg-[#f9d67a]/30 p-1.5 text-[11px] font-medium text-[#462f5b] dark:text-[#f9d67a]">
                      Correction Stage Executed ({correctionInfo.model_id}) — resolved: {correctionInfo.resolved_findings}
                    </div>
                  )}
                  {verifier.verdict && (
                    <p className="mt-1 text-[11px] text-[#462f5b]/80 dark:text-[#d5d4ff]/80">{verifier.verdict}</p>
                  )}
                </div>
              )}

              {escalation && escTriggered && (
                <div className="rounded-xl border border-[#f9d67a] bg-[#f9d67a]/25 p-3 text-xs dark:border-[#f9d67a]/60 dark:bg-[#f9d67a]/15">
                  <div className="mb-1 flex items-center gap-2 font-bold text-[#462f5b] dark:text-[#f9d67a]">
                    <ArrowUpRight className="h-4 w-4" />
                    <span>
                      Confidence-Gate Escalation: {escalation.display_name}
                    </span>
                  </div>
                  <p className="text-[#241630] dark:text-[#f3f2ff]">
                    {escalation.from_tier} → {escalation.to_tier} ({escalation.latency_ms?.toFixed(1)} ms)
                  </p>
                  <p className="font-mono text-[10px] text-[#462f5b]/75 dark:text-[#d5d4ff]/80">
                    Initial Conf: {escalation.initial_confidence !== undefined ? `${Math.round(escalation.initial_confidence * 100)}%` : '—'} ·{' '}
                    Threshold: {escalation.threshold !== undefined ? `${Math.round(escalation.threshold * 100)}%` : '—'} ·{' '}
                    Final Conf: {escalation.final_confidence !== undefined ? `${Math.round(escalation.final_confidence * 100)}%` : '—'}
                  </p>
                  <p className="mt-1 text-[11px] text-[#462f5b]/85 dark:text-[#d5d4ff]/85">{escalation.reason}</p>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
