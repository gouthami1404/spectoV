import React from 'react';
import { X, Sliders, Cpu, ShieldCheck } from 'lucide-react';
import { RuntimeSettings } from '../types';

interface SettingsDrawerProps {
  open: boolean;
  onClose: () => void;
  settings: RuntimeSettings;
  onSave: (next: RuntimeSettings) => void;
  apiKeysAvailable: { gemini: boolean; groq: boolean };
  activeMode: 'mock' | 'real';
  mlEvalMetrics?: Record<string, number>;
}

export const SettingsDrawer: React.FC<SettingsDrawerProps> = ({
  open,
  onClose,
  settings,
  onSave,
  apiKeysAvailable,
  activeMode,
  mlEvalMetrics,
}) => {
  const [draft, setDraft] = React.useState<RuntimeSettings>(settings);

  React.useEffect(() => {
    setDraft(settings);
  }, [settings, open]);

  if (!open) return null;

  const hasAnyKey = apiKeysAvailable.gemini || apiKeysAvailable.groq;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-[#241630]/55 backdrop-blur-sm">
      <div className="h-full w-full max-w-md overflow-y-auto border-l border-[#462f5b]/20 bg-white p-6 shadow-2xl dark:border-[#d5d4ff]/20 dark:bg-[#231730]">
        <div className="mb-6 flex items-center justify-between border-b border-[#462f5b]/10 pb-4 dark:border-[#d5d4ff]/15">
          <div className="flex items-center gap-2">
            <Sliders className="h-5 w-5 text-[#462f5b] dark:text-[#d5d4ff]" />
            <h2 className="text-lg font-bold text-[#462f5b] dark:text-[#d5d4ff]">
              Safeguards &amp; Runtime Settings
            </h2>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#462f5b]/70 hover:bg-[#d5d4ff]/50 dark:text-[#d5d4ff]/80 dark:hover:bg-[#462f5b]"
            aria-label="Close settings"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-6">
          {/* Execution Mode */}
          <section className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-4 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                Execution Mode
              </span>
              <span
                className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${
                  activeMode === 'real'
                    ? 'bg-[#a2cca8] text-[#241630]'
                    : 'bg-[#f9d67a] text-[#462f5b]'
                }`}
              >
                Active: {activeMode.toUpperCase()}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {(['auto', 'real', 'mock'] as const).map((m) => {
                const disabled = m === 'real' && !hasAnyKey;
                return (
                  <button
                    key={m}
                    disabled={disabled}
                    onClick={() => setDraft({ ...draft, mode: m })}
                    className={`rounded-lg border px-3 py-2 text-xs font-semibold uppercase transition ${
                      draft.mode === m
                        ? 'border-[#462f5b] bg-[#462f5b] text-white shadow-sm dark:border-[#d5d4ff] dark:bg-[#d5d4ff] dark:text-[#462f5b]'
                        : 'border-[#462f5b]/20 bg-white text-[#462f5b] hover:bg-[#d5d4ff]/50 dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]/60'
                    } ${disabled ? 'cursor-not-allowed opacity-40' : ''}`}
                  >
                    {m}
                  </button>
                );
              })}
            </div>
            <p className="mt-2 text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
              API Keys (.env) — Gemini: {apiKeysAvailable.gemini ? 'Connected' : 'Not set'} | Groq:{' '}
              {apiKeysAvailable.groq ? 'Connected' : 'Not set'}. Real mode never silently falls back to mock outputs.
            </p>

            <div className="mt-3">
              <label className="mb-1 block text-xs font-semibold text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
                Real API Provider
              </label>
              <select
                value={draft.provider}
                onChange={(e) => setDraft({ ...draft, provider: e.target.value as 'gemini' | 'groq' })}
                className="w-full rounded-lg border border-[#462f5b]/25 bg-white px-3 py-2 text-sm text-[#241630] focus:border-[#462f5b] focus:outline-none dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38] dark:text-[#f3f2ff]"
              >
                <option value="gemini">Google Gemini (Small / Medium / Large / Verifier)</option>
                <option value="groq">Groq (Llama 3.1 / 3.3)</option>
              </select>
            </div>
          </section>

          {/* Autonomous ML Estimator Status (No Manual Model Selection) */}
          <section className="rounded-xl border border-[#462f5b]/25 bg-[#d5d4ff]/50 p-4 dark:border-[#d5d4ff]/25 dark:bg-[#462f5b]/40">
            <div className="mb-1.5 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
              <span className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                Autonomous ML Routing Policy
              </span>
            </div>
            <p className="text-xs text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
              Models, RAG retrieval, tools, and verification are always selected automatically by the
              trained sentence-transformer + scikit-learn ensemble and expected-utility optimizer.
              Manual model selection is disabled.
            </p>
            {mlEvalMetrics && mlEvalMetrics.held_out_test_accuracy !== undefined && (
              <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div className="rounded-lg bg-white/90 p-2 dark:bg-[#1a1124]/80">
                  <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Held-Out Test Acc</div>
                  <div className="font-bold text-[#462f5b] dark:text-[#a2cca8]">
                    {(mlEvalMetrics.held_out_test_accuracy * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg bg-white/90 p-2 dark:bg-[#1a1124]/80">
                  <div className="text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Complexity R²</div>
                  <div className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                    {mlEvalMetrics.held_out_complexity_r2?.toFixed(2)}
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* Operational Safeguards */}
          <section className="space-y-4 rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-4 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-[#462f5b] dark:text-[#a2cca8]" />
              <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                Operational Safeguards &amp; Budgets
              </h3>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span>Confidence Gate Threshold</span>
                <span className="font-mono font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                  {Math.round(draft.confidence_threshold * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.95}
                step={0.05}
                value={draft.confidence_threshold}
                onChange={(e) =>
                  setDraft({ ...draft, confidence_threshold: parseFloat(e.target.value) })
                }
                className="w-full accent-[#462f5b] dark:accent-[#d5d4ff]"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span>Max Latency Cap</span>
                <span className="font-mono font-bold">{draft.max_total_latency_ms} ms</span>
              </div>
              <input
                type="range"
                min={5000}
                max={40000}
                step={1000}
                value={draft.max_total_latency_ms}
                onChange={(e) =>
                  setDraft({ ...draft, max_total_latency_ms: parseInt(e.target.value, 10) })
                }
                className="w-full accent-[#462f5b] dark:accent-[#d5d4ff]"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span>Max Cost Cap</span>
                <span className="font-mono font-bold">${draft.max_total_cost_usd.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={0.005}
                max={0.25}
                step={0.005}
                value={draft.max_total_cost_usd}
                onChange={(e) =>
                  setDraft({ ...draft, max_total_cost_usd: parseFloat(e.target.value) })
                }
                className="w-full accent-[#462f5b] dark:accent-[#d5d4ff]"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs">
                <span>Max Escalation Rounds</span>
                <span className="font-mono font-bold">{draft.max_escalation_rounds}</span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={1}
                value={draft.max_escalation_rounds}
                onChange={(e) =>
                  setDraft({ ...draft, max_escalation_rounds: parseInt(e.target.value, 10) })
                }
                className="w-full accent-[#462f5b] dark:accent-[#d5d4ff]"
              />
            </div>
          </section>

          <button
            onClick={() => {
              onSave(draft);
              onClose();
            }}
            className="w-full rounded-xl bg-[#462f5b] py-2.5 text-sm font-semibold text-white shadow-md shadow-[#462f5b]/25 transition hover:bg-[#573b71] dark:bg-[#d5d4ff] dark:text-[#462f5b] dark:hover:bg-white"
          >
            Apply Settings
          </button>
        </div>
      </div>
    </div>
  );
};
