import React from 'react';
import {
  Activity,
  BarChart3,
  History,
  Settings,
  Sun,
  Moon,
  Cpu,
  GitBranch,
} from 'lucide-react';
import { fetchHealth, updateSettingsApi } from './api';
import { HealthResponse, RuntimeSettings } from './types';
import { LiveRouterPage } from './components/LiveRouterPage';
import { BenchmarkPage } from './components/BenchmarkPage';
import { HistoryPage } from './components/HistoryPage';
import { QueryDecompositionPage } from './components/decomposition/QueryDecompositionPage';
import { SettingsDrawer } from './components/SettingsDrawer';

type Tab = 'live' | 'benchmark' | 'decomposition' | 'history';

const VALID_TABS: ReadonlySet<Tab> = new Set(['live', 'benchmark', 'decomposition', 'history']);

function resolveTabFromLocation(): Tab {
  if (typeof window === 'undefined') return 'live';
  const rawHash = window.location.hash.replace(/^#\/?/, '').toLowerCase();
  if (VALID_TABS.has(rawHash as Tab)) {
    return rawHash as Tab;
  }
  return 'live';
}

const DEFAULT_SETTINGS: RuntimeSettings = {
  mode: 'auto',
  provider: 'gemini',
  estimator_version: 'ml_ensemble',
  confidence_threshold: 0.75,
  max_total_latency_ms: 20000,
  max_total_cost_usd: 0.08,
  max_escalation_rounds: 2,
  confidence_weights: {
    self_consistency: 0.25,
    logprob_proxy: 0.15,
    verifier_agreement: 0.30,
    retrieval_similarity: 0.15,
    output_validity: 0.15,
  },
};

export function App() {
  const [tab, setTab] = React.useState<Tab>(resolveTabFromLocation);

  const navigateToTab = React.useCallback((nextTab: Tab) => {
    setTab(nextTab);
    if (typeof window !== 'undefined') {
      const targetHash = `#${nextTab}`;
      if (window.location.hash !== targetHash) {
        window.location.hash = targetHash;
      }
    }
  }, []);

  React.useEffect(() => {
    if (typeof window === 'undefined') return;
    if (window.location.hash === '#architecture' || window.location.pathname === '/architecture') {
      window.history.replaceState(null, '', '/');
    }
    const syncFromLocation = () => {
      setTab(resolveTabFromLocation());
    };
    window.addEventListener('hashchange', syncFromLocation);
    window.addEventListener('popstate', syncFromLocation);
    return () => {
      window.removeEventListener('hashchange', syncFromLocation);
      window.removeEventListener('popstate', syncFromLocation);
    };
  }, []);
  const [dark, setDark] = React.useState(false);
  const [settingsOpen, setSettingsOpen] = React.useState(false);
  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [settings, setSettings] = React.useState<RuntimeSettings>(DEFAULT_SETTINGS);
  const [activeMode, setActiveMode] = React.useState<'mock' | 'real'>('real');

  React.useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  React.useEffect(() => {
    fetchHealth()
      .then((h) => {
        setHealth(h);
        setSettings(h.settings);
        setActiveMode(h.active_mode);
      })
      .catch(() => {
        // Keep defaults if backend is starting
      });
  }, []);

  const handleSaveSettings = async (next: RuntimeSettings) => {
    setSettings(next);
    try {
      const res = await updateSettingsApi(next);
      setSettings(res.settings);
      setActiveMode(res.active_mode);
    } catch {
      // ignore
    }
  };

  const navItems: Array<{ id: Tab; label: string; icon: React.FC<{ className?: string }> }> = [
    { id: 'live', label: 'Live Router', icon: Activity },
    { id: 'benchmark', label: 'Benchmark', icon: BarChart3 },
    { id: 'decomposition', label: 'Query Decomposition', icon: GitBranch },
    { id: 'history', label: 'History & Retrain', icon: History },
  ];

  return (
    <div className="min-h-screen bg-[#d5d4ff] text-[#241630] transition-colors duration-200 dark:bg-[#1a1124] dark:text-[#f3f2ff]">
      <header className="sticky top-0 z-30 border-b border-[#d5d4ff]/20 bg-[#462f5b] text-white shadow-md shadow-[#462f5b]/20">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-[#d5d4ff]/30 bg-[#d5d4ff] text-[#462f5b] shadow-sm">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">NeuroRoute</h1>
              <p className="text-[11px] font-medium text-[#d5d4ff]/90">
                ML-Driven Self-Optimizing AI Inference
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1 rounded-xl border border-[#d5d4ff]/15 bg-[#352246] p-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => navigateToTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-all duration-150 ${
                    active
                      ? 'bg-[#d5d4ff] text-[#462f5b] shadow-sm'
                      : 'text-[#d5d4ff]/85 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <span
              className={`rounded-full px-3 py-1 text-[11px] font-bold tracking-wide shadow-sm ${
                activeMode === 'real'
                  ? 'bg-[#a2cca8] text-[#241630]'
                  : 'bg-[#f9d67a] text-[#462f5b]'
              }`}
              title={
                activeMode === 'real'
                  ? 'Using live Gemini API responses with measured latency & token counts'
                  : 'Running offline MOCK mode with simulated latency & cost'
              }
            >
              {activeMode === 'real' ? 'REAL GEMINI API' : 'MOCK MODE'}
            </span>

            <button
              onClick={() => setDark((d) => !d)}
              className="rounded-lg border border-[#d5d4ff]/25 bg-[#352246] p-2 text-[#d5d4ff] transition hover:bg-white/15 hover:text-white"
              aria-label="Toggle theme"
              title={dark ? 'Switch to Lavender Surface Theme' : 'Switch to Dark Purple Night Theme'}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            <button
              onClick={() => setSettingsOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#d5d4ff]/25 bg-[#352246] px-3 py-2 text-xs font-semibold text-[#d5d4ff] transition hover:bg-white/15 hover:text-white"
            >
              <Settings className="h-4 w-4" />
              <span className="hidden sm:inline">Settings</span>
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <div className={tab === 'live' ? 'block' : 'hidden'}>
          <LiveRouterPage settings={settings} />
        </div>
        <div className={tab === 'benchmark' ? 'block' : 'hidden'}>
          <BenchmarkPage settings={settings} />
        </div>
        <div className={tab === 'decomposition' ? 'block' : 'hidden'}>
          <QueryDecompositionPage settings={settings} activeMode={activeMode} />
        </div>
        {tab === 'history' && <HistoryPage />}
      </main>

      <SettingsDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        onSave={handleSaveSettings}
        apiKeysAvailable={health?.api_keys_available ?? { gemini: false, groq: false }}
        activeMode={activeMode}
        mlEvalMetrics={health?.ml_eval_metrics}
      />
    </div>
  );
}

export default App;
