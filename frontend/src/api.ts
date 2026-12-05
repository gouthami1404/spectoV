import {
  BenchmarkProgress,
  BenchmarkResult,
  BenchmarkRow,
  HealthResponse,
  RouteResponse,
  RuntimeSettings,
  UploadedDocumentInfo,
} from './types';

export function uploadDocumentApi(
  file: File,
  sessionId: string,
  mode: string,
  onProgress?: (pct: number) => void
): Promise<UploadedDocumentInfo> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    form.append('session_id', sessionId);
    if (mode) form.append('mode', mode);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/upload');

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };

    xhr.onload = () => {
      try {
        const body = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(body as UploadedDocumentInfo);
        } else {
          reject(new Error(body.detail || `Upload failed (${xhr.status})`));
        }
      } catch {
        reject(new Error(`Upload failed (${xhr.status})`));
      }
    };

    xhr.onerror = () => reject(new Error('Network error during file upload'));
    xhr.send(form);
  });
}

export async function fetchSessionUploadsApi(sessionId: string): Promise<UploadedDocumentInfo[]> {
  const res = await fetch(`/api/uploads?session_id=${encodeURIComponent(sessionId)}`);
  if (!res.ok) return [];
  const data = await res.json();
  return data.documents || [];
}

export async function deleteUploadedDocApi(docId: string): Promise<void> {
  const res = await fetch(`/api/uploads/${encodeURIComponent(docId)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to remove uploaded file');
}

export async function clearSessionUploadsApi(sessionId: string): Promise<void> {
  const res = await fetch(`/api/uploads/session/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to clear session uploads');
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error('Failed to fetch backend health');
  return res.json();
}

export async function updateSettingsApi(
  settings: RuntimeSettings
): Promise<{ settings: RuntimeSettings; active_mode: 'mock' | 'real' }> {
  const res = await fetch('/api/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settings),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || 'Failed to update settings');
  }
  return res.json();
}

export async function runStreamRoute(
  payload: Record<string, any>,
  onEvent: (eventType: string, data: any) => void,
  signal?: AbortSignal
): Promise<RouteResponse> {
  let res: Response;
  try {
    res = await fetch('/api/route/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      throw new Error('Request cancelled (replaced by newer query)');
    }
    throw new Error(`Backend unavailable: unable to reach /api/route/stream (${err?.message || 'network error'})`);
  }

  if (!res.ok || !res.body) {
    throw new Error(await extractHttpError(res, 'Stream request failed'));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalResponse: RouteResponse | null = null;

  const processFrame = (frame: string) => {
    if (!frame.trim()) return;
    let evType = 'message';
    const dataLines: string[] = [];
    for (const line of frame.split('\n')) {
      if (line.startsWith('event:')) {
        evType = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const dataStr = dataLines.join('\n');
    const parsed = JSON.parse(dataStr);
    onEvent(evType, parsed);
    if (evType === 'final_result' && parsed.response) {
      finalResponse = parsed.response as RouteResponse;
    }
    if (evType === 'error') {
      throw new Error(parsed.message || 'Execution error');
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split('\n\n');
    buffer = frames.pop() ?? '';

    for (const frame of frames) {
      processFrame(frame);
    }
  }

  // Flush any trailing SSE frame left in buffer at EOF
  if (buffer.trim()) {
    processFrame(buffer);
  }

  if (!finalResponse) {
    throw new Error('Stream ended without final_result');
  }
  return finalResponse;
}

async function extractHttpError(res: Response, fallbackMsg: string): Promise<string> {
  try {
    const raw = await res.text();
    if (!raw) return `${fallbackMsg} (HTTP ${res.status})`;
    try {
      const parsed = JSON.parse(raw);
      return parsed.detail || parsed.message || `${fallbackMsg} (HTTP ${res.status})`;
    } catch {
      return `${fallbackMsg} (HTTP ${res.status}): ${raw.slice(0, 220)}`;
    }
  } catch {
    return `${fallbackMsg} (HTTP ${res.status})`;
  }
}

export async function runBenchmarkApi(body: {
  mode?: 'auto' | 'mock' | 'real';
  sample_size?: number;
  confidence_threshold?: number;
}): Promise<BenchmarkResult> {
  let res: Response;
  try {
    res = await fetch('/api/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch (err: any) {
    throw new Error(
      `Backend unavailable: unable to reach /api/benchmark (${err?.message || 'network error'}). Make sure the FastAPI server is running on port 8000.`
    );
  }
  if (!res.ok) {
    throw new Error(await extractHttpError(res, 'Benchmark request failed'));
  }
  return res.json();
}

export async function runBenchmarkStreamApi(
  body: {
    mode?: 'auto' | 'mock' | 'real';
    sample_size?: number;
    confidence_threshold?: number;
  },
  callbacks: {
    onProgress?: (progress: BenchmarkProgress) => void;
    onRow?: (row: BenchmarkRow) => void;
  },
  signal?: AbortSignal
): Promise<BenchmarkResult> {
  let res: Response;
  try {
    res = await fetch('/api/benchmark/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      throw new Error('Benchmark cancelled');
    }
    throw new Error(
      `Backend unavailable: unable to connect to /api/benchmark/stream (${err?.message || 'network error'}). Ensure the FastAPI server is running on port 8000.`
    );
  }

  if (!res.ok || !res.body) {
    throw new Error(await extractHttpError(res, 'Benchmark stream failed'));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalResponse: BenchmarkResult | null = null;

  const processFrame = (frame: string) => {
    if (!frame.trim()) return;
    let evType = 'message';
    let dataStr = '';
    for (const line of frame.split('\n')) {
      if (line.startsWith('event:')) {
        evType = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataStr += line.slice(5).trim();
      }
    }
    if (!dataStr) return;
    const parsed = JSON.parse(dataStr);
    if (evType === 'error') {
      throw new Error(parsed.message || 'Benchmark execution failed');
    }
    if (evType === 'benchmark_started' || evType === 'query_stage' || evType === 'query_completed') {
      callbacks.onProgress?.({
        benchmark_id: parsed.benchmark_id,
        total_queries: parsed.total_queries ?? 0,
        completed_queries: parsed.completed_queries ?? 0,
        neuroroute_completed: parsed.neuroroute_completed ?? 0,
        baseline_completed: parsed.baseline_completed ?? 0,
        failed_queries: parsed.failed_queries ?? 0,
        progress_pct: parsed.progress_pct ?? 0,
        current_stage: parsed.current_stage ?? 'Running...',
        mode: parsed.mode,
        provider: parsed.provider,
      });
      if (evType === 'query_completed' && parsed.row) {
        callbacks.onRow?.(parsed.row as BenchmarkRow);
      }
    }
    if (evType === 'final_result' && parsed.response) {
      finalResponse = parsed.response as BenchmarkResult;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split('\n\n');
    buffer = frames.pop() ?? '';
    for (const frame of frames) {
      processFrame(frame);
    }
  }

  if (buffer.trim()) {
    processFrame(buffer);
  }

  if (!finalResponse) {
    throw new Error('Benchmark stream closed before returning final results. Please check backend logs.');
  }
  return finalResponse;
}

export async function fetchBenchmarksApi(): Promise<{
  count: number;
  benchmarks: BenchmarkResult[];
}> {
  const res = await fetch('/api/benchmarks?limit=20');
  if (!res.ok) throw new Error(await extractHttpError(res, 'Failed to fetch saved benchmarks'));
  return res.json();
}

export async function fetchHistoryApi(): Promise<{
  count: number;
  runs: RouteResponse[];
  tier_telemetry: Record<string, Record<string, number>>;
}> {
  const res = await fetch('/api/history?limit=100');
  if (!res.ok) throw new Error('Failed to fetch run history');
  return res.json();
}

export async function submitFeedbackApi(runId: string, rating: -1 | 0 | 1, note?: string): Promise<void> {
  const res = await fetch('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_id: runId, rating, note }),
  });
  if (!res.ok) throw new Error('Failed to save feedback');
}

export async function retrainEstimatorApi(): Promise<{
  status: string;
  before_test_accuracy_pct: number;
  after_test_accuracy_pct: number;
  before_macro_f1: number;
  after_macro_f1: number;
  total_samples: number;
  validated_runs_incorporated: number;
  rejected_unverified_runs: number;
  promoted_examples: Array<{
    query: string;
    previous_hint: string;
    validated_label: string;
    escalations: number;
    feedback_rating: number | null;
  }>;
  eval_metrics: Record<string, number>;
  embedding_backend: string;
}> {
  const res = await fetch('/api/retrain', { method: 'POST' });
  if (!res.ok) throw new Error('Retrain request failed');
  return res.json();
}
