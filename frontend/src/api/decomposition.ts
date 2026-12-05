import {
  DecompositionExecutionRecord,
  DecompositionHistorySummary,
  DecompositionPlan,
} from '../types/decomposition';

export async function createDecompositionPlanApi(payload: Record<string, any>): Promise<DecompositionPlan> {
  const res = await fetch('/api/decompose/plan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `Plan request failed (${res.status})`);
  }
  return res.json();
}

export async function runDecompositionStreamApi(
  payload: Record<string, any>,
  onEvent: (eventType: string, data: any) => void,
  signal?: AbortSignal
): Promise<DecompositionExecutionRecord> {
  const res = await fetch('/api/decompose/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    const txt = await res.text();
    throw new Error(txt || `Decomposition stream failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalRecord: DecompositionExecutionRecord | null = null;

  const processFrame = (frame: string) => {
    if (!frame.trim()) return;
    let evType = 'message';
    const dataLines: string[] = [];
    for (const line of frame.split('\n')) {
      const clean = line.replace(/\r$/, '');
      if (clean.startsWith('event:')) evType = clean.slice(6).trim();
      else if (clean.startsWith('data:')) dataLines.push(clean.slice(5).trim());
    }
    if (dataLines.length === 0) return;
    const parsed = JSON.parse(dataLines.join('\n'));
    onEvent(evType, parsed);
    if (evType === 'final_result' && parsed.record) {
      finalRecord = parsed.record as DecompositionExecutionRecord;
    } else if (evType === 'error') {
      throw new Error(parsed.message || 'Decomposition stream error');
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx = buffer.indexOf('\n\n');
    while (idx !== -1) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      processFrame(frame);
      idx = buffer.indexOf('\n\n');
    }
  }
  if (buffer.trim()) processFrame(buffer);
  if (!finalRecord) throw new Error('Stream ended without final decomposition result');
  return finalRecord;
}

export async function cancelDecompositionApi(executionId: string): Promise<{ cancelled: boolean }> {
  const res = await fetch(`/api/decompose/cancel/${encodeURIComponent(executionId)}`, {
    method: 'POST',
  });
  if (!res.ok) return { cancelled: false };
  return res.json();
}

export async function fetchDecompositionHistoryApi(limit = 30): Promise<DecompositionHistorySummary[]> {
  const res = await fetch(`/api/decompose/history?limit=${limit}`);
  if (!res.ok) return [];
  const data = await res.json();
  return data.runs || [];
}

export async function fetchDecompositionHistoryItemApi(
  executionId: string
): Promise<DecompositionExecutionRecord> {
  const res = await fetch(`/api/decompose/history/${encodeURIComponent(executionId)}`);
  if (!res.ok) throw new Error(`Failed to load decomposition record '${executionId}'`);
  return res.json();
}
