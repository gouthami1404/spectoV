import React from 'react';
import {
  Send,
  Paperclip,
  X,
  Zap,
  DollarSign,
  Clock,
  ShieldCheck,
  AlertTriangle,
  ArrowUpRight,
  Info,
  Sparkles,
  ThumbsUp,
  ThumbsDown,
  FileText,
  Image as ImageIcon,
  Volume2,
  UploadCloud,
  CheckCircle2,
  Trash2,
} from 'lucide-react';
import {
  deleteUploadedDocApi,
  fetchSessionUploadsApi,
  runStreamRoute,
  submitFeedbackApi,
  uploadDocumentApi,
} from '../api';
import {
  ComplexityProfile,
  ConfidenceBreakdown,
  EscalationEvent,
  ExecutionGraph,
  GraphNodeSpec,
  NodeExecutionMetric,
  RouteResponse,
  RuntimeSettings,
  UploadedDocumentInfo,
} from '../types';
import { PathGraph } from './PathGraph';
import { ModelDecisionPanel } from './ModelDecisionPanel';
import { liveRouterStore, useLiveRouterStore } from '../store/liveRouterStore';

const EXAMPLE_CHIPS = [
  {
    tag: 'Easy',
    color: 'border-[#a2cca8] bg-[#a2cca8]/30 text-[#241630] dark:bg-[#a2cca8]/15 dark:text-[#a2cca8]',
    query: 'What is the capital of France?',
    simulateLowConf: false,
  },
  {
    tag: 'Math Tool',
    color: 'border-[#f9d67a] bg-[#f9d67a]/35 text-[#462f5b] dark:bg-[#f9d67a]/15 dark:text-[#f9d67a]',
    query: 'Calculate 28 * 14 and explain the result.',
    simulateLowConf: false,
  },
  {
    tag: 'Factual / RAG',
    color: 'border-[#462f5b]/25 bg-[#d5d4ff]/70 text-[#462f5b] dark:border-[#d5d4ff]/35 dark:bg-[#462f5b] dark:text-[#d5d4ff]',
    query: 'Explain how Retrieval-Augmented Generation reduces hallucinations.',
    simulateLowConf: false,
  },
  {
    tag: 'High-Risk Medical',
    color: 'border-[#b42625]/45 bg-[#b42625]/12 text-[#b42625] dark:bg-[#b42625]/25 dark:text-[#ffb4b3]',
    query: 'Can a patient taking warfarin safely take ibuprofen? Explain the bleeding risks.',
    simulateLowConf: false,
  },
  {
    tag: 'Escalation Demo',
    color: 'border-[#462f5b] bg-[#462f5b] text-[#d5d4ff] dark:border-[#d5d4ff]/40',
    query: 'What is the capital of France?',
    simulateLowConf: true,
  },
];

const ALLOWED_EXT_RE = /\.(pdf|png|jpe?g|webp|wav|mp3|ogg|m4a)$/i;
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

const PDF_QA_CHIPS = [
  'Summarize this document.',
  'What are the main findings?',
  'Extract all important figures and statistics.',
  'Answer using only the uploaded document: what recommendations are given?',
];

const IMAGE_QA_CHIPS = [
  'Explain the information shown in this screenshot.',
  'Extract the text from this image.',
  'Explain the diagram or chart.',
];

interface LiveRouterPageProps {
  settings: RuntimeSettings;
}

export const LiveRouterPage: React.FC<LiveRouterPageProps> = ({ settings }) => {
  const [sessionId, setSessionId] = React.useState<string>(() =>
    `sess-${Math.random().toString(36).slice(2, 10)}`
  );

  const [query, setQuery] = React.useState('');
  const [simulateLowConf, setSimulateLowConf] = React.useState(false);
  const [uploadedDocs, setUploadedDocs] = React.useState<UploadedDocumentInfo[]>([]);
  const [activeDocId, setActiveDocId] = React.useState<string | null>(null);
  const [docContextCleared, setDocContextCleared] = React.useState(false);
  const [imagePreviews, setImagePreviews] = React.useState<Record<string, string>>({});
  const [uploadStatus, setUploadStatus] = React.useState<{
    state: 'idle' | 'uploading' | 'processing' | 'success' | 'error';
    filename?: string;
    fileType?: string;
    sizeBytes?: number;
    progress: number;
    message?: string;
  }>({ state: 'idle', progress: 0 });
  const [dragActive, setDragActive] = React.useState(false);
  const [expandedPreviewId, setExpandedPreviewId] = React.useState<string | null>(null);
  const [expandedConfSignals, setExpandedConfSignals] = React.useState<Record<string, boolean>>({});
  const [showConfFormula, setShowConfFormula] = React.useState(false);

  const routerState = useLiveRouterStore();
  const {
    loading,
    error,
    graphStatus,
    graphError,
    graph: liveGraph,
    runningNodeId,
    metrics: liveMetrics,
    profile: liveProfile,
    confidence: liveConfidence,
    escalations: liveEscalations,
    finalResult,
    selectedNodeId,
    feedbackSent,
  } = routerState;

  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const streamAbortRef = React.useRef<AbortController | null>(null);

  React.useEffect(() => {
    fetchSessionUploadsApi(sessionId)
      .then((docs) => {
        setUploadedDocs(docs);
        if (docs.length === 0) {
          setActiveDocId(null);
        }
      })
      .catch(() => {});
  }, [sessionId]);

  const processSelectedFile = async (file: File) => {
    if (!ALLOWED_EXT_RE.test(file.name)) {
      const msg = `Unsupported file '${file.name}'. Allowed formats: PDF (.pdf), Images (.png, .jpg, .jpeg, .webp), Audio (.wav, .mp3, .ogg).`;
      setUploadStatus({ state: 'error', filename: file.name, sizeBytes: file.size, progress: 0, message: msg });
      return;
    }
    if (file.size === 0) {
      const msg = `File '${file.name}' is empty (0 bytes).`;
      setUploadStatus({ state: 'error', filename: file.name, sizeBytes: 0, progress: 0, message: msg });
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      const msg = `File '${file.name}' exceeds the 25 MB upload limit.`;
      setUploadStatus({ state: 'error', filename: file.name, sizeBytes: file.size, progress: 0, message: msg });
      return;
    }

    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    const guessType = ext === 'pdf' ? 'PDF' : ['wav', 'mp3', 'ogg', 'm4a'].includes(ext) ? 'AUDIO' : 'IMAGE';

    let previewUrl: string | null = null;
    if (guessType === 'IMAGE') {
      previewUrl = URL.createObjectURL(file);
    }

    setUploadStatus({
      state: 'uploading',
      filename: file.name,
      fileType: guessType,
      sizeBytes: file.size,
      progress: 5,
      message: `Uploading ${file.name}...`,
    });

    try {
      const docInfo = await uploadDocumentApi(file, sessionId, settings.mode, (pct) => {
        setUploadStatus((prev) => ({
          ...prev,
          state: pct >= 100 ? 'processing' : 'uploading',
          progress: pct,
          message:
            pct >= 100
              ? `Processing ${file.name} (extracting text / OCR / generating embeddings)...`
              : `Uploading ${file.name} (${pct}%)...`,
        }));
      });

      setUploadedDocs((prev) => [docInfo, ...prev.filter((d) => d.doc_id !== docInfo.doc_id)]);
      setActiveDocId(docInfo.doc_id);
      setDocContextCleared(false);
      if (previewUrl) {
        setImagePreviews((prev) => ({ ...prev, [docInfo.doc_id]: previewUrl! }));
      }
      setUploadStatus({
        state: 'success',
        filename: docInfo.filename,
        fileType: docInfo.file_type.toUpperCase(),
        sizeBytes: docInfo.size_bytes,
        progress: 100,
        message: `Processed ${docInfo.filename} (${docInfo.page_count} page(s), ${docInfo.chunk_count} indexed chunks via ${docInfo.extraction_method}).`,
      });
    } catch (err: any) {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      const msg = err?.message || `Failed to process '${file.name}'.`;
      setUploadStatus({
        state: 'error',
        filename: file.name,
        fileType: guessType,
        sizeBytes: file.size,
        progress: 0,
        message: msg,
      });
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      processSelectedFile(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      processSelectedFile(file);
    }
  };

  const handleRemoveUploadedDoc = async (docId: string) => {
    try {
      await deleteUploadedDocApi(docId);
      setUploadedDocs((prev) => {
        const remaining = prev.filter((d) => d.doc_id !== docId);
        if (activeDocId === docId) {
          setActiveDocId(remaining[0]?.doc_id ?? null);
        }
        return remaining;
      });
      if (imagePreviews[docId]) {
        URL.revokeObjectURL(imagePreviews[docId]);
        setImagePreviews((prev) => {
          const copy = { ...prev };
          delete copy[docId];
          return copy;
        });
      }
    } catch (err: any) {
      liveRouterStore.failExecution(liveRouterStore.getSnapshot().activeExecutionId || 'upload-rm', err?.message || 'Could not remove document.');
    }
  };

  const handleClearDocumentContext = () => {
    setActiveDocId(null);
    setDocContextCleared(true);
  };

  const handleNewSession = () => {
    Object.values(imagePreviews).forEach((url) => URL.revokeObjectURL(url));
    setImagePreviews({});
    setUploadedDocs([]);
    setActiveDocId(null);
    setDocContextCleared(false);
    setExpandedPreviewId(null);
    setUploadStatus({ state: 'idle', progress: 0 });
    setSessionId(`sess-${Math.random().toString(36).slice(2, 10)}`);
  };

  const activeDoc = React.useMemo(() => {
    if (docContextCleared || !activeDocId) return null;
    return uploadedDocs.find((d) => d.doc_id === activeDocId) ?? null;
  }, [uploadedDocs, activeDocId, docContextCleared]);

  const executeQuery = async (
    textOverride?: string,
    lowConfOverride?: boolean,
    allowExternalFallback?: boolean | null
  ) => {
    const q = (textOverride ?? query).trim();
    if (!q) return;
    const useLowConf = lowConfOverride !== undefined ? lowConfOverride : simulateLowConf;

    // Abort any older in-flight query stream so stale events can never overwrite the new DAG
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
    }
    const controller = new AbortController();
    streamAbortRef.current = controller;

    const executionId = `exec-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
    liveRouterStore.startExecution(executionId, q);

    try {
      const payload: Record<string, any> = {
        query: q,
        session_id: sessionId,
        active_doc_id: activeDoc ? activeDoc.doc_id : '',
        use_document_rag: Boolean(activeDoc),
        client_execution_id: executionId,
        mode: settings.mode,
        provider: settings.provider,
        confidence_threshold: settings.confidence_threshold,
        max_total_latency_ms: settings.max_total_latency_ms,
        max_total_cost_usd: settings.max_total_cost_usd,
        max_escalation_rounds: settings.max_escalation_rounds,
        simulate_low_confidence: useLowConf,
      };
      if (allowExternalFallback !== undefined && allowExternalFallback !== null) {
        payload.allow_external_fallback = allowExternalFallback;
      }

      const res = await runStreamRoute(
        payload,
        (evType, data) => {
          liveRouterStore.handleStreamEvent(executionId, evType, data);
        },
        controller.signal
      );
      liveRouterStore.applyFinalResponse(executionId, res);
    } catch (err: any) {
      liveRouterStore.failExecution(executionId, err?.message || 'Failed to route query');
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      liveRouterStore.finishExecution(executionId);
    }
  };

  const handleFeedback = async (rating: -1 | 1) => {
    if (!finalResult) return;
    try {
      await submitFeedbackApi(finalResult.run_id, rating);
      liveRouterStore.setFeedbackSent(rating);
    } catch {
      // ignore
    }
  };

  const activeGraph = liveGraph ?? finalResult?.graph ?? null;
  const activeConfidence = finalResult?.confidence ?? liveConfidence;
  const activeProfile = finalResult?.profile ?? liveProfile;
  const activeEscalations = finalResult?.escalations ?? liveEscalations;

  // Always derive selectedNode directly from the active graph so Node Inspector stays synchronized
  const selectedNode: GraphNodeSpec | null = React.useMemo(() => {
    if (!selectedNodeId || !activeGraph) return null;
    return activeGraph.nodes.find((n) => n.id === selectedNodeId) ?? null;
  }, [selectedNodeId, activeGraph]);

  const selectedMetric = React.useMemo(() => {
    if (!selectedNode) return null;
    const all = finalResult?.node_metrics ?? liveMetrics;
    const matches = all.filter((m) => m.node_id === selectedNode.id);
    return matches[matches.length - 1] ?? null;
  }, [selectedNode, finalResult, liveMetrics]);

  const nodeDiag = React.useMemo(() => {
    const direct =
      selectedNode?.metadata?.routing_diagnostics ??
      selectedMetric?.metadata?.routing_diagnostics;
    if (direct && typeof direct === 'object') {
      return direct as Record<string, any>;
    }
    const fallbackNode = activeGraph?.nodes.find(
      (n) => n.metadata && typeof n.metadata.routing_diagnostics === 'object'
    );
    if (fallbackNode?.metadata?.routing_diagnostics) {
      return fallbackNode.metadata.routing_diagnostics as Record<string, any>;
    }
    return null;
  }, [selectedNode, selectedMetric, activeGraph]);

  return (
    <div className="nr-animate-in space-y-6">
      {/* Query Input & Multimodal Upload Bar */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        className={`rounded-2xl border bg-white/95 p-5 shadow-sm transition-all dark:bg-[#231730] ${
          dragActive
            ? 'border-[#462f5b] ring-2 ring-[#462f5b]/35 bg-[#d5d4ff]/40 dark:border-[#d5d4ff] dark:ring-[#d5d4ff]/35'
            : 'border-[#462f5b]/15 dark:border-[#d5d4ff]/15'
        }`}
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#462f5b] dark:text-[#d5d4ff]">
            <Sparkles className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
            <span>
              Autonomous ML + Utility Routing — Drop or upload PDFs, Screenshots, Images, or Audio to query their content.
            </span>
          </div>
          <span className="font-mono text-[10px] text-[#462f5b]/65 dark:text-[#d5d4ff]/65">
            Supported: .pdf, .png, .jpg, .jpeg, .webp, .wav, .mp3, .ogg
          </span>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            executeQuery();
          }}
          className="flex flex-col gap-3 sm:flex-row"
        >
          <div className="relative flex-1">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                activeDoc
                  ? `Ask a question about ${activeDoc.filename} or any general topic...`
                  : 'Ask anything or drop a PDF / image / screenshot / audio file here...'
              }
              className="w-full rounded-xl border border-[#462f5b]/25 bg-[#d5d4ff]/20 px-4 py-3 pr-12 text-sm text-[#241630] placeholder-[#462f5b]/50 transition focus:border-[#462f5b] focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#462f5b]/15 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-[#f3f2ff] dark:placeholder-[#d5d4ff]/45 dark:focus:border-[#d5d4ff]"
            />
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.png,.jpg,.jpeg,.webp,.wav,.mp3,.ogg,.m4a"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              title="Upload PDF, image/screenshot, or audio"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-[#462f5b]/65 transition hover:bg-[#d5d4ff]/60 hover:text-[#462f5b] dark:text-[#d5d4ff]/70 dark:hover:bg-[#462f5b] dark:hover:text-white"
            >
              <Paperclip className="h-4 w-4" />
            </button>
          </div>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#462f5b]/25 bg-[#d5d4ff]/50 px-4 py-3 text-xs font-semibold text-[#462f5b] transition hover:bg-[#d5d4ff] dark:border-[#d5d4ff]/25 dark:bg-[#1a1124] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]"
          >
            <UploadCloud className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
            Upload File
          </button>
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#462f5b] px-6 py-3 text-sm font-semibold text-white shadow-md shadow-[#462f5b]/25 transition hover:bg-[#573b71] disabled:cursor-not-allowed disabled:opacity-50 dark:bg-[#d5d4ff] dark:text-[#462f5b] dark:hover:bg-white"
          >
            <Send className="h-4 w-4" />
            {loading ? 'Routing...' : 'Route Query'}
          </button>
        </form>

        {/* Conditional Document RAG Status & Session Isolation Bar */}
        <div
          data-testid="document-rag-status-bar"
          className={`mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3.5 py-2 text-xs ${
            activeDoc
              ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:border-[#a2cca8]/60 dark:bg-[#a2cca8]/15 dark:text-[#a2cca8]'
              : 'border-[#462f5b]/15 bg-[#d5d4ff]/25 text-[#462f5b] dark:border-[#d5d4ff]/15 dark:bg-[#1a1124] dark:text-[#d5d4ff]'
          }`}
        >
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                activeDoc ? 'bg-[#2f6f3b] dark:bg-[#a2cca8]' : 'bg-[#462f5b]/60 dark:bg-[#d5d4ff]/60'
              }`}
            />
            <span className="font-semibold">
              {activeDoc
                ? `MODE B: Strict Document-Grounded – ${activeDoc.filename}`
                : 'MODE A: ML Adaptive Routing (No document uploaded)'}
            </span>
            {activeDoc && (
              <span className="font-mono text-[10px] opacity-80">
                ({activeDoc.doc_id} · {activeDoc.page_count}p · {activeDoc.chunk_count} chunks)
              </span>
            )}
            <span className="rounded bg-[#462f5b]/10 px-1.5 py-0.5 font-mono text-[10px] text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]">
              Session: {sessionId}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {uploadedDocs.length > 0 && (
              <select
                aria-label="Select active uploaded document"
                value={activeDoc?.doc_id ?? ''}
                onChange={(e) => {
                  const val = e.target.value;
                  if (!val) {
                    handleClearDocumentContext();
                  } else {
                    setActiveDocId(val);
                    setDocContextCleared(false);
                  }
                }}
                className="rounded-lg border border-[#462f5b]/25 bg-white px-2 py-1 text-[11px] font-medium text-[#462f5b] dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38] dark:text-[#d5d4ff]"
              >
                <option value="">None (Document RAG Inactive)</option>
                {uploadedDocs.map((d) => (
                  <option key={d.doc_id} value={d.doc_id}>
                    {d.filename} ({d.page_count}p)
                  </option>
                ))}
              </select>
            )}
            {activeDoc && (
              <>
                <button
                  type="button"
                  onClick={handleClearDocumentContext}
                  className="rounded-lg border border-[#462f5b]/25 bg-white px-2 py-1 text-[11px] font-semibold text-[#462f5b] hover:bg-[#d5d4ff]/50 dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]"
                >
                  Clear Context
                </button>
                <button
                  type="button"
                  onClick={() => handleRemoveUploadedDoc(activeDoc.doc_id)}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#b42625]/40 bg-[#b42625]/10 px-2 py-1 text-[11px] font-semibold text-[#b42625] hover:bg-[#b42625]/20 dark:text-[#ffb4b3]"
                >
                  <X className="h-3 w-3" />
                  Remove Active
                </button>
              </>
            )}
            <button
              type="button"
              onClick={handleNewSession}
              className="rounded-lg border border-[#462f5b]/25 bg-[#462f5b] px-2.5 py-1 text-[11px] font-semibold text-[#d5d4ff] transition hover:bg-[#573b71] dark:border-[#d5d4ff]/25"
            >
              New Session
            </button>
          </div>
        </div>

        {/* Upload Progress & Status Banner */}
        {uploadStatus.state !== 'idle' && (
          <div
            className={`mt-3 rounded-xl border p-3 text-xs ${
              uploadStatus.state === 'error'
                ? 'border-[#b42625] bg-[#b42625]/10 text-[#b42625] dark:text-[#ffb4b3]'
                : uploadStatus.state === 'success'
                ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/15 dark:text-[#a2cca8]'
                : 'border-[#f9d67a] bg-[#f9d67a]/25 text-[#462f5b] dark:bg-[#f9d67a]/15 dark:text-[#f9d67a]'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 font-semibold">
                {uploadStatus.state === 'success' && <CheckCircle2 className="h-4 w-4 shrink-0" />}
                <span>{uploadStatus.message}</span>
              </div>
              {uploadStatus.sizeBytes !== undefined && (
                <span className="font-mono text-[11px] opacity-80">
                  {uploadStatus.fileType} • {formatBytes(uploadStatus.sizeBytes)}
                </span>
              )}
            </div>
            {(uploadStatus.state === 'uploading' || uploadStatus.state === 'processing') && (
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#462f5b]/20 dark:bg-[#1a1124]">
                <div
                  className="h-full bg-[#462f5b] transition-all duration-200 dark:bg-[#f9d67a]"
                  style={{ width: `${uploadStatus.progress}%` }}
                />
              </div>
            )}
          </div>
        )}

        {/* Uploaded Documents / Images / Audio Preview List */}
        {uploadedDocs.length > 0 && (
          <div className="mt-3 space-y-2">
            <div className="flex flex-wrap gap-2.5">
              {uploadedDocs.map((doc) => {
                const imgThumb = imagePreviews[doc.doc_id];
                const isExpanded = expandedPreviewId === doc.doc_id;
                const isSelected = activeDoc?.doc_id === doc.doc_id;
                return (
                  <div
                    key={doc.doc_id}
                    className={`flex max-w-sm flex-col rounded-xl border p-2.5 text-xs transition ${
                      isSelected
                        ? 'border-[#a2cca8] bg-[#a2cca8]/20 dark:bg-[#a2cca8]/10'
                        : 'border-[#462f5b]/15 bg-[#d5d4ff]/20 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]'
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      {doc.file_type === 'image' && imgThumb ? (
                        <img
                          src={imgThumb}
                          alt={doc.filename}
                          className="h-11 w-11 shrink-0 rounded-lg border border-[#462f5b]/25 object-cover"
                        />
                      ) : doc.file_type === 'pdf' ? (
                        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-[#b42625]/15 text-[#b42625] dark:text-[#ffb4b3]">
                          <FileText className="h-5 w-5" />
                        </div>
                      ) : doc.file_type === 'image' ? (
                        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-[#d5d4ff] text-[#462f5b]">
                          <ImageIcon className="h-5 w-5" />
                        </div>
                      ) : (
                        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-[#462f5b] text-[#d5d4ff]">
                          <Volume2 className="h-5 w-5" />
                        </div>
                      )}

                      <div className="min-w-0 flex-1">
                        <div className="truncate font-bold text-[#241630] dark:text-white">
                          {doc.filename}
                        </div>
                        <div className="font-mono text-[11px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                          {doc.file_type.toUpperCase()} • {formatBytes(doc.size_bytes)} • {doc.page_count}p •{' '}
                          {doc.chunk_count} chunks
                        </div>
                        <div className="text-[10px] font-semibold text-[#462f5b] dark:text-[#a2cca8]">
                          {doc.extraction_method}
                          {doc.ocr_pages.length > 0 ? ` (OCR p.${doc.ocr_pages.join(',')})` : ''}
                        </div>
                      </div>

                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => {
                            setActiveDocId(isSelected ? null : doc.doc_id);
                            setDocContextCleared(isSelected);
                          }}
                          className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                            isSelected
                              ? 'bg-[#a2cca8] text-[#241630]'
                              : 'text-[#462f5b]/75 hover:bg-[#d5d4ff]/60 dark:text-[#d5d4ff]/75 dark:hover:bg-[#462f5b]'
                          }`}
                        >
                          {isSelected ? 'Active' : 'Use'}
                        </button>
                        <button
                          type="button"
                          onClick={() => setExpandedPreviewId(isExpanded ? null : doc.doc_id)}
                          className="rounded px-1.5 py-0.5 text-[10px] font-bold text-[#462f5b] hover:bg-[#d5d4ff] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]"
                        >
                          {isExpanded ? 'Hide' : 'Preview'}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRemoveUploadedDoc(doc.doc_id)}
                          title="Remove document from session"
                          className="rounded p-1 text-[#462f5b]/60 hover:bg-[#b42625]/15 hover:text-[#b42625] dark:text-[#d5d4ff]/60"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>

                    {isExpanded && doc.preview_text && (
                      <div className="mt-2 max-h-28 overflow-y-auto rounded-lg border border-[#462f5b]/15 bg-white p-2 font-mono text-[10px] text-[#241630] whitespace-pre-wrap dark:border-[#d5d4ff]/15 dark:bg-[#231730] dark:text-[#f3f2ff]">
                        {doc.preview_text}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Suggested QA Chips for active uploaded file */}
            {activeDoc && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-[11px] font-semibold text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                  Ask about {activeDoc.filename}:
                </span>
                {(activeDoc.file_type === 'image' ? IMAGE_QA_CHIPS : PDF_QA_CHIPS).map((pq) => (
                  <button
                    key={pq}
                    type="button"
                    disabled={loading}
                    onClick={() => {
                      setQuery(pq);
                      executeQuery(pq);
                    }}
                    className="rounded-full border border-[#462f5b]/25 bg-[#d5d4ff]/60 px-2.5 py-0.5 text-[11px] font-medium text-[#462f5b] transition hover:bg-[#d5d4ff] dark:border-[#d5d4ff]/25 dark:bg-[#462f5b] dark:text-[#d5d4ff]"
                  >
                    {pq}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_CHIPS.map((chip) => (
              <button
                key={chip.tag}
                type="button"
                disabled={loading}
                onClick={() => {
                  setQuery(chip.query);
                  setSimulateLowConf(chip.simulateLowConf);
                  executeQuery(chip.query, chip.simulateLowConf);
                }}
                className={`rounded-full border px-3 py-1 text-xs font-semibold transition hover:-translate-y-0.5 hover:shadow-sm ${chip.color}`}
              >
                {chip.tag}
              </button>
            ))}
          </div>

          <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
            <input
              type="checkbox"
              checked={simulateLowConf}
              onChange={(e) => setSimulateLowConf(e.target.checked)}
              className="rounded accent-[#462f5b] dark:accent-[#f9d67a]"
            />
            <span>Simulate low initial confidence (test escalation)</span>
          </label>
        </div>

        {error && (
          <div className="mt-3 rounded-xl border-2 border-[#b42625] bg-[#b42625]/10 px-4 py-2.5 text-sm font-medium text-[#b42625] dark:bg-[#b42625]/20 dark:text-[#ffb4b3]">
            {error}
          </div>
        )}
      </div>

      {/* Metrics Bar */}
      {(finalResult || activeConfidence) && (
        <div className="nr-animate-in grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
            <div className="flex items-center justify-between text-xs font-semibold text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
              <span>Measured Latency</span>
              <Clock className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[#462f5b] dark:text-white">
              {finalResult ? `${finalResult.total_latency_ms.toFixed(0)} ms` : '...'}
            </div>
            {finalResult && (
              <div className="mt-1 text-xs font-semibold text-[#2f6f3b] dark:text-[#a2cca8]">
                {finalResult.baseline_comparison.latency_saved_pct >= 0
                  ? `${finalResult.baseline_comparison.latency_saved_pct}% faster vs est. Large`
                  : `${Math.abs(finalResult.baseline_comparison.latency_saved_pct)}% slower vs est. Large`}
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
            <div className="flex items-center justify-between text-xs font-semibold text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
              <span>API Cost &amp; Tokens</span>
              <DollarSign className="h-4 w-4 text-[#2f6f3b] dark:text-[#a2cca8]" />
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[#462f5b] dark:text-white">
              {finalResult ? `$${finalResult.total_cost_usd.toFixed(6)}` : '...'}
            </div>
            {finalResult && (
              <div className="mt-1 text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                Tokens: {finalResult.total_tokens_in} in / {finalResult.total_tokens_out} out (est.{' '}
                {finalResult.baseline_comparison.cost_saved_pct}% saved)
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-4 shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
            <div className="flex items-center justify-between text-xs font-semibold text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
              <span>Estimated Confidence</span>
              <ShieldCheck className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
            </div>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="font-mono text-2xl font-bold text-[#462f5b] dark:text-white">
                {activeConfidence ? `${Math.round(activeConfidence.overall_score * 100)}%` : '...'}
              </span>
              {activeConfidence && (
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                    activeConfidence.passed
                      ? 'bg-[#a2cca8] text-[#241630]'
                      : 'bg-[#b42625] text-white'
                  }`}
                >
                  {activeConfidence.passed ? 'Gate Passed' : 'Below Gate'}
                </span>
              )}
            </div>
            <div className="mt-1 text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
              Gate threshold: {Math.round((activeConfidence?.threshold ?? settings.confidence_threshold) * 100)}%
            </div>
          </div>

          <div className="rounded-2xl border border-[#462f5b]/25 bg-[#462f5b] p-4 text-white shadow-sm transition hover:shadow-md dark:border-[#d5d4ff]/20">
            <div className="flex items-center justify-between text-xs font-semibold text-[#d5d4ff]">
              <span>Final Tier &amp; Escalations</span>
              <Zap className="h-4 w-4 text-[#f9d67a]" />
            </div>
            <div className="mt-1 text-lg font-bold text-white">
              {finalResult ? finalResult.final_tier_label : liveGraph?.tier_label ?? '...'}
            </div>
            <div className="mt-1 text-xs text-[#d5d4ff]/85">
              Escalations: <span className="font-mono font-bold text-[#f9d67a]">{activeEscalations.length}</span>
            </div>
          </div>
        </div>
      )}

      {/* Interactive DAG Graph + Node Inspector */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <div className="lg:col-span-2 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
              Dynamic Computational DAG (Click any node to inspect)
            </h2>
            {activeGraph && (
              <div className="flex flex-wrap items-center gap-2">
                {activeGraph.graph_id && (
                  <span className="rounded-lg border border-[#462f5b]/15 bg-white/80 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#462f5b] dark:border-[#d5d4ff]/15 dark:bg-[#231730] dark:text-[#d5d4ff]">
                    {activeGraph.graph_id} ({activeGraph.nodes.length} nodes / {activeGraph.edges.length} edges)
                  </span>
                )}
                <span className="rounded-lg bg-[#462f5b] px-2.5 py-1 font-mono text-xs font-semibold text-[#d5d4ff] shadow-sm">
                  {activeGraph.pathway_summary}
                </span>
              </div>
            )}
          </div>
          <PathGraph
            graph={activeGraph}
            runningNodeId={runningNodeId}
            selectedNodeId={selectedNode?.id ?? null}
            onSelectNode={(n) => liveRouterStore.selectNode(n.id)}
            status={graphStatus}
            errorMessage={graphError ?? error}
          />
        </div>

        {/* Node Inspector Side Panel */}
        <div className="rounded-2xl border border-[#462f5b]/15 bg-white/95 p-4 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
          <div className="mb-3 flex items-center gap-2 border-b border-[#462f5b]/15 pb-2.5 dark:border-[#d5d4ff]/15">
            <Info className="h-4 w-4 text-[#462f5b] dark:text-[#d5d4ff]" />
            <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">Node Inspector</h3>
          </div>
          {!selectedNode ? (
            <p className="text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
              Click any node in the graph (active or greyed-out skipped) to inspect why it was
              selected or skipped, its model ID, measured latency, token counts, cost, and output.
            </p>
          ) : (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold text-[#462f5b] dark:text-white">
                  {selectedNode.label}
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-bold uppercase ${
                    !selectedNode.included
                      ? 'bg-[#462f5b]/10 text-[#462f5b]/70 dark:bg-white/10 dark:text-[#d5d4ff]/70'
                      : selectedNode.status === 'failed'
                      ? 'bg-[#b42625] text-white'
                      : selectedNode.status === 'running'
                      ? 'bg-[#f9d67a] text-[#462f5b]'
                      : selectedNode.status === 'completed'
                      ? 'bg-[#a2cca8] text-[#241630]'
                      : 'bg-[#d5d4ff] text-[#462f5b]'
                  }`}
                >
                  {selectedNode.included ? selectedNode.status : 'Skipped'}
                </span>
              </div>

              <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/30 p-3 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
                <div className="mb-1 text-[11px] font-bold uppercase text-[#462f5b] dark:text-[#d5d4ff]">
                  Decision Rationale
                </div>
                <p className="text-[#241630] dark:text-[#f3f2ff]">{selectedNode.reason}</p>
              </div>

              {selectedMetric && (
                <div className="grid grid-cols-2 gap-2 font-mono">
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Latency</div>
                    <div className="font-bold">{selectedMetric.latency_ms.toFixed(1)} ms</div>
                  </div>
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Cost</div>
                    <div className="font-bold">${selectedMetric.cost_usd.toFixed(6)}</div>
                  </div>
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Tokens In / Out</div>
                    <div className="font-bold">
                      {selectedMetric.tokens_in} / {selectedMetric.tokens_out}
                    </div>
                  </div>
                  <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]">
                    <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Model / Backend</div>
                    <div className="truncate font-bold">
                      {selectedNode.model_id || selectedMetric.metadata?.model_name || selectedMetric.node_type}
                    </div>
                  </div>
                </div>
              )}

              {!selectedMetric && selectedNode.model_id && (
                <div className="rounded-lg border border-[#462f5b]/15 p-2 font-mono dark:border-[#d5d4ff]/15">
                  <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Model / Component ID</div>
                  <div className="truncate font-bold">{selectedNode.model_id}</div>
                </div>
              )}

              {(selectedNode.metadata?.routing_diagnostics ||
                (nodeDiag &&
                  ['estimator', 'small', 'medium', 'large', 'verifier'].includes(selectedNode.id))) &&
                nodeDiag && (
                  <div className="space-y-2.5 rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/35 p-3 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124]">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-bold uppercase text-[#462f5b] dark:text-[#d5d4ff]">
                        Routing &amp; Utility Diagnostics
                      </span>
                      <span className="font-mono text-[10px] text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                        Complexity {Number(nodeDiag.predicted_complexity ?? activeProfile?.complexity ?? 0).toFixed(2)}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
                      <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                        <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">ML Predicted Tier</div>
                        <div className="font-bold text-[#462f5b] dark:text-white">
                          {nodeDiag.ml_predicted_tier || activeProfile?.tier_hint || '—'}
                        </div>
                      </div>
                      <div className="rounded-lg border border-[#462f5b]/15 bg-white p-2 dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                        <div className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Final Selected Tier</div>
                        <div className="font-bold text-[#462f5b] dark:text-[#a2cca8]">
                          {finalResult?.final_tier_label ??
                            (typeof nodeDiag.final_selected_tier === 'number'
                              ? `Tier ${nodeDiag.final_selected_tier}`
                              : nodeDiag.final_selected_tier || activeGraph?.tier_label || '—')}
                        </div>
                      </div>
                    </div>

                    {(nodeDiag.configured_model_id || nodeDiag.actual_model_id || selectedNode.model_id || finalResult?.model_decision?.configured_model_id) && (
                      <div className="space-y-0.5 rounded-lg border border-[#462f5b]/15 bg-white px-2.5 py-1.5 font-mono text-[11px] dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                        <div>
                          <span className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Configured Model: </span>
                          <span className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                            {selectedNode.model_id ||
                              nodeDiag.configured_model_id ||
                              nodeDiag.actual_model_id ||
                              finalResult?.model_decision?.configured_model_id}
                          </span>
                        </div>
                        {(selectedMetric?.metadata?.confirmed_api_model_id || nodeDiag.confirmed_api_model_id) && (
                          <div>
                            <span className="text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">Confirmed API ID: </span>
                            <span className="font-bold text-[#2f6f3b] dark:text-[#a2cca8]">
                              {selectedMetric?.metadata?.confirmed_api_model_id || nodeDiag.confirmed_api_model_id}
                            </span>
                          </div>
                        )}
                      </div>
                    )}

                    {nodeDiag.tier_probabilities && (
                      <div className="space-y-1">
                        <div className="text-[10px] font-bold uppercase text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                          ML Tier Probabilities
                        </div>
                        <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px]">
                          {Object.entries(nodeDiag.tier_probabilities as Record<string, number>).map(
                            ([label, prob]) => (
                              <div
                                key={label}
                                className="flex items-center justify-between rounded bg-white px-2 py-1 dark:bg-[#231730]"
                              >
                                <span className="capitalize text-[#462f5b]/75 dark:text-[#d5d4ff]/75">{label}</span>
                                <span className="font-bold text-[#462f5b] dark:text-white">
                                  {(Number(prob) * 100).toFixed(1)}%
                                </span>
                              </div>
                            )
                          )}
                        </div>
                      </div>
                    )}

                    {Array.isArray(nodeDiag.candidate_utilities) &&
                      nodeDiag.candidate_utilities.length > 0 && (
                        <div className="space-y-1">
                          <div className="text-[10px] font-bold uppercase text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                            Utility Score by Candidate Tier
                          </div>
                          <div className="space-y-1 font-mono text-[10px]">
                            {(nodeDiag.candidate_utilities as Array<Record<string, any>>).map(
                              (cand) => (
                                <div
                                  key={cand.candidate_key}
                                  className={`flex items-center justify-between rounded px-2 py-1 ${
                                    cand.selected
                                      ? 'border border-[#a2cca8] bg-[#a2cca8]/30 font-bold text-[#241630] dark:bg-[#a2cca8]/20 dark:text-[#a2cca8]'
                                      : 'bg-white text-[#462f5b]/75 dark:bg-[#231730] dark:text-[#d5d4ff]/75'
                                  }`}
                                >
                                  <span className="truncate pr-2">
                                    {cand.display_name}
                                    {cand.selected ? ' (selected)' : ''}
                                  </span>
                                  <span className="font-semibold">
                                    U={Number(cand.expected_utility ?? 0).toFixed(4)}
                                  </span>
                                </div>
                              )
                            )}
                          </div>
                        </div>
                      )}

                    {nodeDiag.optimal_tier_explanation && (
                      <div className="rounded-lg bg-white p-2 text-[11px] text-[#241630] dark:bg-[#231730] dark:text-[#f3f2ff]">
                        <span className="font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                          Why Optimal:{' '}
                        </span>
                        {nodeDiag.optimal_tier_explanation}
                      </div>
                    )}
                  </div>
                )}

              {(selectedNode.error || selectedMetric?.metadata?.error) && (
                <div className="rounded-xl border border-[#b42625] bg-[#b42625]/10 p-3 text-[#b42625] dark:text-[#ffb4b3]">
                  <div className="mb-1 text-[11px] font-bold uppercase">
                    Execution Error
                  </div>
                  <p className="whitespace-pre-wrap text-[11px]">
                    {selectedNode.error || String(selectedMetric?.metadata?.error)}
                  </p>
                </div>
              )}

              {selectedMetric?.output_snippet && (
                <div className="rounded-xl border border-[#462f5b]/15 p-3 dark:border-[#d5d4ff]/15">
                  <div className="mb-1 text-[11px] font-bold uppercase text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                    Output Snippet
                  </div>
                  <p className="whitespace-pre-wrap text-[#241630] dark:text-[#f3f2ff]">
                    {selectedMetric.output_snippet}
                  </p>
                </div>
              )}

              {selectedMetric?.metadata?.passages && (
                <div className="space-y-1.5">
                  <div className="text-[11px] font-bold uppercase text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                    Retrieved Chunks ({selectedMetric.metadata.passages.length})
                  </div>
                  {selectedMetric.metadata.passages.map((p: any, idx: number) => (
                    <div
                      key={p.chunk_id || p.id || idx}
                      className="rounded-lg border border-[#462f5b]/20 bg-[#d5d4ff]/35 p-2 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124]"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1 font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                        <span>{p.title || p.filename || p.chunk_id}</span>
                        <span className="font-mono text-[10px]">
                          {((p.similarity_score ?? p.similarity ?? 0) * 100).toFixed(0)}% ·{' '}
                          {p.included_in_prompt ? 'in prompt' : 'not in prompt'}
                        </span>
                      </div>
                      <div className="mt-0.5 font-mono text-[9px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                        {p.source_type || (p.is_uploaded ? 'uploaded_document' : 'knowledge_base')} · chunk={p.chunk_id || p.id}
                        {p.doc_id ? ` · doc=${p.doc_id}` : ''}
                        {p.page_number ? ` · p.${p.page_number}` : ''}
                      </div>
                      <p className="mt-0.5 line-clamp-2 text-[11px] text-[#241630]/80 dark:text-[#d5d4ff]/80">{p.retrieved_text || p.content}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Answer + ML Explanation & Feature Influence + Confidence + Escalation */}
      {(finalResult || activeProfile) && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Answer & ML Decision Card */}
          <div className="space-y-5">
            {finalResult && (
              <div className="nr-animate-in rounded-2xl border border-[#462f5b]/15 bg-white p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                      Model Response
                    </h3>
                    {finalResult.operating_mode && (
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-bold ${
                          finalResult.operating_mode === 'EXTERNAL_FALLBACK'
                            ? 'border-[#e66514]/50 bg-[#e66514]/15 text-[#b42625] dark:text-[#f9d67a]'
                            : finalResult.operating_mode === 'STRICT_DOCUMENT_GROUNDED'
                            ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/20 dark:text-[#a2cca8]'
                            : 'border-[#462f5b]/25 bg-[#d5d4ff]/60 text-[#462f5b] dark:border-[#d5d4ff]/30 dark:bg-[#462f5b]/60 dark:text-[#d5d4ff]'
                        }`}
                      >
                        {finalResult.operating_mode === 'STRICT_DOCUMENT_GROUNDED'
                          ? 'MODE B: STRICT DOC GROUNDED'
                          : finalResult.operating_mode === 'EXTERNAL_FALLBACK'
                          ? 'EXTERNAL AI FALLBACK'
                          : 'MODE A: ML ROUTING'}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-xs font-bold ${
                        finalResult.mode === 'real'
                          ? finalResult.success
                            ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/20 dark:text-[#a2cca8]'
                            : 'border-[#b42625]/60 bg-[#b42625]/15 text-[#b42625] dark:text-[#f9a8a8]'
                          : 'border-[#f9d67a] bg-[#f9d67a]/30 text-[#462f5b] dark:bg-[#f9d67a]/20 dark:text-[#f9d67a]'
                      }`}
                    >
                      {finalResult.mode === 'real'
                        ? finalResult.success
                          ? `REAL API (${finalResult.provider})`
                          : `REAL API ERROR (${finalResult.provider})`
                        : 'MOCK MODE (Simulated)'}
                    </span>

                    <div className="flex items-center gap-1 border-l border-[#462f5b]/20 pl-2 dark:border-[#d5d4ff]/20">
                      <button
                        onClick={() => handleFeedback(1)}
                        title="Mark routing/answer helpful for controlled retraining"
                        className={`rounded p-1 transition ${
                          feedbackSent === 1
                            ? 'bg-[#a2cca8]/40 text-[#241630] dark:bg-[#a2cca8]/25 dark:text-[#a2cca8]'
                            : 'text-[#462f5b]/55 hover:bg-[#d5d4ff]/40 hover:text-[#462f5b] dark:text-[#d5d4ff]/60 dark:hover:bg-[#462f5b]/50 dark:hover:text-[#a2cca8]'
                        }`}
                      >
                        <ThumbsUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        onClick={() => handleFeedback(-1)}
                        title="Flag insufficient routing/answer for controlled retraining"
                        className={`rounded p-1 transition ${
                          feedbackSent === -1
                            ? 'bg-[#b42625]/20 text-[#b42625] dark:text-[#f9a8a8]'
                            : 'text-[#462f5b]/55 hover:bg-[#b42625]/10 hover:text-[#b42625] dark:text-[#d5d4ff]/60 dark:hover:text-[#f9a8a8]'
                        }`}
                      >
                        <ThumbsDown className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
                {finalResult.external_answer_used && (
                  <div className="mb-3 rounded-xl border border-[#e66514]/50 bg-[#f9d67a]/25 px-3.5 py-2 text-xs font-bold text-[#b42625] dark:bg-[#e66514]/15 dark:text-[#f9d67a]">
                    External AI Answer – Not Found in Uploaded Document.
                  </div>
                )}

                {finalResult.awaiting_external_consent && (
                  <div className="mb-3 rounded-xl border border-[#f9d67a] bg-[#f9d67a]/20 p-3.5 text-xs space-y-2.5 dark:bg-[#f9d67a]/10">
                    <div className="font-bold text-[#462f5b] dark:text-[#f9d67a]">
                      Document Evidence Gate: NO_RELEVANT_EVIDENCE
                    </div>
                    <p className="text-[#241630] dark:text-[#f3f2ff]">
                      No relevant information was found in the active uploaded document, so general Gemini generation was blocked.
                      Would you like NeuroRoute to answer using external Gemini general knowledge?
                    </p>
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        disabled={loading}
                        onClick={() => executeQuery(finalResult.query, false, true)}
                        className="rounded-lg bg-[#f9d67a] px-3 py-1.5 text-xs font-bold text-[#241630] shadow-sm transition hover:bg-[#f9d67a]/85 disabled:opacity-50"
                      >
                        Use External Gemini Knowledge
                      </button>
                      <button
                        type="button"
                        disabled={loading}
                        onClick={() => executeQuery(finalResult.query, false, false)}
                        className="rounded-lg border border-[#462f5b]/30 bg-white px-3 py-1.5 text-xs font-semibold text-[#462f5b] transition hover:bg-[#d5d4ff]/40 disabled:opacity-50 dark:border-[#d5d4ff]/30 dark:bg-[#1a1124] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]/40"
                      >
                        Decline (Keep Document-Only Response)
                      </button>
                    </div>
                  </div>
                )}

                {finalResult.external_fallback_declined && (
                  <div className="mb-3 rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/35 px-3.5 py-2 text-xs font-medium text-[#462f5b] dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-[#d5d4ff]">
                    External AI fallback declined by user — returning document-only evidence-missing result.
                  </div>
                )}

                <div className="whitespace-pre-wrap text-sm leading-relaxed text-[#241630] dark:text-[#f3f2ff]">
                  {finalResult.answer}
                </div>
              </div>
            )}

            <div className="nr-animate-in rounded-2xl border border-[#462f5b]/25 bg-white p-5 shadow-sm dark:border-[#d5d4ff]/20 dark:bg-[#231730]">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                  ML Prediction &amp; Utility Routing
                </h3>
                {activeProfile && (
                  <span className="rounded-md border border-[#462f5b]/20 bg-[#d5d4ff]/50 px-2 py-0.5 font-mono text-[11px] font-semibold text-[#462f5b] dark:border-[#d5d4ff]/25 dark:bg-[#462f5b]/60 dark:text-[#d5d4ff]">
                    {activeProfile.estimator_used} | ML Conf {Math.round(activeProfile.ml_confidence * 100)}%
                  </span>
                )}
              </div>
              <p className="text-sm text-[#462f5b]/90 dark:text-[#d5d4ff]/90">
                {finalResult?.why_this_path ?? 'Running trained ML ensemble...'}
              </p>

              {activeProfile && (
                <div className="mt-4 space-y-3">
                  <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                    <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                      <div className="text-[10px] font-semibold uppercase tracking-wide text-[#462f5b]/70 dark:text-[#d5d4ff]/65">Complexity</div>
                      <div className="font-mono font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                        {activeProfile.complexity.toFixed(2)}
                      </div>
                    </div>
                    <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                      <div className="text-[10px] font-semibold uppercase tracking-wide text-[#462f5b]/70 dark:text-[#d5d4ff]/65">Learned Risk</div>
                      <div
                        className={`font-mono font-bold ${
                          activeProfile.risk >= 0.65
                            ? 'text-[#b42625] dark:text-[#f9a8a8]'
                            : 'text-[#241630] dark:text-[#a2cca8]'
                        }`}
                      >
                        {activeProfile.risk.toFixed(2)}
                      </div>
                    </div>
                    <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                      <div className="text-[10px] font-semibold uppercase tracking-wide text-[#462f5b]/70 dark:text-[#d5d4ff]/65">P(Retrieval)</div>
                      <div className="font-mono font-bold text-[#462f5b] dark:text-[#d5d4ff]">
                        {(activeProfile.retrieval_prob * 100).toFixed(0)}%
                      </div>
                    </div>
                    <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                      <div className="text-[10px] font-semibold uppercase tracking-wide text-[#462f5b]/70 dark:text-[#d5d4ff]/65">P(Tool)</div>
                      <div className="font-mono font-bold text-[#462f5b] dark:text-[#f9d67a]">
                        {(activeProfile.tool_prob * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>

                  {activeProfile.feature_influences?.length > 0 && (
                    <div>
                      <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wide text-[#462f5b]/75 dark:text-[#d5d4ff]/70">
                        Top Learned ML Feature Influences
                      </div>
                      <div className="space-y-1">
                        {activeProfile.feature_influences.slice(0, 4).map((inf) => (
                          <div
                            key={inf.feature}
                            className="flex items-center justify-between rounded-lg border border-[#462f5b]/10 bg-[#d5d4ff]/20 px-2.5 py-1.5 text-[11px] dark:border-[#d5d4ff]/10 dark:bg-[#1a1124]/70"
                          >
                            <span className="text-[#241630] dark:text-[#f3f2ff]">{inf.description}</span>
                            <span
                              className={`font-mono font-bold ${
                                inf.contribution >= 0
                                  ? 'text-[#241630] dark:text-[#a2cca8]'
                                  : 'text-[#462f5b]/70 dark:text-[#d5d4ff]/65'
                              }`}
                            >
                              {inf.contribution >= 0 ? '+' : ''}
                              {inf.contribution.toFixed(2)}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {liveGraph?.utility_scores && Object.keys(liveGraph.utility_scores).length > 0 && (
                    <div>
                      <div className="mb-1 text-[11px] font-bold uppercase tracking-wide text-[#462f5b]/75 dark:text-[#d5d4ff]/70">
                        Candidate Graph Expected Utility Scores
                      </div>
                      <div className="flex flex-wrap gap-2 font-mono text-[11px]">
                        {Object.entries(liveGraph.utility_scores).map(([k, v]) => (
                          <span
                            key={k}
                            className="rounded-lg border border-[#462f5b]/20 bg-[#d5d4ff]/30 px-2 py-0.5 text-[#462f5b] dark:border-[#d5d4ff]/20 dark:bg-[#1a1124]/80 dark:text-[#d5d4ff]"
                          >
                            {k}: <strong>{v.toFixed(3)}</strong>
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                  {(finalResult?.retrieval_result || finalResult?.rag_decision) && (() => {
                    const ret = finalResult.retrieval_result;
                    const rag = finalResult.rag_decision;
                    const chunks = ret?.chunks ?? rag?.chunks ?? [];
                    const totalChunks = ret?.total_retrieved_count ?? rag?.retrieved_chunk_count ?? chunks.length;
                    const promptChunks = ret?.prompt_included_count ?? rag?.prompt_included_count ?? chunks.filter((c) => c.included_in_prompt).length;
                    const uploadedCnt = ret?.uploaded_chunk_count ?? rag?.uploaded_chunk_count ?? 0;
                    const kbCnt = ret?.kb_chunk_count ?? rag?.kb_chunk_count ?? 0;
                    const upActive = ret?.uploaded_doc_rag_active ?? rag?.uploaded_doc_rag_active ?? false;
                    const kbActive = ret?.kb_rag_active ?? rag?.kb_rag_active ?? false;
                    const modeStr = ret?.rag_mode ?? rag?.rag_mode ?? 'none';
                    const stateStr = ret?.state ?? rag?.state ?? 'none';
                    const ragStatus = ret?.rag_status ?? rag?.rag_status ?? stateStr.toUpperCase();
                    const docThresh = ret?.doc_relevance_threshold ?? rag?.doc_relevance_threshold ?? 0.25;
                    const maxRel = ret?.max_relevance ?? rag?.max_relevance ?? 0;
                    const partialEv = ret?.partial_evidence ?? rag?.partial_evidence ?? false;
                    const reasonStr = ret?.reason ?? rag?.reason ?? '';
                    return (
                      <div className="rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/20 p-3 text-[11px] space-y-2 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-bold uppercase tracking-wide text-[#462f5b] dark:text-[#d5d4ff]">
                            RAG Activation &amp; Source Isolation
                          </span>
                          <span
                            className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-bold ${
                              ragStatus === 'NO_RELEVANT_EVIDENCE' || ragStatus === 'PROCESSING_INCOMPLETE'
                                ? 'border-[#b42625]/50 bg-[#b42625]/15 text-[#b42625] dark:text-[#f9a8a8]'
                                : (ret?.activate_rag ?? rag?.activate_rag)
                                ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/20 dark:text-[#a2cca8]'
                                : 'border-[#462f5b]/20 bg-white text-[#462f5b]/75 dark:border-[#d5d4ff]/20 dark:bg-[#231730] dark:text-[#d5d4ff]/75'
                            }`}
                          >
                            {ragStatus} ({modeStr})
                          </span>
                        </div>
                        <div className="text-[#241630] dark:text-[#f3f2ff]">{reasonStr}</div>
                        {partialEv && (
                          <div className="rounded-lg border border-[#f9d67a] bg-[#f9d67a]/25 px-2.5 py-1 text-[10px] font-medium text-[#462f5b] dark:bg-[#f9d67a]/15 dark:text-[#f9d67a]">
                            Partial Evidence: Uploaded document covers only part of this query; unsupported facts are omitted.
                          </div>
                        )}
                        <div className="grid grid-cols-2 gap-2 font-mono text-[10px]">
                          <div className={`rounded-lg border px-2 py-1 font-semibold ${upActive ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/15 dark:text-[#a2cca8]' : 'border-[#462f5b]/15 bg-white text-[#462f5b]/70 dark:border-[#d5d4ff]/15 dark:bg-[#231730] dark:text-[#d5d4ff]/65'}`}>
                            Uploaded-Doc RAG: {upActive ? `Active (${uploadedCnt} chunk${uploadedCnt === 1 ? '' : 's'})` : 'Inactive (0 chunks)'}
                          </div>
                          <div className={`rounded-lg border px-2 py-1 font-semibold ${kbActive ? 'border-[#462f5b]/35 bg-[#d5d4ff]/50 text-[#462f5b] dark:border-[#d5d4ff]/35 dark:bg-[#462f5b]/50 dark:text-[#d5d4ff]' : 'border-[#462f5b]/15 bg-white text-[#462f5b]/70 dark:border-[#d5d4ff]/15 dark:bg-[#231730] dark:text-[#d5d4ff]/65'}`}>
                            General KB RAG: {kbActive ? `Active (${kbCnt} chunk${kbCnt === 1 ? '' : 's'})` : 'Inactive (0 chunks)'}
                          </div>
                        </div>
                        <div className="flex flex-wrap gap-3 font-mono text-[10px] text-[#462f5b]/75 dark:text-[#d5d4ff]/75">
                          <span>Active Docs: {ret?.active_doc_count ?? rag?.active_doc_count ?? 0}</span>
                          <span>Total retrieved: {totalChunks}</span>
                          <span>Included in prompt: {promptChunks}</span>
                          <span>Max sim: {maxRel.toFixed(2)} (thresh {docThresh.toFixed(2)})</span>
                          <span>PDF context in prompt: {(ret?.document_context_included ?? rag?.document_context_included) ? 'Yes' : 'No'}</span>
                        </div>
                        {chunks.length > 0 && (
                          <div className="space-y-1.5 pt-1">
                            {chunks.map((c, idx) => (
                              <div key={`${c.chunk_id}-${idx}`} className="rounded-lg border border-[#462f5b]/15 bg-white p-2 text-[10px] dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                                <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                                  <span className={c.source_type === 'uploaded_document' ? 'font-bold text-[#241630] dark:text-[#a2cca8]' : 'font-bold text-[#462f5b] dark:text-[#d5d4ff]'}>
                                    {c.source_type === 'uploaded_document' ? 'Uploaded PDF' : 'Knowledge Base'} · {c.chunk_id}
                                    {c.doc_id ? ` · doc:${c.doc_id}` : ''}
                                    {c.page_number ? ` · p.${c.page_number}` : ''}
                                  </span>
                                  <span className="text-[#462f5b]/80 dark:text-[#d5d4ff]/80">
                                    sim={(c.similarity_score * 100).toFixed(0)}% ·{' '}
                                    <span className={c.included_in_prompt ? 'font-bold text-[#241630] dark:text-[#a2cca8]' : 'text-[#462f5b]/55 dark:text-[#d5d4ff]/50'}>
                                      {c.included_in_prompt ? 'in prompt' : 'not in prompt'}
                                    </span>
                                  </span>
                                </div>
                                <p className="mt-1 line-clamp-2 text-[#462f5b]/80 dark:text-[#d5d4ff]/75">{c.retrieved_text}</p>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })()}
                </div>
              )}
            </div>
          </div>

          {/* Confidence Signal Breakdown + Escalation Timeline */}
          <div className="space-y-5">
            {activeConfidence && (
              <div className="nr-animate-in rounded-2xl border border-[#462f5b]/15 bg-white p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                      Estimated Confidence Breakdown ({Math.round(activeConfidence.overall_score * 100)}%)
                    </h3>
                    <p className="text-[11px] text-[#462f5b]/75 dark:text-[#d5d4ff]/70">
                      {activeConfidence.score_label || 'Estimated Execution Confidence (Uncalibrated Heuristic Aggregate)'}
                    </p>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span
                      title={activeConfidence.calibration_note || 'Weighted estimate across executed signals only.'}
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${
                        activeConfidence.is_calibrated
                          ? 'border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/20 dark:text-[#a2cca8]'
                          : 'border-[#f9d67a] bg-[#f9d67a]/30 text-[#462f5b] dark:bg-[#f9d67a]/20 dark:text-[#f9d67a]'
                      }`}
                    >
                      {activeConfidence.is_calibrated ? 'Empirically Calibrated' : 'Estimated Score'}
                    </span>
                    <button
                      type="button"
                      onClick={() => setShowConfFormula((v) => !v)}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#462f5b]/25 bg-[#d5d4ff]/35 px-2 py-0.5 text-[10px] font-semibold text-[#462f5b] transition hover:bg-[#d5d4ff]/60 dark:border-[#d5d4ff]/25 dark:bg-[#1a1124] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]/50"
                    >
                      <Info className="h-3 w-3" />
                      {showConfFormula ? 'Hide Formula' : 'Formula'}
                    </button>
                  </div>
                </div>

                {activeConfidence.dimension_scores && (
                  <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                    {[
                      { key: 'execution_confidence', title: 'Exec Confidence' },
                      { key: 'answer_quality', title: 'Answer Quality' },
                      { key: 'evidence_support', title: 'Evidence Support' },
                      { key: 'safety_validation', title: 'Safety Check' },
                    ].map((dim) => {
                      const val = activeConfidence.dimension_scores?.[dim.key];
                      return (
                        <div
                          key={dim.key}
                          className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 px-2.5 py-1.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80"
                        >
                          <div className="text-[10px] font-semibold text-[#462f5b]/70 dark:text-[#d5d4ff]/70">{dim.title}</div>
                          <div className="font-mono text-xs font-bold text-[#462f5b] dark:text-[#f3f2ff]">
                            {val !== null && val !== undefined ? `${Math.round(Number(val) * 100)}%` : 'N/A'}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {showConfFormula && (
                  <div className="mb-3 rounded-xl border border-[#462f5b]/20 bg-[#d5d4ff]/25 p-3 text-[11px] text-[#241630] space-y-1 dark:border-[#d5d4ff]/20 dark:bg-[#1a1124] dark:text-[#f3f2ff]">
                    <div className="font-mono text-[10px] font-semibold text-[#462f5b] dark:text-[#d5d4ff]">
                      {activeConfidence.formula_summary ||
                        'Overall = Sum(Active Score * Weight) / Sum(Active Weights)'}
                    </div>
                    <p className="text-[#462f5b]/80 dark:text-[#d5d4ff]/75">
                      {activeConfidence.calibration_note ||
                        'N/A and unavailable components are excluded from the denominator rather than treated as 0% or 100%.'}
                    </p>
                  </div>
                )}

                <div className="space-y-3">
                  {activeConfidence.signals.map((sig) => {
                    const statusVal =
                      sig.status || (sig.active && sig.score !== null ? 'evaluated' : 'not_applicable');
                    const isExpanded = !!expandedConfSignals[sig.name];
                    const hasExtra = sig.details && Object.keys(sig.details).length > 0;
                    const statusBadge =
                      statusVal === 'evaluated'
                        ? { text: 'Evaluated', cls: 'border border-[#a2cca8] bg-[#a2cca8]/25 text-[#241630] dark:bg-[#a2cca8]/20 dark:text-[#a2cca8]' }
                        : statusVal === 'unavailable'
                        ? { text: 'Unavailable', cls: 'border border-[#f9d67a] bg-[#f9d67a]/30 text-[#462f5b] dark:bg-[#f9d67a]/20 dark:text-[#f9d67a]' }
                        : { text: 'N/A', cls: 'border border-[#462f5b]/20 bg-white text-[#462f5b]/70 dark:border-[#d5d4ff]/20 dark:bg-[#231730] dark:text-[#d5d4ff]/65' };

                    return (
                      <div
                        key={sig.name}
                        title={sig.detail}
                        className={`rounded-xl border p-2.5 transition ${
                          sig.active
                            ? 'border-[#462f5b]/15 bg-[#d5d4ff]/20 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/70'
                            : 'border-[#462f5b]/10 bg-[#d5d4ff]/10 opacity-70 dark:border-[#d5d4ff]/10 dark:bg-[#1a1124]/40'
                        }`}
                      >
                        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[#241630] dark:text-[#f3f2ff]">
                              {sig.label}
                            </span>
                            <span className={`rounded-full px-1.5 py-0.5 text-[10px] font-bold ${statusBadge.cls}`}>
                              {statusBadge.text}
                            </span>
                            {sig.active && sig.is_estimate !== false && (
                              <span className="rounded-full border border-[#f9d67a] bg-[#f9d67a]/25 px-1.5 py-0.5 text-[9px] font-semibold text-[#462f5b] dark:bg-[#f9d67a]/15 dark:text-[#f9d67a]">
                                Heuristic Estimate
                              </span>
                            )}
                            <span className="font-mono text-[10px] text-[#462f5b]/70 dark:text-[#d5d4ff]/70">
                              {sig.active && sig.score !== null
                                ? `eff wt ${(sig.effective_weight * 100).toFixed(0)}% (base ${(sig.weight * 100).toFixed(0)}%)`
                                : `excluded from denom (base ${(sig.weight * 100).toFixed(0)}%)`}
                            </span>
                          </div>
                          <span className="font-mono font-bold text-[#462f5b] dark:text-[#f3f2ff]">
                            {sig.active && sig.score !== null
                              ? `${Math.round(sig.score * 100)}%`
                              : statusVal === 'unavailable'
                              ? 'Unavailable'
                              : 'N/A'}
                          </span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-[#d5d4ff] dark:bg-[#462f5b]/40">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              sig.active && sig.score !== null
                                ? sig.score >= 0.75
                                  ? 'bg-[#a2cca8]'
                                  : sig.score >= 0.5
                                  ? 'bg-[#f9d67a]'
                                  : 'bg-[#b42625]'
                                : 'bg-[#462f5b]/30'
                            }`}
                            style={{
                              width: `${sig.active && sig.score !== null ? Math.round(sig.score * 100) : 0}%`,
                            }}
                          />
                        </div>
                        {sig.signal_source && (
                          <div className="mt-1 font-mono text-[10px] font-medium text-[#462f5b] dark:text-[#d5d4ff]">
                            Signal: {sig.signal_source}
                          </div>
                        )}
                        <div className="mt-1 flex items-start justify-between gap-2">
                          <p className="text-[11px] text-[#462f5b]/80 dark:text-[#d5d4ff]/75">
                            {sig.detail}
                          </p>
                          {hasExtra && (
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedConfSignals((prev) => ({
                                  ...prev,
                                  [sig.name]: !prev[sig.name],
                                }))
                              }
                              className="shrink-0 rounded border border-[#462f5b]/25 bg-white px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#462f5b] transition hover:bg-[#d5d4ff]/50 dark:border-[#d5d4ff]/25 dark:bg-[#231730] dark:text-[#d5d4ff] dark:hover:bg-[#462f5b]/50"
                            >
                              {isExpanded ? 'Hide' : 'Details'}
                            </button>
                          )}
                        </div>
                        {isExpanded && sig.details && (
                          <div className="mt-2 grid grid-cols-2 gap-1.5 rounded-lg border border-[#462f5b]/15 bg-white p-2 font-mono text-[10px] dark:border-[#d5d4ff]/15 dark:bg-[#231730]">
                            {Object.entries(sig.details).map(([k, v]) => (
                              <div key={k} className="truncate">
                                <span className="text-[#462f5b]/65 dark:text-[#d5d4ff]/65">{k}: </span>
                                <span className="font-medium text-[#241630] dark:text-[#f3f2ff]">
                                  {Array.isArray(v)
                                    ? v.length === 0
                                      ? 'none'
                                      : v.join(', ')
                                    : typeof v === 'object' && v !== null
                                    ? JSON.stringify(v)
                                    : String(v)}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="nr-animate-in rounded-2xl border border-[#462f5b]/15 bg-white p-5 shadow-sm dark:border-[#d5d4ff]/15 dark:bg-[#231730] space-y-3">
              <h3 className="text-sm font-bold uppercase tracking-wider text-[#462f5b] dark:text-[#d5d4ff]">
                Verification &amp; Escalation Timeline
              </h3>

              {/* Initial Pathway vs Verifier Included Initially */}
              {finalResult && (
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 text-xs">
                  <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                    <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/65">Initial Selected Pathway</div>
                    <div className="mt-0.5 font-bold text-[#241630] dark:text-[#f3f2ff]">
                      {finalResult.initial_tier_label || finalResult.final_tier_label}
                    </div>
                    <div className="mt-0.5 text-[11px] font-medium text-[#462f5b] dark:text-[#d5d4ff]">
                      {finalResult.verifier_included_initially
                        ? 'Verifier included in original pathway (not an escalation)'
                        : 'Single-pathway initial selection (no initial verifier)'}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[#462f5b]/15 bg-[#d5d4ff]/25 p-2.5 dark:border-[#d5d4ff]/15 dark:bg-[#1a1124]/80">
                    <div className="text-[10px] font-bold uppercase text-[#462f5b]/70 dark:text-[#d5d4ff]/65">Confidence-Gate Escalation Status</div>
                    <div className="mt-0.5 font-bold text-[#241630] dark:text-[#f3f2ff]">
                      {activeEscalations.length > 0
                        ? `${activeEscalations.length} Escalation Triggered`
                        : 'No Escalation Triggered (0)'}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-[#462f5b]/80 dark:text-[#d5d4ff]/75">
                      Initial Conf: {finalResult.initial_confidence !== undefined && finalResult.initial_confidence !== null ? `${Math.round(finalResult.initial_confidence * 100)}%` : `${Math.round(finalResult.confidence.overall_score * 100)}%`} ·{' '}
                      Final Conf: {Math.round((finalResult.final_confidence ?? finalResult.confidence.overall_score) * 100)}%
                    </div>
                  </div>
                </div>
              )}

              {/* Verifier & Correction Summary if executed */}
              {finalResult?.verifier_model && (
                <div className="rounded-xl border border-[#b42625]/35 bg-[#b42625]/5 p-3 text-xs space-y-1 dark:bg-[#b42625]/10">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-bold text-[#b42625] dark:text-[#f9a8a8]">
                    <span>Independent Verifier Inspection</span>
                    <span className="rounded border border-[#b42625]/40 bg-[#b42625]/15 px-1.5 py-0.5 font-mono text-[10px]">
                      {finalResult.verifier_model.verdict_status || 'PASS'} · Agreement Estimate: {finalResult.verifier_model.agreement_score}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#241630] dark:text-[#f3f2ff]">{finalResult.verifier_model.verdict}</p>
                  {finalResult.correction_applied && finalResult.correction_info && (
                    <div className="mt-1 rounded-lg border border-[#e66514]/50 bg-[#f9d67a]/25 p-2 text-[11px] font-medium text-[#b42625] dark:bg-[#e66514]/15 dark:text-[#f9d67a]">
                      Answer Correction Stage Applied ({finalResult.correction_info.model_id}): {finalResult.correction_info.resolved_findings}
                    </div>
                  )}
                </div>
              )}

              {activeEscalations.length === 0 ? (
                <div className="flex items-center gap-2 rounded-xl border border-[#a2cca8] bg-[#a2cca8]/20 p-3 text-xs font-semibold text-[#241630] dark:bg-[#a2cca8]/15 dark:text-[#a2cca8]">
                  <ShieldCheck className="h-4 w-4 shrink-0 text-[#462f5b] dark:text-[#a2cca8]" />
                  <span>
                    Completed on selected pathway ({finalResult?.final_tier_label ?? liveGraph?.tier_label}) without confidence-gate escalation.
                  </span>
                </div>
              ) : (
                <div className="space-y-2.5">
                  {activeEscalations.map((esc) => (
                    <div
                      key={esc.round_number}
                      className="flex items-start gap-3 rounded-xl border border-[#f9d67a] bg-[#f9d67a]/25 p-3 text-xs dark:bg-[#f9d67a]/15"
                    >
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#462f5b] dark:text-[#f9d67a]" />
                      <div className="flex-1 space-y-1">
                        <div className="font-bold text-[#462f5b] dark:text-[#f9d67a]">
                          Escalation #{esc.round_number}: {esc.from_label}{' '}
                          <ArrowUpRight className="inline h-3.5 w-3.5" /> {esc.to_label}
                        </div>
                        <div className="flex flex-wrap gap-3 font-mono text-[10px] text-[#462f5b]/85 dark:text-[#f9d67a]/90">
                          <span>Initial Confidence: {Math.round(esc.confidence * 100)}%</span>
                          <span>Threshold: {Math.round(esc.threshold * 100)}%</span>
                          {finalResult && <span>Final Confidence: {Math.round(finalResult.confidence.overall_score * 100)}%</span>}
                        </div>
                        <p className="text-[#241630] dark:text-[#f3f2ff]">{esc.reason}</p>
                      </div>
                    </div>
                  ))}
                  {finalResult && (
                    <div className="flex items-center gap-2 rounded-xl border border-[#a2cca8] bg-[#a2cca8]/20 p-3 text-xs font-semibold text-[#241630] dark:bg-[#a2cca8]/15 dark:text-[#a2cca8]">
                      <ShieldCheck className="h-4 w-4 shrink-0 text-[#462f5b] dark:text-[#a2cca8]" />
                      <span>
                        Final pathway: {finalResult.final_tier_label} · Final Confidence:{' '}
                        {Math.round(finalResult.confidence.overall_score * 100)}% (Initial:{' '}
                        {finalResult.initial_confidence !== undefined && finalResult.initial_confidence !== null
                          ? `${Math.round(finalResult.initial_confidence * 100)}%`
                          : '—'}).
                      </span>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
      {/* Expandable Model Decision & Explainability Panel below the answer */}
      {finalResult && <ModelDecisionPanel result={finalResult} />}
    </div>
  );
};
