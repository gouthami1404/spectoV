import React from 'react';
import {
  ComplexityProfile,
  ConfidenceBreakdown,
  EscalationEvent,
  ExecutionGraph,
  GraphNodeSpec,
  NodeExecutionMetric,
  RouteResponse,
} from '../types';

export type GraphRenderStatus = 'idle' | 'waiting_for_graph' | 'streaming' | 'completed' | 'error';

export interface LiveRouterGraphState {
  activeExecutionId: string | null;
  activeQuery: string;
  loading: boolean;
  error: string | null;
  graphStatus: GraphRenderStatus;
  graphError: string | null;
  graph: ExecutionGraph | null;
  runningNodeId: string | null;
  metrics: NodeExecutionMetric[];
  profile: ComplexityProfile | null;
  confidence: ConfidenceBreakdown | null;
  escalations: EscalationEvent[];
  finalResult: RouteResponse | null;
  selectedNodeId: string | null;
  feedbackSent: number | null;
}

const initialState: LiveRouterGraphState = {
  activeExecutionId: null,
  activeQuery: '',
  loading: false,
  error: null,
  graphStatus: 'idle',
  graphError: null,
  graph: null,
  runningNodeId: null,
  metrics: [],
  profile: null,
  confidence: null,
  escalations: [],
  finalResult: null,
  selectedNodeId: null,
  feedbackSent: null,
};

let storeState: LiveRouterGraphState = { ...initialState };
const listeners = new Set<() => void>();

function emitChange() {
  listeners.forEach((fn) => fn());
}

function setState(updater: (prev: LiveRouterGraphState) => LiveRouterGraphState) {
  storeState = updater(storeState);
  emitChange();
}

function isValidGraph(g: ExecutionGraph | null | undefined): g is ExecutionGraph {
  return Boolean(g && Array.isArray(g.nodes) && g.nodes.length > 0 && Array.isArray(g.edges));
}

function isStaleExecution(execId: string | undefined | null, currentActiveId: string | null): boolean {
  if (!currentActiveId) return true;
  if (!execId) return false;
  return execId !== currentActiveId;
}

export const liveRouterStore = {
  getSnapshot(): LiveRouterGraphState {
    return storeState;
  },

  subscribe(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },

  startExecution(executionId: string, queryText: string) {
    setState((prev) => ({
      ...prev,
      activeExecutionId: executionId,
      activeQuery: queryText,
      loading: true,
      error: null,
      // Keep any previously completed graph visible until the new graph arrives; do NOT flash blank.
      graphStatus: 'waiting_for_graph',
      graphError: null,
      runningNodeId: null,
      metrics: [],
      profile: null,
      confidence: null,
      escalations: [],
      finalResult: null,
      feedbackSent: null,
    }));
  },

  handleStreamEvent(executionId: string, evType: string, data: any) {
    const evExecId: string | undefined = data?.execution_id || data?.graph?.execution_id;
    setState((prev) => {
      if (prev.activeExecutionId !== executionId) return prev;
      if (evExecId && isStaleExecution(evExecId, prev.activeExecutionId)) return prev;

      if (evType === 'estimator_done' && data?.profile) {
        return { ...prev, profile: data.profile as ComplexityProfile };
      }

      if (evType === 'graph_created') {
        const incoming = data?.graph as ExecutionGraph | undefined;
        if (!isValidGraph(incoming)) {
          return {
            ...prev,
            graphError: prev.graph ? 'Received incomplete intermediate graph snapshot; preserving valid graph.' : 'Backend returned an empty graph.',
          };
        }
        console.debug('[NeuroRoute][DAG] Graph received (graph_created):', {
          executionId,
          graphId: incoming.graph_id,
          nodes: incoming.nodes.length,
          edges: incoming.edges.length,
        });
        const keepSelected =
          prev.selectedNodeId && incoming.nodes.some((n) => n.id === prev.selectedNodeId)
            ? prev.selectedNodeId
            : null;
        return {
          ...prev,
          graph: incoming,
          graphStatus: 'streaming',
          graphError: null,
          selectedNodeId: keepSelected,
        };
      }

      if (evType === 'node_start') {
        return { ...prev, runningNodeId: data?.node_id ?? null };
      }

      if (evType === 'node_complete' && data?.metric) {
        const metric = data.metric as NodeExecutionMetric;
        const nextMetrics = [...prev.metrics, metric];
        if (!prev.graph) {
          return { ...prev, runningNodeId: null, metrics: nextMetrics };
        }
        const updatedNodes: GraphNodeSpec[] = prev.graph.nodes.map((n) =>
          n.id === data.node_id
            ? {
                ...n,
                status: metric.status,
                metrics: metric,
                metadata: { ...(n.metadata ?? {}), ...(metric.metadata ?? {}) },
                error: metric.metadata?.error ? String(metric.metadata.error) : null,
                model_id:
                  metric.metadata?.model_name || metric.metadata?.actual_model_version || n.model_id,
              }
            : n
        );
        return {
          ...prev,
          runningNodeId: null,
          metrics: nextMetrics,
          graph: { ...prev.graph, nodes: updatedNodes },
        };
      }

      if (evType === 'confidence_checked' && data?.confidence) {
        const conf = data.confidence as ConfidenceBreakdown;
        if (!prev.graph) {
          return { ...prev, confidence: conf };
        }
        const updatedNodes: GraphNodeSpec[] = prev.graph.nodes.map((n) =>
          n.id === 'confidence' ? { ...n, status: 'completed', metrics: conf } : n
        );
        return {
          ...prev,
          confidence: conf,
          graph: { ...prev.graph, nodes: updatedNodes },
        };
      }

      if (evType === 'escalation' && data?.event) {
        return {
          ...prev,
          escalations: [...prev.escalations, data.event as EscalationEvent],
        };
      }

      if (evType === 'final_result' && data?.response) {
        const resp = data.response as RouteResponse;
        const respGraph = resp.graph;
        const nextGraph = isValidGraph(respGraph) ? respGraph : prev.graph;
        if (isValidGraph(respGraph)) {
          console.debug('[NeuroRoute][DAG] Final graph received:', {
            executionId,
            graphId: respGraph.graph_id,
            nodes: respGraph.nodes.length,
            edges: respGraph.edges.length,
          });
        }
        const keepSelected =
          prev.selectedNodeId && nextGraph?.nodes.some((n) => n.id === prev.selectedNodeId)
            ? prev.selectedNodeId
            : null;
        return {
          ...prev,
          finalResult: resp,
          graph: nextGraph,
          graphStatus: nextGraph ? 'completed' : 'error',
          graphError: nextGraph ? null : 'No graph returned by backend.',
          confidence: resp.confidence ?? prev.confidence,
          escalations: resp.escalations ?? prev.escalations,
          profile: resp.profile ?? prev.profile,
          metrics: resp.node_metrics?.length ? resp.node_metrics : prev.metrics,
          selectedNodeId: keepSelected,
        };
      }

      return prev;
    });
  },

  applyFinalResponse(executionId: string, resp: RouteResponse) {
    setState((prev) => {
      if (prev.activeExecutionId !== executionId) return prev;
      const nextGraph = isValidGraph(resp.graph) ? resp.graph : prev.graph;
      const keepSelected =
        prev.selectedNodeId && nextGraph?.nodes.some((n) => n.id === prev.selectedNodeId)
          ? prev.selectedNodeId
          : null;
      return {
        ...prev,
        finalResult: resp,
        graph: nextGraph,
        graphStatus: nextGraph ? 'completed' : 'error',
        graphError: nextGraph ? null : 'No graph returned by backend.',
        confidence: resp.confidence ?? prev.confidence,
        escalations: resp.escalations ?? prev.escalations,
        profile: resp.profile ?? prev.profile,
        metrics: resp.node_metrics?.length ? resp.node_metrics : prev.metrics,
        selectedNodeId: keepSelected,
      };
    });
  },

  failExecution(executionId: string, errMessage: string) {
    setState((prev) => {
      if (prev.activeExecutionId !== executionId) return prev;
      const msg = errMessage || 'Execution failed before graph creation.';
      return {
        ...prev,
        error: msg,
        graphStatus: prev.graph ? 'completed' : 'error',
        graphError: msg,
        runningNodeId: null,
      };
    });
  },

  finishExecution(executionId: string) {
    setState((prev) => {
      if (prev.activeExecutionId !== executionId) return prev;
      // IMPORTANT: Never clear graph, nodes, edges, finalResult, or selectedNodeId in finally!
      return {
        ...prev,
        loading: false,
        runningNodeId: null,
        graphStatus: prev.graph
          ? 'completed'
          : prev.graphError
          ? 'error'
          : 'idle',
      };
    });
  },

  selectNode(nodeId: string | null) {
    setState((prev) => ({
      ...prev,
      selectedNodeId: nodeId,
    }));
  },

  setFeedbackSent(rating: number | null) {
    setState((prev) => ({ ...prev, feedbackSent: rating }));
  },
};

export function useLiveRouterStore(): LiveRouterGraphState {
  return React.useSyncExternalStore(
    liveRouterStore.subscribe,
    liveRouterStore.getSnapshot,
    liveRouterStore.getSnapshot
  );
}
