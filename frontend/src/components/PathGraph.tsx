import React from 'react';
import ReactFlow, {
  Background,
  Controls,
  Edge,
  EdgeLabelRenderer,
  EdgeProps,
  getSmoothStepPath,
  Handle,
  MarkerType,
  Node,
  NodeProps,
  Position,
  ReactFlowProvider,
  useEdgesState,
  useNodesInitialized,
  useNodesState,
  useReactFlow,
} from 'reactflow';
import 'reactflow/dist/style.css';
import {
  Activity,
  AlertTriangle,
  Calculator,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  Flag,
  Layers,
  Loader2,
  Mic,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { ExecutionGraph, GraphNodeSpec } from '../types';
import { GraphRenderStatus } from '../store/liveRouterStore';

// Exact reference hex palette tokens
const PALETTE = {
  purple: '#462f5b',
  lavender: '#d5d4ff',
  red: '#b42625',
  yellow: '#f9d67a',
  green: '#a2cca8',
  orange: '#e66514',
} as const;

interface StageTheme {
  categoryLabel: string;
  topBarCls: string;
  iconBoxCls: string;
  iconCls: string;
  activeCardTint: string;
  borderCls: string;
  rolePillCls: string;
}

function getStageTheme(nodeType: string): StageTheme {
  switch (nodeType) {
    case 'input':
      return {
        categoryLabel: 'Input',
        topBarCls: 'bg-[#d5d4ff]',
        iconBoxCls: 'bg-[#d5d4ff] border border-[#462f5b]/25 dark:bg-[#462f5b]',
        iconCls: 'text-[#462f5b] dark:text-[#d5d4ff]',
        activeCardTint: 'bg-gradient-to-b from-[#d5d4ff]/45 to-white dark:from-[#462f5b]/55 dark:to-[#241630]',
        borderCls: 'border-[#462f5b]/55 dark:border-[#d5d4ff]/45',
        rolePillCls: 'bg-[#d5d4ff]/70 text-[#462f5b] dark:bg-[#462f5b] dark:text-[#d5d4ff]',
      };
    case 'estimator':
      return {
        categoryLabel: 'ML Router',
        topBarCls: 'bg-[#462f5b]',
        iconBoxCls: 'bg-[#462f5b] border border-[#462f5b] dark:bg-[#d5d4ff]',
        iconCls: 'text-[#f9d67a] dark:text-[#462f5b]',
        activeCardTint: 'bg-gradient-to-b from-[#462f5b]/12 to-white dark:from-[#462f5b]/70 dark:to-[#241630]',
        borderCls: 'border-[#462f5b] dark:border-[#d5d4ff]/60',
        rolePillCls: 'bg-[#462f5b] text-[#d5d4ff] dark:bg-[#d5d4ff] dark:text-[#462f5b]',
      };
    case 'retrieval':
    case 'doc_extraction':
    case 'embedding':
      return {
        categoryLabel: 'RAG / Doc',
        topBarCls: 'bg-gradient-to-r from-[#462f5b] to-[#a2cca8]',
        iconBoxCls: 'bg-[#d5d4ff]/75 border border-[#462f5b]/30 dark:bg-[#38234b]',
        iconCls: 'text-[#462f5b] dark:text-[#a2cca8]',
        activeCardTint: 'bg-gradient-to-b from-[#d5d4ff]/35 via-white to-[#a2cca8]/15 dark:from-[#38234b] dark:to-[#241630]',
        borderCls: 'border-[#462f5b]/55 dark:border-[#a2cca8]/55',
        rolePillCls: 'bg-[#d5d4ff]/80 text-[#462f5b] dark:bg-[#38234b] dark:text-[#d5d4ff]',
      };
    case 'tool':
    case 'vision':
    case 'audio':
      return {
        categoryLabel: 'Modality / Tool',
        topBarCls: 'bg-[#f9d67a]',
        iconBoxCls: 'bg-[#f9d67a]/45 border border-[#462f5b]/25 dark:bg-[#f9d67a]/25',
        iconCls: 'text-[#462f5b] dark:text-[#f9d67a]',
        activeCardTint: 'bg-gradient-to-b from-[#f9d67a]/28 to-white dark:from-[#f9d67a]/15 dark:to-[#241630]',
        borderCls: 'border-[#462f5b]/45 dark:border-[#f9d67a]/55',
        rolePillCls: 'bg-[#f9d67a]/50 text-[#462f5b] dark:bg-[#f9d67a]/25 dark:text-[#f9d67a]',
      };
    case 'small':
      return {
        categoryLabel: 'Fast Tier',
        topBarCls: 'bg-[#a2cca8]',
        iconBoxCls: 'bg-[#a2cca8]/55 border border-[#462f5b]/25 dark:bg-[#a2cca8]/25',
        iconCls: 'text-[#241630] dark:text-[#a2cca8]',
        activeCardTint: 'bg-gradient-to-b from-[#a2cca8]/30 to-white dark:from-[#a2cca8]/18 dark:to-[#241630]',
        borderCls: 'border-[#a2cca8] dark:border-[#a2cca8]/75',
        rolePillCls: 'bg-[#a2cca8]/50 text-[#241630] dark:bg-[#a2cca8]/25 dark:text-[#a2cca8]',
      };
    case 'medium':
      return {
        categoryLabel: 'Balanced Tier',
        topBarCls: 'bg-[#f9d67a]',
        iconBoxCls: 'bg-[#f9d67a]/65 border border-[#462f5b]/30 dark:bg-[#f9d67a]/25',
        iconCls: 'text-[#462f5b] dark:text-[#f9d67a]',
        activeCardTint: 'bg-gradient-to-b from-[#f9d67a]/32 to-white dark:from-[#f9d67a]/18 dark:to-[#241630]',
        borderCls: 'border-[#f9d67a] dark:border-[#f9d67a]/75',
        rolePillCls: 'bg-[#f9d67a]/60 text-[#462f5b] dark:bg-[#f9d67a]/25 dark:text-[#f9d67a]',
      };
    case 'large':
      return {
        categoryLabel: 'Large Tier',
        topBarCls: 'bg-gradient-to-r from-[#462f5b] via-[#6b488a] to-[#462f5b]',
        iconBoxCls: 'bg-[#462f5b] border border-[#462f5b] dark:bg-[#d5d4ff]',
        iconCls: 'text-[#d5d4ff] dark:text-[#462f5b]',
        activeCardTint: 'bg-gradient-to-b from-[#d5d4ff]/50 via-white to-[#f9d67a]/15 dark:from-[#462f5b]/65 dark:to-[#241630]',
        borderCls: 'border-[#462f5b] dark:border-[#d5d4ff]/70',
        rolePillCls: 'bg-[#462f5b] text-[#f9d67a] dark:bg-[#d5d4ff] dark:text-[#462f5b]',
      };
    case 'verifier':
    case 'evidence_validation':
      return {
        categoryLabel: 'Verification',
        topBarCls: 'bg-[#e66514]',
        iconBoxCls: 'bg-[#f9d67a]/45 border border-[#e66514]/50 dark:bg-[#e66514]/25',
        iconCls: 'text-[#b42625] dark:text-[#f9d67a]',
        activeCardTint: 'bg-gradient-to-b from-[#f9d67a]/35 via-white to-[#e66514]/10 dark:from-[#e66514]/20 dark:to-[#241630]',
        borderCls: 'border-[#e66514]/75 dark:border-[#f9d67a]/75',
        rolePillCls: 'bg-[#f9d67a]/55 text-[#b42625] dark:bg-[#e66514]/30 dark:text-[#f9d67a]',
      };
    case 'correction':
    case 'external_escalation':
      return {
        categoryLabel: 'Escalation',
        topBarCls: 'bg-[#b42625]',
        iconBoxCls: 'bg-[#b42625]/15 border border-[#b42625]/45 dark:bg-[#b42625]/30',
        iconCls: 'text-[#b42625] dark:text-[#ffb4b3]',
        activeCardTint: 'bg-gradient-to-b from-[#b42625]/15 to-white dark:from-[#b42625]/25 dark:to-[#241630]',
        borderCls: 'border-[#b42625] dark:border-[#b42625]',
        rolePillCls: 'bg-[#b42625]/15 text-[#b42625] dark:bg-[#b42625]/40 dark:text-[#ffb4b3]',
      };
    case 'confidence':
      return {
        categoryLabel: 'Quality Gate',
        topBarCls: 'bg-gradient-to-r from-[#f9d67a] to-[#a2cca8]',
        iconBoxCls: 'bg-[#f9d67a]/50 border border-[#462f5b]/25 dark:bg-[#f9d67a]/25',
        iconCls: 'text-[#462f5b] dark:text-[#f9d67a]',
        activeCardTint: 'bg-gradient-to-b from-[#f9d67a]/25 via-white to-[#a2cca8]/20 dark:from-[#f9d67a]/15 dark:to-[#241630]',
        borderCls: 'border-[#462f5b]/50 dark:border-[#f9d67a]/65',
        rolePillCls: 'bg-[#f9d67a]/45 text-[#462f5b] dark:bg-[#f9d67a]/25 dark:text-[#f9d67a]',
      };
    default:
      return {
        categoryLabel: 'Output',
        topBarCls: 'bg-[#a2cca8]',
        iconBoxCls: 'bg-[#a2cca8] border border-[#462f5b]/30 dark:bg-[#a2cca8]/85',
        iconCls: 'text-[#241630]',
        activeCardTint: 'bg-gradient-to-b from-[#a2cca8]/40 to-white dark:from-[#a2cca8]/25 dark:to-[#241630]',
        borderCls: 'border-[#a2cca8] dark:border-[#a2cca8]',
        rolePillCls: 'bg-[#a2cca8] text-[#241630]',
      };
  }
}

function getNodeIcon(nodeType: string, cls: string) {
  switch (nodeType) {
    case 'input':
      return <Sparkles className={cls} />;
    case 'estimator':
      return <Activity className={cls} />;
    case 'vision':
      return <Eye className={cls} />;
    case 'audio':
      return <Mic className={cls} />;
    case 'tool':
      return <Calculator className={cls} />;
    case 'doc_extraction':
      return <Layers className={cls} />;
    case 'embedding':
      return <Activity className={cls} />;
    case 'evidence_validation':
      return <ShieldCheck className={cls} />;
    case 'external_escalation':
      return <AlertTriangle className={cls} />;
    case 'retrieval':
      return <Database className={cls} />;
    case 'small':
    case 'medium':
    case 'large':
      return <Cpu className={cls} />;
    case 'verifier':
      return <ShieldCheck className={cls} />;
    case 'correction':
      return <RefreshCw className={cls} />;
    case 'confidence':
      return <Layers className={cls} />;
    default:
      return <Flag className={cls} />;
  }
}

interface NeuroEdgeData {
  isEscalation: boolean;
  sourceStatus: GraphNodeSpec['status'];
  targetStatus: GraphNodeSpec['status'];
  isLiveStreaming: boolean;
  label?: string;
}

const NeuroFlowEdge: React.FC<EdgeProps<NeuroEdgeData>> = ({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  markerEnd,
}) => {
  const [edgePath, labelX, labelY] = getSmoothStepPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
    borderRadius: 12,
  });

  const isFailed = data?.targetStatus === 'failed' || data?.sourceStatus === 'failed';
  const isProcessing =
    data?.targetStatus === 'running' ||
    (data?.sourceStatus === 'completed' && data?.targetStatus === 'pending' && data?.isLiveStreaming);
  const isCompleted = data?.sourceStatus === 'completed' && data?.targetStatus === 'completed';
  const isEscalation = Boolean(data?.isEscalation);

  const strokeColor = isFailed
    ? PALETTE.red
    : isProcessing || isEscalation
    ? PALETTE.yellow
    : isCompleted
    ? PALETTE.green
    : PALETTE.purple;

  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const showParticle = !prefersReducedMotion && (isProcessing || isCompleted);
  const particleDuration = isProcessing ? '1.05s' : '2.6s';

  return (
    <>
      {/* Subtle outer glow track for active/completed connections */}
      <path
        id={`${id}-track`}
        d={edgePath}
        fill="none"
        stroke={strokeColor}
        strokeOpacity={isProcessing ? 0.28 : isCompleted ? 0.25 : 0.14}
        strokeWidth={isProcessing ? 6 : 4.5}
        strokeLinecap="round"
      />
      {/* Main directional connector */}
      <path
        id={id}
        d={edgePath}
        fill="none"
        stroke={strokeColor}
        strokeWidth={isEscalation || isProcessing ? 2.6 : 2.1}
        strokeDasharray={isProcessing || isEscalation ? '6 4' : undefined}
        className={isProcessing || isEscalation ? 'nr-edge-flow' : undefined}
        markerEnd={markerEnd}
        strokeLinecap="round"
      />
      {/* Smooth particle flowing strictly along active or completed edge */}
      {showParticle && (
        <circle
          r={isProcessing ? 4 : 3}
          fill={isProcessing ? PALETTE.yellow : PALETTE.green}
          stroke={PALETTE.purple}
          strokeWidth={1.25}
        >
          <animateMotion dur={particleDuration} repeatCount="indefinite" path={edgePath} />
        </circle>
      )}
      {data?.label && (
        <EdgeLabelRenderer>
          <div
            style={{
              transform: `translate(-50%, -50%) translate(${labelX}px,${labelY - 14}px)`,
            }}
            className="nodrag nopan pointer-events-none absolute z-20 rounded-full border border-[#462f5b]/60 bg-[#f9d67a] px-2 py-0.5 font-mono text-[9px] font-bold uppercase tracking-wider text-[#241630] shadow-sm"
          >
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
};

const NeuroNode: React.FC<NodeProps<{ spec: GraphNodeSpec; selected: boolean }>> = ({ data }) => {
  const { spec, selected } = data;
  const isSkipped = !spec.included || spec.status === 'skipped';
  const isRunning = spec.status === 'running';
  const isCompleted = spec.status === 'completed' && !isSkipped;
  const isFailed = spec.status === 'failed';
  const isHighRiskAlert =
    !isSkipped &&
    !isFailed &&
    (spec.node_type === 'external_escalation' ||
      (spec.node_type === 'verifier' && spec.metadata?.verdict_status === 'FAIL') ||
      Number(spec.metadata?.routing_diagnostics?.predicted_risk ?? 0) >= 0.65);

  const latency = spec.metrics?.latency_ms;
  const cost = spec.metrics?.cost_usd;
  const modelId =
    spec.model_id || spec.metrics?.metadata?.model_name || spec.metrics?.metadata?.actual_model_version;
  const theme = getStageTheme(spec.node_type);

  // Colourful stage identity + crystal-clear status distinction (never washes out skipped nodes)
  let containerCls = `${theme.borderCls} ${theme.activeCardTint} text-[#241630] shadow-sm dark:text-[#f3f2ff]`;
  let statusBadgeCls = 'bg-[#d5d4ff] text-[#462f5b] border border-[#462f5b]/25 dark:bg-[#462f5b] dark:text-[#d5d4ff]';
  let topBarCls = theme.topBarCls;
  let iconBoxCls = theme.iconBoxCls;
  let iconCls = theme.iconCls;

  if (isSkipped) {
    containerCls =
      'border-dashed border-[#462f5b]/55 bg-[#eeecff] text-[#241630] shadow-sm dark:border-[#d5d4ff]/45 dark:bg-[#2a1d3d] dark:text-[#f3f2ff]';
    statusBadgeCls =
      'border border-[#462f5b]/35 bg-[#462f5b]/12 text-[#462f5b] font-bold dark:border-[#d5d4ff]/35 dark:bg-[#d5d4ff]/15 dark:text-[#d5d4ff]';
    topBarCls = 'bg-[#462f5b]/45 dark:bg-[#d5d4ff]/40';
    iconBoxCls = 'bg-white border border-[#462f5b]/30 dark:bg-[#1a1124] dark:border-[#d5d4ff]/30';
    iconCls = 'text-[#462f5b] dark:text-[#d5d4ff]';
  } else if (isFailed) {
    containerCls =
      'border-[#b42625] bg-gradient-to-b from-[#b42625]/18 to-white text-[#241630] shadow-md shadow-[#b42625]/20 dark:from-[#b42625]/30 dark:to-[#241630] dark:text-white';
    statusBadgeCls = 'bg-[#b42625] text-white font-bold';
    topBarCls = 'bg-[#b42625]';
    iconBoxCls = 'bg-[#b42625]/15 border border-[#b42625]/45';
    iconCls = 'text-[#b42625] dark:text-[#ff9c9b]';
  } else if (isRunning) {
    containerCls =
      'node-running border-[#f9d67a] bg-gradient-to-b from-[#f9d67a]/35 to-white text-[#241630] shadow-md dark:from-[#f9d67a]/25 dark:to-[#241630] dark:text-white';
    statusBadgeCls = 'bg-[#f9d67a] text-[#241630] font-bold border border-[#462f5b]/25';
    topBarCls = 'bg-[#f9d67a]';
  } else if (isHighRiskAlert && spec.status === 'pending') {
    containerCls =
      'border-[#b42625]/85 bg-gradient-to-b from-[#b42625]/12 to-white text-[#241630] shadow-sm dark:from-[#b42625]/20 dark:to-[#241630] dark:text-white';
    statusBadgeCls = 'bg-[#b42625]/15 text-[#b42625] font-bold border border-[#b42625]/35 dark:bg-[#b42625]/35 dark:text-[#ffb4b3]';
    topBarCls = 'bg-[#b42625]';
  } else if (isCompleted) {
    containerCls = `${theme.borderCls} ${theme.activeCardTint} text-[#241630] shadow-md shadow-[#462f5b]/12 dark:text-[#f3f2ff]`;
    statusBadgeCls = 'bg-[#a2cca8] text-[#241630] font-bold border border-[#462f5b]/20';
  }

  return (
    <div
      data-testid={`dag-node-${spec.id}`}
      className={`min-w-[192px] max-w-[220px] overflow-hidden rounded-xl border-2 transition-all duration-300 cursor-pointer hover:-translate-y-0.5 hover:shadow-lg ${containerCls} ${
        selected ? 'ring-2 ring-[#462f5b] ring-offset-2 ring-offset-[#d5d4ff] dark:ring-[#f9d67a] dark:ring-offset-[#1a1124]' : ''
      }`}
    >
      {/* Colour-coded stage accent stripe */}
      <div className={`h-1.5 w-full ${topBarCls}`} />

      <div className="px-3 py-2.5">
        <Handle
          type="target"
          position={Position.Left}
          className="!h-2.5 !w-2.5 !border-2 !border-white !bg-[#462f5b] dark:!border-[#241630] dark:!bg-[#d5d4ff]"
        />

        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${iconBoxCls}`}>
              {getNodeIcon(spec.node_type, `h-4 w-4 shrink-0 ${iconCls}`)}
            </span>
            <div className="min-w-0">
              <div className="truncate text-xs font-extrabold leading-tight">{spec.label}</div>
              <span
                className={`mt-0.5 inline-block rounded px-1.5 py-[1px] text-[9px] font-bold uppercase tracking-wider ${
                  isSkipped
                    ? 'bg-white/90 text-[#462f5b] border border-[#462f5b]/25 dark:bg-[#1a1124] dark:text-[#d5d4ff]'
                    : theme.rolePillCls
                }`}
              >
                {theme.categoryLabel}
              </span>
            </div>
          </div>

          <div className="shrink-0 pt-0.5">
            {isRunning && <Loader2 className="h-4 w-4 animate-spin text-[#462f5b] dark:text-[#f9d67a]" />}
            {isCompleted && (
              <span className="flex h-5 w-5 items-center justify-center rounded-full bg-[#a2cca8] text-[#241630] shadow-sm">
                <CheckCircle2 className="h-3.5 w-3.5" />
              </span>
            )}
            {isFailed && <XCircle className="h-4 w-4 text-[#b42625]" />}
          </div>
        </div>

        {modelId && (
          <div
            className={`mt-1.5 truncate rounded-md px-1.5 py-0.5 font-mono text-[10px] font-medium ${
              isSkipped
                ? 'bg-white/75 text-[#462f5b]/85 dark:bg-[#1a1124]/70 dark:text-[#d5d4ff]/80'
                : 'bg-[#462f5b]/8 text-[#462f5b] dark:bg-white/10 dark:text-[#d5d4ff]'
            }`}
          >
            {modelId}
          </div>
        )}

        <div className="mt-2 flex items-center justify-between gap-1.5 text-[10px]">
          <span className={`rounded-md px-2 py-0.5 font-semibold uppercase tracking-wide ${statusBadgeCls}`}>
            {isSkipped ? 'Skipped' : spec.status}
          </span>
          {latency !== undefined && !isSkipped && (
            <span className="font-mono font-bold text-[#462f5b] dark:text-[#f9d67a]">
              {Math.round(latency)}ms
            </span>
          )}
        </div>

        {cost !== undefined && cost > 0 && !isSkipped && (
          <div className="mt-1 flex items-center justify-end font-mono text-[10px] font-semibold text-[#462f5b]/80 dark:text-[#a2cca8]">
            ${Number(cost).toFixed(6)}
          </div>
        )}

        <Handle
          type="source"
          position={Position.Right}
          className="!h-2.5 !w-2.5 !border-2 !border-white !bg-[#462f5b] dark:!border-[#241630] dark:!bg-[#d5d4ff]"
        />
      </div>
    </div>
  );
};

const nodeTypes = { neuroNode: NeuroNode };
const edgeTypes = { neuroEdge: NeuroFlowEdge };

interface PathGraphProps {
  graph: ExecutionGraph | null;
  runningNodeId: string | null;
  selectedNodeId: string | null;
  onSelectNode: (node: GraphNodeSpec) => void;
  status?: GraphRenderStatus;
  errorMessage?: string | null;
}

function buildFlowElements(
  graph: ExecutionGraph,
  runningNodeId: string | null,
  selectedNodeId: string | null,
  isLiveStreaming: boolean
): { nodes: Node[]; edges: Edge[] } {
  const activeNodes = graph.nodes.filter((n) => n.included);
  const skippedNodes = graph.nodes.filter((n) => !n.included);
  const activeIdSet = new Set(activeNodes.map((n) => n.id));
  const statusById = new Map<string, GraphNodeSpec['status']>();

  const rfNodes: Node[] = [];
  activeNodes.forEach((spec, idx) => {
    const effectiveSpec: GraphNodeSpec =
      runningNodeId === spec.id ? { ...spec, status: 'running' } : spec;
    statusById.set(spec.id, effectiveSpec.status);
    rfNodes.push({
      id: spec.id,
      type: 'neuroNode',
      position: { x: 28 + idx * 285, y: 56 },
      data: { spec: effectiveSpec, selected: selectedNodeId === spec.id },
    });
  });

  skippedNodes.forEach((spec, idx) => {
    rfNodes.push({
      id: `skipped-${spec.id}`,
      type: 'neuroNode',
      position: { x: 80 + idx * 245, y: 245 },
      data: { spec, selected: selectedNodeId === spec.id },
    });
  });

  const rfEdges: Edge[] = graph.edges
    .filter((e) => activeIdSet.has(e.source) && activeIdSet.has(e.target))
    .map((e) => {
      const srcStatus = statusById.get(e.source) ?? 'pending';
      const tgtStatus = statusById.get(e.target) ?? 'pending';
      const markerColor =
        tgtStatus === 'failed' || srcStatus === 'failed'
          ? PALETTE.red
          : e.is_escalation || tgtStatus === 'running'
          ? PALETTE.yellow
          : srcStatus === 'completed' && tgtStatus === 'completed'
          ? PALETTE.green
          : PALETTE.purple;

      return {
        id: e.id,
        source: e.source,
        target: e.target,
        type: 'neuroEdge',
        data: {
          isEscalation: e.is_escalation,
          sourceStatus: srcStatus,
          targetStatus: tgtStatus,
          isLiveStreaming,
          label: e.label || undefined,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: markerColor,
        },
      };
    });

  return { nodes: rfNodes, edges: rfEdges };
}

const PathGraphInner: React.FC<PathGraphProps> = ({
  graph,
  runningNodeId,
  selectedNodeId,
  onSelectNode,
  status = 'idle',
  errorMessage = null,
}) => {
  const [rfNodes, setRfNodes, onNodesChange] = useNodesState([]);
  const [rfEdges, setRfEdges, onEdgesChange] = useEdgesState([]);
  const { fitView } = useReactFlow();
  const nodesInitialized = useNodesInitialized();
  const lastFitKeyRef = React.useRef<string>('');
  const containerRef = React.useRef<HTMLDivElement | null>(null);

  React.useEffect(() => {
    if (!graph || !Array.isArray(graph.nodes) || graph.nodes.length === 0) {
      return;
    }
    const isStreaming = status === 'streaming' || status === 'waiting_for_graph';
    const { nodes, edges } = buildFlowElements(graph, runningNodeId, selectedNodeId, isStreaming);
    setRfNodes(nodes);
    setRfEdges(edges);
  }, [graph, runningNodeId, selectedNodeId, status, setRfNodes, setRfEdges]);

  const layoutKey = React.useMemo(() => {
    if (!graph) return '';
    const ids = graph.nodes.map((n) => `${n.id}:${n.included ? 1 : 0}`).join(',');
    return `${graph.graph_id || ''}|${graph.execution_id || ''}|${ids}|${graph.edges.length}`;
  }, [graph]);

  React.useEffect(() => {
    if (!nodesInitialized || !layoutKey) return;
    if (lastFitKeyRef.current !== layoutKey) {
      lastFitKeyRef.current = layoutKey;
      const raf = requestAnimationFrame(() => {
        fitView({ padding: 0.2, duration: 220 });
      });
      return () => cancelAnimationFrame(raf);
    }
  }, [nodesInitialized, layoutKey, fitView]);

  React.useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const obs = new ResizeObserver(() => {
      if (rfNodes.length > 0) {
        requestAnimationFrame(() => fitView({ padding: 0.2, duration: 0 }));
      }
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, [fitView, rfNodes.length]);

  if (!graph) {
    if (status === 'waiting_for_graph') {
      return (
        <div
          data-testid="dag-empty-waiting"
          className="flex h-[360px] flex-col items-center justify-center gap-2 rounded-2xl border-2 border-[#f9d67a] bg-white/90 px-6 text-center text-sm text-[#462f5b] shadow-sm dark:border-[#f9d67a]/60 dark:bg-[#231730] dark:text-[#f9d67a]"
        >
          <Loader2 className="h-6 w-6 animate-spin text-[#462f5b] dark:text-[#f9d67a]" />
          <div className="font-bold">Waiting for graph data...</div>
          <div className="text-xs text-[#462f5b]/75 dark:text-[#d5d4ff]/80">
            ML Complexity Estimator is constructing your dynamic NetworkX execution DAG.
          </div>
        </div>
      );
    }

    if (status === 'error') {
      return (
        <div
          data-testid="dag-error-state"
          className="flex h-[360px] flex-col items-center justify-center gap-2 rounded-2xl border-2 border-[#b42625] bg-[#b42625]/10 px-6 text-center text-sm text-[#b42625] dark:bg-[#b42625]/20 dark:text-[#ffb4b3]"
        >
          <AlertTriangle className="h-6 w-6 text-[#b42625]" />
          <div className="font-bold">Execution failed before graph creation</div>
          <div className="max-w-lg text-xs opacity-90">
            {errorMessage || 'Graph generation failed or backend did not return a graph.'}
          </div>
        </div>
      );
    }

    return (
      <div
        data-testid="dag-empty-idle"
        className="flex h-[360px] items-center justify-center rounded-2xl border-2 border-dashed border-[#462f5b]/30 bg-white/80 px-6 text-center text-sm text-[#462f5b]/80 dark:border-[#d5d4ff]/20 dark:bg-[#231730]/70 dark:text-[#d5d4ff]/80"
      >
        Submit a query or click an example chip above to watch NeuroRoute generate and execute a live computational DAG.
      </div>
    );
  }

  if (graph.nodes.length === 0) {
    return (
      <div
        data-testid="dag-error-empty-nodes"
        className="flex h-[360px] flex-col items-center justify-center gap-2 rounded-2xl border border-[#b42625]/50 bg-[#b42625]/10 px-6 text-center text-sm text-[#b42625]"
      >
        <AlertTriangle className="h-6 w-6" />
        <div className="font-bold">No graph nodes returned by backend</div>
        <div className="text-xs opacity-80">
          {errorMessage || 'The serialized graph snapshot contained 0 nodes.'}
        </div>
      </div>
    );
  }

  // Real progress summary computed strictly from actual included nodes
  const includedNodes = graph.nodes.filter((n) => n.included);
  const completedCount = includedNodes.filter((n) => n.status === 'completed').length;
  const failedCount = includedNodes.filter((n) => n.status === 'failed').length;
  const activeStage = includedNodes.find(
    (n) => n.id === runningNodeId || n.status === 'running'
  );

  return (
    <div
      ref={containerRef}
      data-testid="dag-canvas-container"
      className="relative h-[400px] w-full overflow-hidden rounded-2xl border-2 border-[#462f5b]/25 bg-gradient-to-br from-[#f8f7ff] via-white to-[#d5d4ff]/45 shadow-md shadow-[#462f5b]/10 dark:border-[#d5d4ff]/20 dark:from-[#1a1025] dark:via-[#221632] dark:to-[#2e1b44]"
    >
      {/* Live Execution Stage Status Strip */}
      <div className="pointer-events-none absolute left-3 top-3 z-10 flex flex-wrap items-center gap-2">
        <span className="rounded-full border border-[#462f5b]/25 bg-[#d5d4ff] px-2.5 py-1 font-mono text-[10px] font-bold text-[#462f5b] shadow-sm dark:border-[#d5d4ff]/30 dark:bg-[#462f5b] dark:text-[#d5d4ff]">
          Stages: {completedCount}/{includedNodes.length} completed
        </span>
        {activeStage && (
          <span className="inline-flex items-center gap-1 rounded-full bg-[#f9d67a] px-2.5 py-1 text-[10px] font-bold text-[#241630] shadow-sm">
            <Loader2 className="h-3 w-3 animate-spin" />
            Processing: {activeStage.label}
          </span>
        )}
        {!activeStage && failedCount > 0 && (
          <span className="rounded-full bg-[#b42625] px-2.5 py-1 text-[10px] font-bold text-white shadow-sm">
            {failedCount} Stage Failed
          </span>
        )}
        {!activeStage && failedCount === 0 && status === 'completed' && (
          <span className="rounded-full bg-[#a2cca8] px-2.5 py-1 text-[10px] font-bold text-[#241630] shadow-sm">
            Execution Verified
          </span>
        )}
      </div>

      {/* Color Semantics Legend */}
      <div className="pointer-events-none absolute right-3 top-3 z-10 hidden sm:flex items-center gap-2.5 rounded-full border border-[#462f5b]/20 bg-white/95 px-3 py-1 text-[10px] font-semibold text-[#462f5b] shadow-sm dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38]/95 dark:text-[#d5d4ff]">
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-[#462f5b] dark:bg-[#d5d4ff]" /> Router/Large
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-[#f9d67a]" /> Running/Gate
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-[#e66514]" /> Verifier
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-[#a2cca8]" /> Done
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full border border-dashed border-[#462f5b] bg-[#d5d4ff]" /> Skipped
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-[#b42625]" /> Failed/Risk
        </span>
      </div>

      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        fitView
        fitViewOptions={{ padding: 0.18 }}
        minZoom={0.25}
        maxZoom={1.75}
        onNodeClick={(_ev, node) => {
          const spec = (node.data as { spec: GraphNodeSpec }).spec;
          onSelectNode(spec);
        }}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={20} size={1.4} color="rgba(70, 47, 91, 0.20)" />
        <Controls />
      </ReactFlow>
    </div>
  );
};

export const PathGraph: React.FC<PathGraphProps> = (props) => (
  <ReactFlowProvider>
    <PathGraphInner {...props} />
  </ReactFlowProvider>
);
