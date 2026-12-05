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
  Calculator,
  CheckCircle2,
  Cpu,
  Database,
  Flag,
  GitBranch,
  Layers,
  Loader2,
  ShieldCheck,
  Sparkles,
  Split,
  XCircle,
} from 'lucide-react';
import {
  DecompositionGraph as DecompositionGraphData,
  DecompositionGraphNode,
} from '../../types/decomposition';

const PALETTE = {
  purple: '#462f5b',
  lavender: '#d5d4ff',
  red: '#b42625',
  yellow: '#f9d67a',
  green: '#a2cca8',
} as const;

function getTaskIcon(nodeType: string, cls: string) {
  switch (nodeType) {
    case 'origin':
      return <Sparkles className={cls} />;
    case 'decision':
      return <GitBranch className={cls} />;
    case 'retrieval':
      return <Database className={cls} />;
    case 'calculation':
      return <Calculator className={cls} />;
    case 'verification':
      return <ShieldCheck className={cls} />;
    case 'analysis':
    case 'reasoning':
      return <Activity className={cls} />;
    case 'aggregation':
      return <Layers className={cls} />;
    case 'output':
      return <Flag className={cls} />;
    default:
      return <Cpu className={cls} />;
  }
}

interface DecompEdgeData {
  edgeType: string;
  sourceStatus: string;
  targetStatus: string;
  label?: string;
}

const DecompFlowEdge: React.FC<EdgeProps<DecompEdgeData>> = ({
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
    borderRadius: 14,
  });

  const isFailed = data?.targetStatus === 'failed' || data?.sourceStatus === 'failed';
  const isRunning = data?.targetStatus === 'running';
  const isCompleted =
    (data?.sourceStatus === 'completed' || data?.sourceStatus === 'redecomposed') &&
    data?.targetStatus === 'completed';
  const isRedec = data?.edgeType === 'redecompose';

  const strokeColor = isFailed
    ? PALETTE.red
    : isRunning
    ? PALETTE.yellow
    : isCompleted
    ? PALETTE.green
    : isRedec
    ? PALETTE.purple
    : PALETTE.purple;

  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const showParticle = !prefersReducedMotion && (isRunning || isCompleted);

  return (
    <>
      <path
        id={`${id}-glow`}
        d={edgePath}
        fill="none"
        stroke={strokeColor}
        strokeOpacity={isRunning ? 0.3 : isCompleted ? 0.24 : 0.12}
        strokeWidth={isRunning ? 6 : 4}
        strokeLinecap="round"
      />
      <path
        id={id}
        d={edgePath}
        fill="none"
        stroke={strokeColor}
        strokeWidth={isRunning || isRedec ? 2.4 : 2}
        strokeDasharray={isRunning || isRedec || data?.edgeType === 'parallel' ? '6 4' : undefined}
        className={isRunning ? 'nr-edge-flow' : undefined}
        markerEnd={markerEnd}
        strokeLinecap="round"
      />
      {showParticle && (
        <circle
          r={isRunning ? 4 : 3}
          fill={isRunning ? PALETTE.yellow : PALETTE.green}
          stroke={PALETTE.purple}
          strokeWidth={1.2}
        >
          <animateMotion dur={isRunning ? '1s' : '2.4s'} repeatCount="indefinite" path={edgePath} />
        </circle>
      )}
      {data?.label && (
        <EdgeLabelRenderer>
          <div
            style={{ transform: `translate(-50%, -50%) translate(${labelX}px,${labelY - 12}px)` }}
            className="nodrag nopan pointer-events-none absolute rounded-full border border-[#462f5b]/50 bg-[#f9d67a] px-2 py-0.5 font-mono text-[9px] font-bold uppercase text-[#241630] shadow-sm"
          >
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
};

const DecompNode: React.FC<NodeProps<{ node: DecompositionGraphNode; selected: boolean }>> = ({ data }) => {
  const { node, selected } = data;
  const st = node.status;

  let cardCls = 'border-[#462f5b]/40 bg-[#d5d4ff]/45 text-[#241630] dark:border-[#d5d4ff]/35 dark:bg-[#2a1c3d] dark:text-[#f3f2ff]';
  let topBarCls = 'bg-[#462f5b] dark:bg-[#d5d4ff]';
  let badgeCls = 'bg-[#d5d4ff] text-[#462f5b] border border-[#462f5b]/25';

  if (st === 'running') {
    cardCls = 'node-running border-[#f9d67a] bg-gradient-to-b from-[#f9d67a]/40 to-white text-[#241630] shadow-md dark:from-[#f9d67a]/25 dark:to-[#241630] dark:text-white';
    topBarCls = 'bg-[#f9d67a]';
    badgeCls = 'bg-[#f9d67a] text-[#241630] font-bold';
  } else if (st === 'completed') {
    cardCls = 'border-[#a2cca8] bg-gradient-to-b from-[#a2cca8]/30 to-white text-[#241630] shadow-md dark:from-[#a2cca8]/20 dark:to-[#241630] dark:text-[#f3f2ff]';
    topBarCls = 'bg-[#a2cca8]';
    badgeCls = 'bg-[#a2cca8] text-[#241630] font-bold';
  } else if (st === 'failed') {
    cardCls = 'border-[#b42625] bg-gradient-to-b from-[#b42625]/18 to-white text-[#241630] shadow-md dark:from-[#b42625]/25 dark:to-[#241630] dark:text-white';
    topBarCls = 'bg-[#b42625]';
    badgeCls = 'bg-[#b42625] text-white font-bold';
  } else if (st === 'redecomposed') {
    cardCls = 'border-[#462f5b] bg-gradient-to-b from-[#462f5b]/15 to-[#d5d4ff]/50 text-[#241630] shadow-sm dark:from-[#462f5b]/60 dark:to-[#241630] dark:text-[#f3f2ff]';
    topBarCls = 'bg-[#462f5b]';
    badgeCls = 'bg-[#462f5b] text-[#d5d4ff] font-bold';
  } else if (st === 'skipped' || st === 'cancelled') {
    cardCls = 'border-dashed border-[#462f5b]/50 bg-[#eeecff] text-[#462f5b] dark:border-[#d5d4ff]/40 dark:bg-[#241630] dark:text-[#d5d4ff]';
    topBarCls = 'bg-[#462f5b]/45';
    badgeCls = 'bg-[#462f5b]/15 text-[#462f5b] dark:bg-white/10 dark:text-[#d5d4ff]';
  }

  return (
    <div
      data-testid={`decomp-node-${node.id}`}
      className={`min-w-[205px] max-w-[235px] overflow-hidden rounded-xl border-2 transition-all duration-300 cursor-pointer hover:-translate-y-0.5 hover:shadow-lg ${cardCls} ${
        selected ? 'ring-2 ring-[#462f5b] ring-offset-2 ring-offset-[#d5d4ff] dark:ring-[#f9d67a] dark:ring-offset-[#1a1124]' : ''
      }`}
    >
      <div className={`h-1.5 w-full ${topBarCls}`} />
      <div className="px-3 py-2.5">
        <Handle
          type="target"
          position={Position.Left}
          className="!h-2.5 !w-2.5 !border-2 !border-white !bg-[#462f5b] dark:!border-[#241630] dark:!bg-[#d5d4ff]"
        />
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#462f5b]/25 bg-white text-[#462f5b] dark:bg-[#1a1124] dark:text-[#d5d4ff]">
              {getTaskIcon(node.node_type, 'h-4 w-4')}
            </span>
            <div className="min-w-0">
              <div className="truncate text-xs font-extrabold leading-tight">{node.label}</div>
              <div className="mt-0.5 flex flex-wrap items-center gap-1">
                {node.task_id && (
                  <span className="rounded bg-[#462f5b] px-1.5 py-[1px] font-mono text-[9px] font-bold text-[#d5d4ff]">
                    {node.task_id}
                  </span>
                )}
                {node.is_parallel && (
                  <span className="rounded bg-[#d5d4ff] px-1.5 py-[1px] text-[9px] font-bold text-[#462f5b]">
                    PARALLEL
                  </span>
                )}
                {node.is_redecomposed && (
                  <span className="inline-flex items-center gap-0.5 rounded bg-[#f9d67a] px-1.5 py-[1px] text-[9px] font-bold text-[#241630]">
                    <Split className="h-2.5 w-2.5" /> SPLIT
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className="shrink-0 pt-0.5">
            {st === 'running' && <Loader2 className="h-4 w-4 animate-spin text-[#462f5b] dark:text-[#f9d67a]" />}
            {st === 'completed' && (
              <span className="flex h-5 w-5 items-center justify-center rounded-full bg-[#a2cca8] text-[#241630]">
                <CheckCircle2 className="h-3.5 w-3.5" />
              </span>
            )}
            {st === 'failed' && <XCircle className="h-4 w-4 text-[#b42625]" />}
          </div>
        </div>

        {node.model_id && (
          <div className="mt-1.5 truncate rounded bg-[#462f5b]/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#462f5b] dark:bg-white/10 dark:text-[#d5d4ff]">
            {node.model_id}
          </div>
        )}

        <div className="mt-2 flex items-center justify-between gap-1.5 text-[10px]">
          <span className={`rounded-md px-2 py-0.5 uppercase tracking-wide ${badgeCls}`}>{st}</span>
          {node.latency_ms > 0 && (
            <span className="font-mono font-bold text-[#462f5b] dark:text-[#f9d67a]">
              {Math.round(node.latency_ms)}ms
            </span>
          )}
        </div>
        {node.cost_usd > 0 && (
          <div className="mt-1 text-right font-mono text-[10px] font-semibold text-[#462f5b]/80 dark:text-[#a2cca8]">
            ${node.cost_usd.toFixed(6)}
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

const nodeTypes = { decompNode: DecompNode };
const edgeTypes = { decompEdge: DecompFlowEdge };

function layoutGraph(
  graph: DecompositionGraphData,
  selectedNodeId: string | null
): { nodes: Node[]; edges: Edge[] } {
  const incoming = new Map<string, string[]>();
  const outgoing = new Map<string, string[]>();
  const statusById = new Map<string, string>();
  for (const n of graph.nodes) {
    incoming.set(n.id, []);
    outgoing.set(n.id, []);
    statusById.set(n.id, n.status);
  }
  for (const e of graph.edges) {
    outgoing.get(e.source)?.push(e.target);
    incoming.get(e.target)?.push(e.source);
  }

  // Compute longest-path layer (column) for clean left-to-right parallel & sequential visualization
  const layer = new Map<string, number>();
  for (const n of graph.nodes) layer.set(n.id, 0);
  for (let pass = 0; pass < graph.nodes.length; pass++) {
    let changed = false;
    for (const e of graph.edges) {
      const nextL = (layer.get(e.source) ?? 0) + 1;
      if (nextL > (layer.get(e.target) ?? 0)) {
        layer.set(e.target, nextL);
        changed = true;
      }
    }
    if (!changed) break;
  }

  const byLayer = new Map<number, DecompositionGraphNode[]>();
  for (const n of graph.nodes) {
    const l = layer.get(n.id) ?? 0;
    const arr = byLayer.get(l) ?? [];
    arr.push(n);
    byLayer.set(l, arr);
  }

  const rfNodes: Node[] = [];
  for (const [l, group] of Array.from(byLayer.entries()).sort((a, b) => a[0] - b[0])) {
    const totalH = (group.length - 1) * 145;
    const startY = 200 - totalH / 2;
    group.forEach((n, idx) => {
      rfNodes.push({
        id: n.id,
        type: 'decompNode',
        position: { x: 24 + l * 285, y: Math.max(24, startY + idx * 145) },
        data: { node: n, selected: selectedNodeId === n.id },
      });
    });
  }

  const rfEdges: Edge[] = graph.edges.map((e) => {
    const srcSt = statusById.get(e.source) ?? 'pending';
    const tgtSt = statusById.get(e.target) ?? 'pending';
    const color =
      tgtSt === 'failed' || srcSt === 'failed'
        ? PALETTE.red
        : tgtSt === 'running'
        ? PALETTE.yellow
        : srcSt === 'completed' && tgtSt === 'completed'
        ? PALETTE.green
        : PALETTE.purple;
    return {
      id: e.id,
      source: e.source,
      target: e.target,
      type: 'decompEdge',
      data: {
        edgeType: e.edge_type,
        sourceStatus: srcSt,
        targetStatus: tgtSt,
        label: e.label || undefined,
      },
      markerEnd: { type: MarkerType.ArrowClosed, color },
    };
  });

  return { nodes: rfNodes, edges: rfEdges };
}

interface DecompositionGraphProps {
  graph: DecompositionGraphData | null;
  selectedNodeId: string | null;
  onSelectNode: (node: DecompositionGraphNode) => void;
}

const DecompositionGraphInner: React.FC<DecompositionGraphProps> = ({
  graph,
  selectedNodeId,
  onSelectNode,
}) => {
  const [rfNodes, setRfNodes, onNodesChange] = useNodesState([]);
  const [rfEdges, setRfEdges, onEdgesChange] = useEdgesState([]);
  const { fitView } = useReactFlow();
  const nodesInitialized = useNodesInitialized();
  const containerRef = React.useRef<HTMLDivElement | null>(null);
  const lastLayoutKey = React.useRef('');

  React.useEffect(() => {
    if (!graph || graph.nodes.length === 0) return;
    const { nodes, edges } = layoutGraph(graph, selectedNodeId);
    setRfNodes(nodes);
    setRfEdges(edges);
  }, [graph, selectedNodeId, setRfNodes, setRfEdges]);

  const layoutKey = React.useMemo(() => {
    if (!graph) return '';
    return `${graph.nodes.map((n) => n.id).join(',')}|${graph.edges.length}`;
  }, [graph]);

  React.useEffect(() => {
    if (!nodesInitialized || !layoutKey) return;
    if (lastLayoutKey.current !== layoutKey) {
      lastLayoutKey.current = layoutKey;
      requestAnimationFrame(() => fitView({ padding: 0.18, duration: 220 }));
    }
  }, [nodesInitialized, layoutKey, fitView]);

  React.useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const obs = new ResizeObserver(() => {
      if (rfNodes.length > 0) requestAnimationFrame(() => fitView({ padding: 0.18, duration: 0 }));
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, [fitView, rfNodes.length]);

  if (!graph || graph.nodes.length === 0) {
    return (
      <div className="flex h-[430px] items-center justify-center rounded-2xl border-2 border-dashed border-[#462f5b]/30 bg-white/80 px-6 text-center text-sm text-[#462f5b]/80 dark:border-[#d5d4ff]/20 dark:bg-[#231730]/70 dark:text-[#d5d4ff]/80">
        Enter a complex query above and click <strong>Decompose &amp; Execute</strong> to visualize the multi-route execution DAG.
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      data-testid="decomposition-dag-canvas"
      className="relative h-[450px] w-full overflow-hidden rounded-2xl border-2 border-[#462f5b]/25 bg-gradient-to-br from-[#f8f7ff] via-white to-[#d5d4ff]/45 shadow-md dark:border-[#d5d4ff]/20 dark:from-[#1a1025] dark:via-[#221632] dark:to-[#2e1b44]"
    >
      <div className="pointer-events-none absolute right-3 top-3 z-10 hidden sm:flex items-center gap-2.5 rounded-full border border-[#462f5b]/20 bg-white/95 px-3 py-1 text-[10px] font-semibold text-[#462f5b] shadow-sm dark:border-[#d5d4ff]/20 dark:bg-[#2a1c38]/95 dark:text-[#d5d4ff]">
        <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-[#d5d4ff] border border-[#462f5b]" /> Pending</span>
        <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-[#f9d67a]" /> Running</span>
        <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-[#a2cca8]" /> Completed</span>
        <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-[#462f5b]" /> Re-decomposed</span>
        <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-[#b42625]" /> Failed</span>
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
          onSelectNode((node.data as { node: DecompositionGraphNode }).node);
        }}
        proOptions={{ hideAttribution: true }}
      >
        <Background gap={20} size={1.4} color="rgba(70, 47, 91, 0.2)" />
        <Controls />
      </ReactFlow>
    </div>
  );
};

export const DecompositionGraph: React.FC<DecompositionGraphProps> = (props) => (
  <ReactFlowProvider>
    <DecompositionGraphInner {...props} />
  </ReactFlowProvider>
);
