import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import api from "./api";
import "./App.css";

// ─────────────────────────────────────────────────────────────────────────────
// PIPELINE REGISTRY — 5 predefined pipelines
// ─────────────────────────────────────────────────────────────────────────────
const PIPELINE_REGISTRY = [
  // ── 1. ML Training ───────────────────────────────────────────────────────
  {
    id: "ml_training",
    name: "ML Training Pipeline",
    category: "Machine Learning",
    description:
      "Extract → clean → CPU+GPU feature engineering → train → evaluate → register",
    color: "#4fc3f7",
    icon: "◈",
    totalCPU: 4,
    totalGPU: 1,
    nodes: [
      {
        id: "A",
        label: "Extract Raw",
        resource: "CPU",
        cost: 2.0,
        maxRetries: 2,
        x: 340,
        y: 60,
      },
      {
        id: "B",
        label: "Clean Data",
        resource: "CPU",
        cost: 3.0,
        maxRetries: 2,
        x: 340,
        y: 170,
      },
      {
        id: "C",
        label: "Features CPU",
        resource: "CPU",
        cost: 5.0,
        maxRetries: 1,
        x: 180,
        y: 290,
      },
      {
        id: "D",
        label: "Features GPU",
        resource: "GPU",
        cost: 30.0,
        maxRetries: 1,
        x: 510,
        y: 290,
      },
      {
        id: "E",
        label: "Train Model",
        resource: "GPU",
        cost: 120.0,
        maxRetries: 0,
        x: 340,
        y: 410,
      },
      {
        id: "F",
        label: "Evaluate",
        resource: "CPU",
        cost: 4.0,
        maxRetries: 1,
        x: 340,
        y: 510,
      },
      {
        id: "G",
        label: "Register",
        resource: "CPU",
        cost: 1.0,
        maxRetries: 3,
        x: 340,
        y: 610,
      },
    ],
    edges: [
      { from: "A", to: "B" },
      { from: "B", to: "C" },
      { from: "B", to: "D" },
      { from: "C", to: "E" },
      { from: "D", to: "E" },
      { from: "E", to: "F" },
      { from: "F", to: "G" },
    ],
  },

  // ── 2. NLP Fine-tuning ───────────────────────────────────────────────────
  {
    id: "nlp_finetune",
    name: "NLP Fine-tuning",
    category: "Natural Language Processing",
    description:
      "Tokenise corpus → build vocab → encode → fine-tune language model → feedback tuning → eval + ONNX export",
    color: "#69d991",
    icon: "⟨T⟩",
    totalCPU: 4,
    totalGPU: 2,
    nodes: [
      {
        id: "A",
        label: "Load Corpus",
        resource: "CPU",
        cost: 1.5,
        maxRetries: 2,
        x: 340,
        y: 55,
      },
      {
        id: "B",
        label: "Tokenise",
        resource: "CPU",
        cost: 4.0,
        maxRetries: 1,
        x: 340,
        y: 155,
      },
      {
        id: "C",
        label: "Build Vocab",
        resource: "CPU",
        cost: 2.0,
        maxRetries: 1,
        x: 180,
        y: 265,
      },
      {
        id: "D",
        label: "Encode Dataset",
        resource: "GPU",
        cost: 20.0,
        maxRetries: 1,
        x: 510,
        y: 265,
      },
      {
        id: "E",
        label: "Fine-tune Model",
        resource: "GPU",
        cost: 200.0,
        maxRetries: 0,
        x: 340,
        y: 375,
      },
      {
        id: "F",
        label: "Feedback Reward",
        resource: "GPU",
        cost: 60.0,
        maxRetries: 1,
        x: 340,
        y: 475,
      },
      {
        id: "G",
        label: "Eval BLEU",
        resource: "CPU",
        cost: 5.0,
        maxRetries: 1,
        x: 185,
        y: 575,
      },
      {
        id: "H",
        label: "Export ONNX",
        resource: "CPU",
        cost: 2.0,
        maxRetries: 2,
        x: 505,
        y: 575,
      },
    ],
    edges: [
      { from: "A", to: "B" },
      { from: "B", to: "C" },
      { from: "B", to: "D" },
      { from: "C", to: "E" },
      { from: "D", to: "E" },
      { from: "E", to: "F" },
      { from: "F", to: "G" },
      { from: "F", to: "H" },
    ],
  },

  // ── 3. Computer Vision ───────────────────────────────────────────────────
  {
    id: "cv_pipeline",
    name: "Computer Vision",
    category: "Computer Vision",
    description:
      "Ingest → augment + val-split → backbone + detection head → NMS → COCO eval + TensorRT",
    color: "#f0a500",
    icon: "◉",
    totalCPU: 6,
    totalGPU: 2,
    nodes: [
      {
        id: "A",
        label: "Ingest Images",
        resource: "CPU",
        cost: 3.0,
        maxRetries: 2,
        x: 340,
        y: 55,
      },
      {
        id: "B",
        label: "Augmentation",
        resource: "CPU",
        cost: 6.0,
        maxRetries: 1,
        x: 200,
        y: 160,
      },
      {
        id: "C",
        label: "Val Split",
        resource: "CPU",
        cost: 1.0,
        maxRetries: 1,
        x: 490,
        y: 160,
      },
      {
        id: "D",
        label: "Backbone",
        resource: "GPU",
        cost: 45.0,
        maxRetries: 1,
        x: 200,
        y: 280,
      },
      {
        id: "E",
        label: "Det Head",
        resource: "GPU",
        cost: 80.0,
        maxRetries: 0,
        x: 490,
        y: 280,
      },
      {
        id: "F",
        label: "NMS",
        resource: "CPU",
        cost: 3.0,
        maxRetries: 1,
        x: 340,
        y: 395,
      },
      {
        id: "G",
        label: "COCO Eval",
        resource: "CPU",
        cost: 8.0,
        maxRetries: 1,
        x: 200,
        y: 495,
      },
      {
        id: "H",
        label: "TensorRT",
        resource: "GPU",
        cost: 15.0,
        maxRetries: 2,
        x: 490,
        y: 495,
      },
    ],
    edges: [
      { from: "A", to: "B" },
      { from: "A", to: "C" },
      { from: "B", to: "D" },
      { from: "C", to: "E" },
      { from: "D", to: "F" },
      { from: "E", to: "F" },
      { from: "F", to: "G" },
      { from: "F", to: "H" },
    ],
  },

  // ── 4. Data ETL ──────────────────────────────────────────────────────────
  {
    id: "etl_pipeline",
    name: "Data ETL Pipeline",
    category: "Data Engineering",
    description:
      "S3 ingest → validate → 3 parallel transforms → merge → quality check → warehouse load",
    color: "#bb86fc",
    icon: "⊞",
    totalCPU: 8,
    totalGPU: 0,
    nodes: [
      {
        id: "A",
        label: "S3 Ingest",
        resource: "CPU",
        cost: 2.0,
        maxRetries: 3,
        x: 340,
        y: 55,
      },
      {
        id: "B",
        label: "Validate",
        resource: "CPU",
        cost: 1.5,
        maxRetries: 2,
        x: 340,
        y: 150,
      },
      {
        id: "C",
        label: "Transform A",
        resource: "CPU",
        cost: 4.0,
        maxRetries: 1,
        x: 155,
        y: 265,
      },
      {
        id: "D",
        label: "Transform B",
        resource: "CPU",
        cost: 5.0,
        maxRetries: 1,
        x: 340,
        y: 265,
      },
      {
        id: "E",
        label: "Transform C",
        resource: "CPU",
        cost: 3.5,
        maxRetries: 1,
        x: 530,
        y: 265,
      },
      {
        id: "F",
        label: "Merge Streams",
        resource: "CPU",
        cost: 3.0,
        maxRetries: 1,
        x: 340,
        y: 375,
      },
      {
        id: "G",
        label: "Quality Check",
        resource: "CPU",
        cost: 2.0,
        maxRetries: 2,
        x: 340,
        y: 470,
      },
      {
        id: "H",
        label: "Load Warehouse",
        resource: "CPU",
        cost: 4.0,
        maxRetries: 3,
        x: 340,
        y: 565,
      },
    ],
    edges: [
      { from: "A", to: "B" },
      { from: "B", to: "C" },
      { from: "B", to: "D" },
      { from: "B", to: "E" },
      { from: "C", to: "F" },
      { from: "D", to: "F" },
      { from: "E", to: "F" },
      { from: "F", to: "G" },
      { from: "G", to: "H" },
    ],
  },

  // ── 5. Reinforcement Learning ────────────────────────────────────────────
  {
    id: "rl_pipeline",
    name: "RL Training",
    category: "Reinforcement Learning",
    description:
      "Build env → parallel rollout workers → advantage estimation → PPO update → eval + checkpoint",
    color: "#ff7eb3",
    icon: "⟳",
    totalCPU: 8,
    totalGPU: 2,
    nodes: [
      {
        id: "A",
        label: "Build Env",
        resource: "CPU",
        cost: 1.0,
        maxRetries: 1,
        x: 340,
        y: 55,
      },
      {
        id: "B",
        label: "Rollout W1",
        resource: "CPU",
        cost: 8.0,
        maxRetries: 1,
        x: 160,
        y: 160,
      },
      {
        id: "C",
        label: "Rollout W2",
        resource: "CPU",
        cost: 8.0,
        maxRetries: 1,
        x: 340,
        y: 160,
      },
      {
        id: "D",
        label: "Rollout W3",
        resource: "CPU",
        cost: 8.0,
        maxRetries: 1,
        x: 520,
        y: 160,
      },
      {
        id: "E",
        label: "Advantage Est",
        resource: "CPU",
        cost: 3.0,
        maxRetries: 1,
        x: 340,
        y: 280,
      },
      {
        id: "F",
        label: "PPO Update",
        resource: "GPU",
        cost: 40.0,
        maxRetries: 0,
        x: 340,
        y: 380,
      },
      {
        id: "G",
        label: "Eval Episode",
        resource: "CPU",
        cost: 5.0,
        maxRetries: 1,
        x: 205,
        y: 475,
      },
      {
        id: "H",
        label: "Checkpoint",
        resource: "CPU",
        cost: 1.0,
        maxRetries: 3,
        x: 485,
        y: 475,
      },
    ],
    edges: [
      { from: "A", to: "B" },
      { from: "A", to: "C" },
      { from: "A", to: "D" },
      { from: "B", to: "E" },
      { from: "C", to: "E" },
      { from: "D", to: "E" },
      { from: "E", to: "F" },
      { from: "F", to: "G" },
      { from: "F", to: "H" },
    ],
  },
];

// ─────────────────────────────────────────────────────────────────────────────
// CONSTANTS
// ─────────────────────────────────────────────────────────────────────────────
const STATUS_META = {
  PENDING: { color: "#3a3f4e", label: "Pending" },
  READY: { color: "#f0a500", label: "Ready" },
  RUNNING: { color: "#4fc3f7", label: "Running" },
  DONE: { color: "#69d991", label: "Done" },
  SKIPPED: { color: "#bb86fc", label: "Cached" },
  FAILED: { color: "#ff5252", label: "Failed" },
  RETRYING: { color: "#f0a500", label: "Retrying" },
};
const RC = { CPU: "#4fc3f7", GPU: "#bb86fc", MIXED: "#f0a500" };

// ─────────────────────────────────────────────────────────────────────────────
// HELPERS
// ─────────────────────────────────────────────────────────────────────────────
function initNodes(pipeline) {
  return pipeline.nodes.reduce((a, n) => {
    const hasUpstream = pipeline.edges.some((e) => e.to === n.id);
    a[n.id] = {
      ...n,
      status: hasUpstream ? "PENDING" : "READY",
      startTime: null,
      endTime: null,
      progress: 0,
      result: null,
      cacheHit: false,
      retries: 0,
    };
    return a;
  }, {});
}

function computeCP(nodes, edges) {
  const dist = {};
  nodes.forEach((n) => {
    dist[n.id] = 0;
  });
  const inD = {};
  nodes.forEach((n) => {
    inD[n.id] = 0;
  });
  edges.forEach((e) => {
    inD[e.to] = (inD[e.to] || 0) + 1;
  });
  const q = nodes.filter((n) => inD[n.id] === 0).map((n) => n.id);
  const order = [];
  while (q.length) {
    const cur = q.shift();
    order.push(cur);
    edges
      .filter((e) => e.from === cur)
      .forEach((e) => {
        inD[e.to]--;
        if (inD[e.to] === 0) q.push(e.to);
      });
  }
  order.forEach((id) => {
    const node = nodes.find((n) => n.id === id);
    edges
      .filter((e) => e.from === id)
      .forEach((e) => {
        if (dist[id] + node.cost > dist[e.to])
          dist[e.to] = dist[id] + node.cost;
      });
  });
  const cp = new Set();
  function trace(id) {
    cp.add(id);
    edges
      .filter((e) => e.to === id)
      .forEach((e) => {
        const par = nodes.find((n) => n.id === e.from);
        if (par && dist[e.from] + par.cost === dist[id]) trace(e.from);
      });
  }
  nodes
    .filter((n) => edges.every((e) => e.from !== n.id))
    .forEach((n) => trace(n.id));
  return cp;
}

function autoLayout(nodes, edges) {
  const inD = {};
  nodes.forEach((n) => {
    inD[n.id] = 0;
  });
  edges.forEach((e) => {
    inD[e.to] = (inD[e.to] || 0) + 1;
  });
  const layers = [];
  const placed = new Set();
  let q = nodes.filter((n) => inD[n.id] === 0).map((n) => n.id);
  while (q.length > 0) {
    layers.push([...q]);
    q.forEach((id) => placed.add(id));
    const next = [];
    q.forEach((id) => {
      edges
        .filter((e) => e.from === id)
        .forEach((e) => {
          if (!placed.has(e.to)) {
            const ok = edges
              .filter((ep) => ep.to === e.to)
              .every((ep) => placed.has(ep.from));
            if (ok && !next.includes(e.to)) next.push(e.to);
          }
        });
    });
    q = next;
  }
  const pos = {};
  layers.forEach((layer, li) => {
    const y = 60 + li * 110;
    layer.forEach((id, ni) => {
      const x = (680 / (layer.length + 1)) * (ni + 1);
      pos[id] = { x, y };
    });
  });
  return pos;
}

// ─────────────────────────────────────────────────────────────────────────────
// PIPELINE BUILDER — stable sub-components (outside builder to avoid remounts)
// ─────────────────────────────────────────────────────────────────────────────
function SI({ val, onChange, placeholder, style = {} }) {
  return (
    <input
      value={val}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      style={{
        background: "#0d1117",
        border: "1px solid #1e2540",
        borderRadius: 5,
        padding: "5px 8px",
        color: "#c8cfe8",
        fontSize: 10,
        fontFamily: "inherit",
        outline: "none",
        ...style,
      }}
    />
  );
}

function SS({ val, onChange, opts, style = {} }) {
  return (
    <select
      value={val}
      onChange={(e) => onChange(e.target.value)}
      style={{
        background: "#0d1117",
        border: "1px solid #1e2540",
        borderRadius: 5,
        padding: "5px 6px",
        color: "#c8cfe8",
        fontSize: 10,
        fontFamily: "inherit",
        outline: "none",
        cursor: "pointer",
        ...style,
      }}
    >
      {opts.map((o) => (
        <option key={o} value={o}>
          {o}
        </option>
      ))}
    </select>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// DAG GRAPH SVG  — with pan + zoom
// ─────────────────────────────────────────────────────────────────────────────
function ResourceBar({ label, used, total, color }) {
  return (
    <div style={{ marginBottom: 9 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 9,
          color: "#6a7a9a",
          marginBottom: 3,
          fontFamily: "'IBM Plex Mono',monospace",
        }}
      >
        <span style={{ color }}>{label}</span>
        <span style={{ color: "#c8cfe8" }}>
          {used}/{total}
        </span>
      </div>
      <div
        style={{
          height: 6,
          background: "#1e2540",
          borderRadius: 3,
          overflow: "hidden",
        }}
      >
        <div
          style={{
            height: "100%",
            width: `${total > 0 ? (used / total) * 100 : 0}%`,
            background: color,
            borderRadius: 3,
            boxShadow: `0 0 7px ${color}55`,
            transition: "width 0.5s",
          }}
        />
      </div>
      <div style={{ display: "flex", gap: 3, marginTop: 3 }}>
        {Array.from({ length: total }, (_, i) => (
          <div
            key={i}
            style={{
              width: 10,
              height: 10,
              borderRadius: 2,
              background: i < used ? color + "33" : "#1e2540",
              border: `1px solid ${i < used ? color : "#2a3650"}`,
              boxShadow: i < used ? `0 0 4px ${color}44` : "none",
              transition: "all 0.3s",
            }}
          />
        ))}
      </div>
    </div>
  );
}

function NodeFact({ l, v, c }) {
  return (
    <div
      style={{
        display: "flex",
        justifyContent: "space-between",
        padding: "4px 0",
        borderBottom: "1px solid #1a2035",
      }}
    >
      <span
        style={{
          fontSize: 8.5,
          color: "#4a5270",
          fontFamily: "'IBM Plex Mono',monospace",
        }}
      >
        {l}
      </span>
      <span
        style={{
          fontSize: 9,
          color: c || "#c8cfe8",
          fontFamily: "'IBM Plex Mono',monospace",
          fontWeight: 600,
        }}
      >
        {v}
      </span>
    </div>
  );
}

function DAGGraph({
  pipeline,
  nodeStates,
  selectedNode,
  onSelect,
  animTick,
  positions,
}) {
  const SVG_W = 680;
  const maxY = Math.max(
    ...pipeline.nodes.map((n) => (positions[n.id] || { y: 0 }).y),
  );
  const SVG_H = maxY + 90;
  const cp = useMemo(() => computeCP(pipeline.nodes, pipeline.edges), [pipeline]);
  const getP = (id) => positions[id] || { x: 340, y: 300 };
  const eDone = (e) => {
    const f = nodeStates[e.from];
    return f && (f.status === "DONE" || f.status === "SKIPPED");
  };

  const svgRef = useRef(null);
  const [viewport, setViewport] = useState({
    pipelineId: pipeline.id,
    zoom: 1,
    pan: { x: 0, y: 0 },
  });
  const [isPanning, setIsPanning] = useState(false);
  const dragging = useRef(false);
  const lastPos = useRef({ x: 0, y: 0 });

  const activeViewport =
    viewport.pipelineId === pipeline.id
      ? viewport
      : { pipelineId: pipeline.id, zoom: 1, pan: { x: 0, y: 0 } };
  const { zoom, pan } = activeViewport;

  const setZoomValue = useCallback(
    (updater) => {
      setViewport((prev) => {
        const base =
          prev.pipelineId === pipeline.id
            ? prev
            : { pipelineId: pipeline.id, zoom: 1, pan: { x: 0, y: 0 } };
        const nextZoom =
          typeof updater === "function" ? updater(base.zoom) : updater;
        return { ...base, zoom: nextZoom };
      });
    },
    [pipeline.id],
  );

  const setPanValue = useCallback(
    (updater) => {
      setViewport((prev) => {
        const base =
          prev.pipelineId === pipeline.id
            ? prev
            : { pipelineId: pipeline.id, zoom: 1, pan: { x: 0, y: 0 } };
        const nextPan =
          typeof updater === "function" ? updater(base.pan) : updater;
        return { ...base, pan: nextPan };
      });
    },
    [pipeline.id],
  );

  const onWheel = useCallback((e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    setZoomValue((z) => Math.min(4, Math.max(0.2, z * delta)));
  }, [setZoomValue]);

  const onPointerDown = useCallback((e) => {
    if (e.button !== 0) return;
    dragging.current = true;
    setIsPanning(true);
    lastPos.current = { x: e.clientX, y: e.clientY };
    e.currentTarget.setPointerCapture(e.pointerId);
  }, []);

  const onPointerMove = useCallback((e) => {
    if (!dragging.current) return;
    const dx = e.clientX - lastPos.current.x;
    const dy = e.clientY - lastPos.current.y;
    lastPos.current = { x: e.clientX, y: e.clientY };
    setPanValue((p) => ({ x: p.x + dx, y: p.y + dy }));
  }, [setPanValue]);

  const onPointerUp = useCallback(() => {
    dragging.current = false;
    setIsPanning(false);
  }, []);

  const resetView = useCallback(() => {
    setViewport({ pipelineId: pipeline.id, zoom: 1, pan: { x: 0, y: 0 } });
  }, [pipeline.id]);

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      {/* Zoom controls */}
      <div
        style={{
          position: "absolute",
          bottom: 12,
          right: 12,
          zIndex: 10,
          display: "flex",
          flexDirection: "column",
          gap: 4,
        }}
      >
        {[
          {
            label: "+",
            action: () => setZoomValue((z) => Math.min(4, z * 1.25)),
          },
          {
            label: "−",
            action: () => setZoomValue((z) => Math.max(0.2, z / 1.25)),
          },
          { label: "⊡", action: resetView },
        ].map((btn) => (
          <button
            key={btn.label}
            onClick={btn.action}
            style={{
              width: 28,
              height: 28,
              background: "#13192bee",
              border: "1px solid #2a3650",
              borderRadius: 6,
              color: "#6a8aaa",
              fontSize: 14,
              lineHeight: 1,
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontFamily: "inherit",
              backdropFilter: "blur(4px)",
              transition: "border-color 0.15s, color 0.15s",
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.borderColor = "#4fc3f7";
              e.currentTarget.style.color = "#4fc3f7";
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.borderColor = "#2a3650";
              e.currentTarget.style.color = "#6a8aaa";
            }}
          >
            {btn.label}
          </button>
        ))}
        <div
          style={{
            fontSize: 8,
            color: "#3a4560",
            textAlign: "center",
            fontFamily: "'IBM Plex Mono',monospace",
            marginTop: 2,
          }}
        >
          {Math.round(zoom * 100)}%
        </div>
      </div>

      {/* Hint */}
      <div
        style={{
          position: "absolute",
          bottom: 12,
          left: 12,
          fontSize: 8,
          color: "#2a3550",
          fontFamily: "'IBM Plex Mono',monospace",
          pointerEvents: "none",
          lineHeight: 1.7,
        }}
      >
        scroll to zoom · drag to pan
      </div>

      <svg
        ref={svgRef}
        width="100%"
        height="100%"
        style={{ display: "block", cursor: isPanning ? "grabbing" : "grab" }}
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerUp}
      >
        <defs>
          {[
            ["Done", "#69d991"],
            ["Pending", "#2e3650"],
            ["Active", "#4fc3f7"],
          ].map(([t, c]) => (
            <marker
              key={t}
              id={`arr${t}`}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path
                d="M1 1L9 5L1 9"
                fill="none"
                stroke={c}
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </marker>
          ))}
          <filter id="gn">
            <feGaussianBlur stdDeviation="4" result="b" />
            <feMerge>
              <feMergeNode in="b" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <radialGradient id="bgn" cx="50%" cy="40%" r="60%">
            <stop offset="0%" stopColor="#1a2035" />
            <stop offset="100%" stopColor="#0d1117" />
          </radialGradient>
        </defs>



        {/* Panned + zoomed content group */}
        <g
          transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}
          style={{ transformOrigin: "center center" }}
        >
          {/* Inner card background */}
          <rect
            x="0" y="0"
            width={SVG_W}
            height={SVG_H}
            fill="url(#bgn)"
            rx="12"
          />
          {/* Dot grid */}
          {Array.from({ length: 13 }, (_, i) =>
            Array.from({ length: Math.ceil(SVG_H / 70) + 1 }, (_, j) => (
              <circle
                key={`${i}${j}`}
                cx={i * 56 + 12}
                cy={j * 70 + 12}
                r="1"
                fill="#ffffff07"
              />
            )),
          )}
          {/* Critical path glow */}
          {pipeline.edges
            .filter((e) => cp.has(e.from) && cp.has(e.to))
            .map((e, i) => {
              const fp = getP(e.from),
                tp = getP(e.to);
              return (
                <line
                  key={`c${i}`}
                  x1={fp.x}
                  y1={fp.y + 28}
                  x2={tp.x}
                  y2={tp.y - 28}
                  stroke="#f0a50018"
                  strokeWidth="22"
                  strokeLinecap="round"
                />
              );
            })}
          {/* Edges */}
          {pipeline.edges.map((e, i) => {
            const fp = getP(e.from),
              tp = getP(e.to);
            const act = eDone(e),
              run = nodeStates[e.from]?.status === "RUNNING";
            const col = act ? "#69d991" : run ? "#4fc3f7" : "#273050";
            const arr = act
              ? "url(#arrDone)"
              : run
                ? "url(#arrActive)"
                : "url(#arrPending)";
            const mx = (fp.x + tp.x) / 2,
              my = (fp.y + tp.y) / 2;
            const cx = fp.x === tp.x ? fp.x : mx;
            const d = `M ${fp.x} ${fp.y + 28} Q ${cx} ${my} ${tp.x} ${tp.y - 28}`;
            return (
              <g key={i}>
                {act && (
                  <path d={d} fill="none" stroke="#69d99128" strokeWidth="5" />
                )}
                <path
                  d={d}
                  fill="none"
                  stroke={col}
                  strokeWidth={act ? 2 : 1.5}
                  strokeDasharray={act ? "none" : "5 4"}
                  markerEnd={arr}
                  opacity={act ? 1 : 0.45}
                  style={{ transition: "stroke 0.4s" }}
                />
              </g>
            );
          })}
          {/* Nodes */}
          {pipeline.nodes.map((pn) => {
            const n = nodeStates[pn.id];
            if (!n) return null;
            const meta = STATUS_META[n.status] || STATUS_META.PENDING;
            const sel = selectedNode === pn.id,
              crit = cp.has(pn.id),
              run = n.status === "RUNNING";
            const pos = getP(pn.id);
            const pulse = run ? Math.sin(animTick * 0.12) * 4 : 0;
            return (
              <g
                key={pn.id}
                style={{ cursor: "pointer" }}
                onClick={() => onSelect(sel ? null : pn.id)}
              >
                {sel && (
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r="38"
                    fill="none"
                    stroke="#ffffff22"
                    strokeWidth="2"
                    strokeDasharray="4 3"
                  />
                )}
                {crit && (
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r="32"
                    fill="none"
                    stroke="#f0a50022"
                    strokeWidth="1.5"
                  />
                )}
                {run && (
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r={32 + pulse}
                    fill="none"
                    stroke="#4fc3f730"
                    strokeWidth="3"
                  />
                )}
                <circle
                  cx={pos.x}
                  cy={pos.y}
                  r="26"
                  fill={meta.color + "1e"}
                  stroke={meta.color}
                  strokeWidth={sel ? 2.5 : 1.8}
                  filter={run || n.status === "DONE" ? "url(#gn)" : "none"}
                  style={{ transition: "fill 0.4s,stroke 0.4s" }}
                />
                {run && n.progress > 0 && (
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r="26"
                    fill="none"
                    stroke={meta.color}
                    strokeWidth="3"
                    strokeDasharray={`${n.progress * 1.634} 163.4`}
                    transform={`rotate(-90 ${pos.x} ${pos.y})`}
                    opacity="0.9"
                  />
                )}
                <rect
                  x={pos.x - 13}
                  y={pos.y - 40}
                  width="26"
                  height="12"
                  rx="6"
                  fill={RC[pn.resource] + "25"}
                  stroke={RC[pn.resource]}
                  strokeWidth="0.5"
                />
                <text
                  x={pos.x}
                  y={pos.y - 33}
                  textAnchor="middle"
                  fill={RC[pn.resource]}
                  fontSize="7"
                  fontFamily="'JetBrains Mono',monospace"
                  fontWeight="600"
                >
                  {pn.resource}
                </text>
                {n.cacheHit && (
                  <>
                    <rect
                      x={pos.x + 14}
                      y={pos.y - 40}
                      width="18"
                      height="12"
                      rx="6"
                      fill="#bb86fc25"
                      stroke="#bb86fc"
                      strokeWidth="0.5"
                    />
                    <text
                      x={pos.x + 23}
                      y={pos.y - 33}
                      textAnchor="middle"
                      fill="#bb86fc"
                      fontSize="6.5"
                      fontFamily="'JetBrains Mono',monospace"
                    >
                      HIT
                    </text>
                  </>
                )}
                <text
                  x={pos.x}
                  y={pos.y + 1}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  fontSize="13"
                  fill={meta.color}
                  style={{ userSelect: "none" }}
                >
                  {n.status === "DONE"
                    ? "✓"
                    : n.status === "SKIPPED"
                      ? "⚡"
                      : n.status === "RUNNING"
                        ? "▶"
                        : n.status === "FAILED"
                          ? "✕"
                          : n.status === "READY"
                            ? "◉"
                            : "○"}
                </text>
                <text
                  x={pos.x}
                  y={pos.y + 40}
                  textAnchor="middle"
                  fill="#c0cae0"
                  fontSize="9.5"
                  fontFamily="'IBM Plex Mono',monospace"
                  fontWeight={crit ? "600" : "400"}
                >
                  {pn.label}
                </text>
              </g>
            );
          })}
          <g transform="translate(8,8)">
            {Object.entries(STATUS_META).map(([s, m], i) => (
              <g key={s} transform={`translate(0,${i * 16})`}>
                <circle
                  r="4"
                  cx="5"
                  cy="0"
                  fill={m.color + "25"}
                  stroke={m.color}
                  strokeWidth="1.2"
                />
                <text
                  x="13"
                  y="4"
                  fill="#5a6a8a"
                  fontSize="8"
                  fontFamily="'IBM Plex Mono',monospace"
                >
                  {m.label}
                </text>
              </g>
            ))}
            <g transform={`translate(0,${7 * 16 + 4})`}>
              <line
                x1="0"
                y1="0"
                x2="10"
                y2="0"
                stroke="#f0a50040"
                strokeWidth="7"
                strokeLinecap="round"
              />
              <text
                x="14"
                y="4"
                fill="#5a6a8a"
                fontSize="8"
                fontFamily="'IBM Plex Mono',monospace"
              >
                Critical path
              </text>
            </g>
          </g>
        </g>
      </svg>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// PIPELINE REGISTRY PANEL
// ─────────────────────────────────────────────────────────────────────────────
const CATEGORIES = [
  "All",
  "Machine Learning",
  "Natural Language Processing",
  "Computer Vision",
  "Data Engineering",
  "Reinforcement Learning",
];

function PipelineRegistry({ registeredPipelines, onSelect, activePipelineId }) {
  const [filter, setFilter] = useState("All");
  const [q, setQ] = useState("");
  const filtered = registeredPipelines.filter((p) => {
    const cOk = filter === "All" || p.category === filter;
    const qOk =
      !q.trim() ||
      p.name.toLowerCase().includes(q.toLowerCase()) ||
      p.category.toLowerCase().includes(q.toLowerCase()) ||
      (p.description || "").toLowerCase().includes(q.toLowerCase());
    return cOk && qOk;
  });

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        overflow: "hidden",
        background: "#111722",
        borderRight: "1px solid #1e2540",
      }}
    >
      <div style={{ display: "flex", gap: 4, padding: "10px 12px 8px", borderBottom: "1px solid #1a2035", flexShrink: 0 }}>
        <button style={{ border: "1px solid #2a3650", background: "#13192bee", color: "#6a8aaa", borderRadius: 6, padding: "5px 9px", fontSize: 9, cursor: "pointer", fontFamily: "inherit" }}>Pipelines</button>
        <button style={{ border: "1px solid #2a3650", background: "#13192bee", color: "#6a8aaa", borderRadius: 6, padding: "5px 9px", fontSize: 9, cursor: "pointer", fontFamily: "inherit" }}>+ Custom</button>
      </div>
      <div style={{ padding: "8px 10px 6px", borderBottom: "1px solid #1a2035", flexShrink: 0 }}>
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Search pipelines…"
          style={{ width: "100%", background: "#0d1320", border: "1px solid #1e2540", borderRadius: 6, padding: "5px 9px", color: "#c8cfe8", fontSize: 10.5, fontFamily: "inherit", outline: "none" }}
        />
      </div>
      <div
        style={{
          display: "flex",
          gap: 3,
          padding: "6px 12px",
          overflowX: "auto",
          borderBottom: "1px solid #1a2035",
          flexShrink: 0,
        }}
      >
        {CATEGORIES.map((cat) => (
          <button
            key={cat}
            onClick={() => setFilter(cat)}
            style={{
              whiteSpace: "nowrap",
              fontSize: 8.5,
              padding: "3px 8px",
              borderRadius: 9,
              border: "1px solid",
              cursor: "pointer",
              fontFamily: "inherit",
              background: filter === cat ? "#4fc3f718" : "transparent",
              borderColor: filter === cat ? "#4fc3f7" : "#2a3650",
              color: filter === cat ? "#4fc3f7" : "#4a5270",
            }}
          >
            {cat === "Natural Language Processing"
              ? "NLP"
              : cat === "Reinforcement Learning"
                ? "RL"
                : cat}
          </button>
        ))}
      </div>
      <div
        style={{
          flex: 1,
          overflowY: "auto",
          padding: "8px 10px",
          display: "flex",
          flexDirection: "column",
          gap: 6,
        }}
      >
        {filtered.map((p) => {
          const isA = activePipelineId === p.id;
          return (
            <div
              key={p.id}
              onClick={() => onSelect(p)}
              style={{
                background: isA ? p.color + "10" : "#0d1320",
                border: `1px solid ${isA ? p.color + "55" : "#1e2540"}`,
                borderRadius: 8,
                padding: "10px 11px",
                cursor: "pointer",
                transition: "all 0.15s",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignParagraph: "center",
                  gap: 7,
                  marginBottom: 5,
                }}
              >
                <div
                  style={{
                    width: 22,
                    height: 22,
                    borderRadius: 5,
                    flexShrink: 0,
                    background: p.color + "1a",
                    border: `1px solid ${p.color}33`,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: 10,
                    color: p.color,
                    fontFamily: "'IBM Plex Mono',monospace",
                  }}
                >
                  {p.icon}
                </div>
                <div style={{ flex: 1 }}>
                  <div
                    style={{
                      fontSize: 10.5,
                      fontWeight: 700,
                      color: isA ? p.color : "#c8cfe8",
                      fontFamily: "'IBM Plex Mono',monospace",
                    }}
                  >
                    {p.name}
                  </div>
                  <div
                    style={{ fontSize: 8.5, color: "#4a5270", marginTop: 1 }}
                  >
                    {p.category}
                    {p.custom ? " · Custom" : ""}
                  </div>
                </div>
                {isA && (
                  <div
                    style={{
                      fontSize: 8,
                      padding: "2px 6px",
                      borderRadius: 7,
                      background: p.color + "1a",
                      color: p.color,
                      fontFamily: "inherit",
                      fontWeight: 600,
                    }}
                  >
                    ACTIVE
                  </div>
                )}
              </div>
              <div
                style={{
                  fontSize: 9,
                  color: "#5a6a8a",
                  lineHeight: 1.5,
                  fontFamily: "'IBM Plex Mono',monospace",
                  marginBottom: 6,
                }}
              >
                {p.description}
              </div>
              <div style={{ display: "flex", gap: 10 }}>
                {[
                  {
                    l: "CPU",
                    v: p.nodes.filter((n) => n.resource === "CPU").length,
                    c: "#4fc3f7",
                  },
                  {
                    l: "GPU",
                    v: p.nodes.filter((n) => n.resource === "GPU").length,
                    c: "#bb86fc",
                  },
                  { l: "tasks", v: p.nodes.length, c: "#f0a500" },
                  { l: "edges", v: p.edges.length, c: "#69d991" },
                ].map((s) => (
                  <span key={s.l} style={{ fontSize: 8.5, color: "#4a5270" }}>
                    <span style={{ color: s.c }}>{s.v}</span> {s.l}
                  </span>
                ))}
              </div>
            </div>
          );
        })}
        {filtered.length === 0 && (
          <div
            style={{
              color: "#2e3650",
              fontSize: 10,
              padding: "12px 4px",
              fontFamily: "'IBM Plex Mono',monospace",
            }}
          >
            No pipelines match
          </div>
        )}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// CUSTOM PIPELINE BUILDER
// ─────────────────────────────────────────────────────────────────────────────
function PipelineBuilder({ onSave, onCancel }) {
  const [name, setName] = useState("My Pipeline");
  const [cat, setCat] = useState("Machine Learning");
  const [desc, setDesc] = useState("");
  const [nodes, setNodes] = useState([
    {
      id: "A",
      label: "Ingest Data",
      resource: "CPU",
      cost: 2.0,
      maxRetries: 1,
    },
    { id: "B", label: "Process", resource: "CPU", cost: 4.0, maxRetries: 1 },
    {
      id: "C",
      label: "Train Model",
      resource: "GPU",
      cost: 60.0,
      maxRetries: 0,
    },
    { id: "D", label: "Evaluate", resource: "CPU", cost: 3.0, maxRetries: 1 },
  ]);
  const [edges, setEdges] = useState([
    { from: "A", to: "B" },
    { from: "B", to: "C" },
    { from: "C", to: "D" },
  ]);
  const [nn, setNn] = useState({
    id: "",
    label: "",
    resource: "CPU",
    cost: 5.0,
    maxRetries: 1,
    x: "",
    y: "",
    deps: "",
  });
  const [ef, setEf] = useState("");
  const [et, setEt] = useState("");
  const [err, setErr] = useState("");

  const hasCycle = (es, nodeList = nodes) => {
    const v = new Set(),
      r = new Set();
    const dfs = (id) => {
      if (r.has(id)) return true;
      if (v.has(id)) return false;
      v.add(id);
      r.add(id);
      for (const e of es.filter((e) => e.from === id)) {
        if (dfs(e.to)) return true;
      }
      r.delete(id);
      return false;
    };
    return nodeList.some((n) => dfs(n.id));
  };

  const addNode = () => {
    if (!nn.id.trim() || !nn.label.trim()) {
      setErr("ID and label required");
      return;
    }
    const cleanId = nn.id.trim().toUpperCase();
    if (nodes.find((n) => n.id === cleanId)) {
      setErr("Node ID already exists");
      return;
    }

    const parsedDeps = (nn.deps || "")
      .split(",")
      .map((d) => d.trim().toUpperCase())
      .filter(Boolean);

    if (parsedDeps.some((d) => d === cleanId)) {
      setErr("A task cannot depend on itself");
      return;
    }

    const missingDep = parsedDeps.find((d) => !nodes.some((n) => n.id === d));
    if (missingDep) {
      setErr(`Unknown dependency: ${missingDep}`);
      return;
    }

    const baseNode = {
      ...nn,
      id: cleanId,
      cost: parseFloat(nn.cost) || 1,
      maxRetries: parseInt(nn.maxRetries) || 0,
    };

    const previewLayout = autoLayout([...nodes, baseNode], edges);
    const nextNode = {
      ...baseNode,
      x:
        nn.x === "" || Number.isNaN(Number(nn.x))
          ? (previewLayout[cleanId]?.x ?? 340)
          : Number(nn.x),
      y:
        nn.y === "" || Number.isNaN(Number(nn.y))
          ? (previewLayout[cleanId]?.y ?? 300)
          : Number(nn.y),
    };

    const depEdges = parsedDeps.map((d) => ({ from: d, to: cleanId }));
    const nextEdges = [...edges, ...depEdges];

    if (hasCycle(nextEdges, [...nodes, nextNode])) {
      setErr("Dependencies create a cycle");
      return;
    }

    setNodes((p) => [...p, nextNode]);
    if (depEdges.length > 0) setEdges(nextEdges);
    setNn({
      id: "",
      label: "",
      resource: "CPU",
      cost: 5.0,
      maxRetries: 1,
      x: "",
      y: "",
      deps: "",
    });
    setErr("");
  };

  const removeNode = (id) => {
    setNodes((p) => p.filter((n) => n.id !== id));
    setEdges((p) => p.filter((e) => e.from !== id && e.to !== id));
  };

  const addEdge = () => {
    if (!ef || !et || ef === "—" || et === "—") {
      setErr("Select both nodes");
      return;
    }
    if (ef === et) {
      setErr("Cannot self-loop");
      return;
    }
    if (edges.find((e) => e.from === ef && e.to === et)) {
      setErr("Edge already exists");
      return;
    }
    const tmp = [...edges, { from: ef, to: et }];
    if (hasCycle(tmp)) {
      setErr("Creates a cycle");
      return;
    }
    setEdges(tmp);
    setErr("");
  };

  const handleSave = () => {
    if (nodes.length < 2) {
      setErr("Need at least 2 nodes");
      return;
    }
    const pos = autoLayout(nodes, edges);
    const nodesP = nodes.map((n) => {
      const hasManualPos =
        Number.isFinite(Number(n.x)) && Number.isFinite(Number(n.y));
      return {
        ...n,
        x: hasManualPos ? Number(n.x) : (pos[n.id]?.x ?? 340),
        y: hasManualPos ? Number(n.y) : (pos[n.id]?.y ?? 300),
      };
    });
    const cp = [...computeCP(nodes, edges)];
    const pipeline = {
      id: `custom_${Date.now()}`,
      name,
      category: cat,
      description: desc || `${name} — custom pipeline`,
      color: "#f0a500",
      icon: "✦",
      totalCPU: 4,
      totalGPU: 1,
      custom: true,
      nodes: nodesP,
      edges,
      criticalPath: cp,
    };
    onSave(pipeline);
  };

  const sectionHdr = (t) => (
    <div
      style={{
        fontSize: 8.5,
        color: "#4a5270",
        textTransform: "uppercase",
        letterSpacing: "0.1em",
        marginBottom: 8,
      }}
    >
      {t}
    </div>
  );

  return (
    <div
      style={{
        height: "100%",
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        background: "#080d16",
      }}
    >
      <div
        style={{
          padding: "10px 13px",
          borderBottom: "1px solid #1a2035",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
        }}
      >
        <span
          style={{
            fontSize: 11,
            fontWeight: 700,
            color: "#f0a500",
            fontFamily: "'IBM Plex Mono',monospace",
          }}
        >
          ✦ Custom Pipeline
        </span>
        <button
          onClick={onCancel}
          style={{
            background: "transparent",
            border: "1px solid #2a3650",
            color: "#6a7290",
            borderRadius: 5,
            padding: "3px 9px",
            fontSize: 9,
            cursor: "pointer",
            fontFamily: "inherit",
          }}
        >
          ✕ Cancel
        </button>
      </div>
      <div
        style={{
          flex: 1,
          overflowY: "auto",
          padding: "10px 12px",
          display: "flex",
          flexDirection: "column",
          gap: 10,
        }}
      >
        {/* Info */}
        <div
          style={{
            background: "#0d1320",
            border: "1px solid #1e2540",
            borderRadius: 7,
            padding: "9px 11px",
          }}
        >
          {sectionHdr("Pipeline Info")}
          <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
            <SI
              val={name}
              onChange={setName}
              placeholder="Pipeline name"
              style={{ width: "100%" }}
            />
            <SS
              val={cat}
              onChange={setCat}
              opts={[
                "Machine Learning",
                "Natural Language Processing",
                "Computer Vision",
                "Data Engineering",
                "Reinforcement Learning",
                "Other",
              ]}
              style={{ width: "100%" }}
            />
            <SI
              val={desc}
              onChange={setDesc}
              placeholder="Description (optional)"
              style={{ width: "100%" }}
            />
          </div>
        </div>

        {/* Nodes */}
        <div
          style={{
            background: "#0d1320",
            border: "1px solid #1e2540",
            borderRadius: 7,
            padding: "9px 11px",
          }}
        >
          {sectionHdr(`Tasks (${nodes.length})`)}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 4,
              marginBottom: 8,
            }}
          >
            {nodes.map((n) => (
              <div
                key={n.id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 5,
                  background: "#13192b",
                  border: "1px solid #1e2540",
                  borderRadius: 5,
                  padding: "5px 7px",
                }}
              >
                <div
                  style={{
                    width: 18,
                    height: 18,
                    borderRadius: 3,
                    flexShrink: 0,
                    background: RC[n.resource] + "1a",
                    border: `1px solid ${RC[n.resource]}33`,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: 8,
                    color: RC[n.resource],
                    fontFamily: "'IBM Plex Mono',monospace",
                    fontWeight: 700,
                  }}
                >
                  {n.id}
                </div>
                <span
                  style={{
                    flex: 1,
                    fontSize: 9.5,
                    color: "#c8cfe8",
                    fontFamily: "'IBM Plex Mono',monospace",
                  }}
                >
                  {n.label}
                </span>
                <span style={{ fontSize: 8.5, color: RC[n.resource] }}>
                  {n.resource}
                </span>
                <span style={{ fontSize: 8.5, color: "#f0a500" }}>
                  {n.cost}s
                </span>
                <span style={{ fontSize: 8, color: "#4a5270" }}>
                  ({Math.round(Number(n.x) || 0)},{Math.round(Number(n.y) || 0)}
                  )
                </span>
                <span
                  style={{
                    fontSize: 8,
                    color: "#5a6a8a",
                    maxWidth: 110,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  deps:{" "}
                  {edges
                    .filter((e) => e.to === n.id)
                    .map((e) => e.from)
                    .join(",") || "none"}
                </span>
                <button
                  onClick={() => removeNode(n.id)}
                  style={{
                    background: "transparent",
                    border: "none",
                    color: "#ff525055",
                    cursor: "pointer",
                    fontSize: 13,
                    lineHeight: 1,
                    padding: "0 2px",
                  }}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(96px, 1fr))",
              gap: 5,
              alignItems: "center",
            }}
          >
            <SI
              val={nn.id}
              onChange={(v) => setNn((p) => ({ ...p, id: v }))}
              placeholder="Task ID"
              style={{ width: "100%" }}
            />
            <SI
              val={nn.label}
              onChange={(v) => setNn((p) => ({ ...p, label: v }))}
              placeholder="Task name"
              style={{ width: "100%", gridColumn: "span 2" }}
            />
            <SS
              val={nn.resource}
              onChange={(v) => setNn((p) => ({ ...p, resource: v }))}
              opts={["CPU", "GPU", "MIXED"]}
              style={{ width: "100%" }}
            />
            <SI
              val={nn.cost}
              onChange={(v) => setNn((p) => ({ ...p, cost: v }))}
              placeholder="Cost"
              style={{ width: "100%" }}
            />
            <SI
              val={nn.maxRetries}
              onChange={(v) => setNn((p) => ({ ...p, maxRetries: v }))}
              placeholder="Retries"
              style={{ width: "100%" }}
            />
            <SI
              val={nn.x}
              onChange={(v) => setNn((p) => ({ ...p, x: v }))}
              placeholder="X (optional)"
              style={{ width: "100%" }}
            />
            <SI
              val={nn.y}
              onChange={(v) => setNn((p) => ({ ...p, y: v }))}
              placeholder="Y (optional)"
              style={{ width: "100%" }}
            />
            <SI
              val={nn.deps}
              onChange={(v) => setNn((p) => ({ ...p, deps: v }))}
              placeholder="Depends on (A,B)"
              style={{ width: "100%", gridColumn: "span 2" }}
            />
            <button
              onClick={addNode}
              style={{
                background: "#f0a50018",
                border: "1px solid #f0a500",
                color: "#f0a500",
                borderRadius: 5,
                padding: "5px 8px",
                fontSize: 9,
                cursor: "pointer",
                fontFamily: "inherit",
                fontWeight: 600,
                width: "100%",
              }}
            >
              + Add Task
            </button>
          </div>
          <div
            style={{
              marginTop: 6,
              fontSize: 8,
              color: "#4a5270",
              fontFamily: "'IBM Plex Mono',monospace",
              lineHeight: 1.5,
            }}
          >
            Leave X/Y empty for automatic relative placement. Use dependencies
            while adding a task to link required upstream tasks immediately.
          </div>
        </div>

        {/* Edges */}
        <div
          style={{
            background: "#0d1320",
            border: "1px solid #1e2540",
            borderRadius: 7,
            padding: "9px 11px",
          }}
        >
          {sectionHdr(`Dependencies (${edges.length})`)}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 3,
              marginBottom: 7,
            }}
          >
            {edges.map((e, i) => (
              <div
                key={i}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 5,
                  background: "#13192b",
                  borderRadius: 5,
                  padding: "4px 7px",
                }}
              >
                <span
                  style={{
                    fontSize: 10,
                    color: "#4fc3f7",
                    fontFamily: "'IBM Plex Mono',monospace",
                    fontWeight: 600,
                  }}
                >
                  {e.from}
                </span>
                <span style={{ fontSize: 9, color: "#3a4155" }}>→</span>
                <span
                  style={{
                    fontSize: 10,
                    color: "#bb86fc",
                    fontFamily: "'IBM Plex Mono',monospace",
                    fontWeight: 600,
                  }}
                >
                  {e.to}
                </span>
                <span style={{ fontSize: 8.5, color: "#4a5270", flex: 1 }}>
                  {nodes.find((n) => n.id === e.from)?.label} →{" "}
                  {nodes.find((n) => n.id === e.to)?.label}
                </span>
                <button
                  onClick={() => setEdges((p) => p.filter((_, j) => j !== i))}
                  style={{
                    background: "transparent",
                    border: "none",
                    color: "#ff525055",
                    cursor: "pointer",
                    fontSize: 13,
                    padding: "0 2px",
                  }}
                >
                  ×
                </button>
              </div>
            ))}
            {edges.length === 0 && (
              <div
                style={{
                  fontSize: 9,
                  color: "#2e3650",
                  fontFamily: "'IBM Plex Mono',monospace",
                }}
              >
                No dependencies yet
              </div>
            )}
          </div>
          <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
            <SS
              val={ef}
              onChange={setEf}
              opts={["—", ...nodes.map((n) => n.id)]}
              style={{ flex: 1 }}
            />
            <span style={{ fontSize: 9, color: "#3a4155" }}>→</span>
            <SS
              val={et}
              onChange={setEt}
              opts={["—", ...nodes.map((n) => n.id)]}
              style={{ flex: 1 }}
            />
            <button
              onClick={addEdge}
              style={{
                background: "#4fc3f718",
                border: "1px solid #4fc3f7",
                color: "#4fc3f7",
                borderRadius: 5,
                padding: "5px 8px",
                fontSize: 9,
                cursor: "pointer",
                fontFamily: "inherit",
                fontWeight: 600,
              }}
            >
              + Add
            </button>
          </div>
          {err && (
            <div
              style={{
                fontSize: 8.5,
                color: "#ff5252",
                marginTop: 5,
                fontFamily: "'IBM Plex Mono',monospace",
              }}
            >
              ⚠ {err}
            </div>
          )}
        </div>
      </div>
      <div style={{ padding: "9px 12px", borderTop: "1px solid #1a2035" }}>
        <button
          onClick={handleSave}
          style={{
            width: "100%",
            background: "linear-gradient(135deg,#f0a500,#ff7eb3)",
            border: "none",
            color: "#080d16",
            borderRadius: 7,
            padding: "9px",
            fontSize: 11,
            fontWeight: 700,
            cursor: "pointer",
            fontFamily: "inherit",
            letterSpacing: "0.04em",
          }}
        >
          Save & Load Pipeline →
        </button>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// RESOURCE MONITOR
// ─────────────────────────────────────────────────────────────────────────────
function ResourceMonitor({ nodeStates, pipeline }) {
  const cpuB = Object.values(nodeStates).filter(
    (n) => n.status === "RUNNING" && n.resource === "CPU",
  ).length;
  const gpuB = Object.values(nodeStates).filter(
    (n) => n.status === "RUNNING" && n.resource === "GPU",
  ).length;
  const TC = pipeline.totalCPU,
    TG = pipeline.totalGPU;
  return (
    <div style={{ padding: "12px 14px" }}>
      <div
        style={{
          fontSize: 8.5,
          color: "#4a5270",
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          marginBottom: 10,
        }}
      >
        Resource Pool
      </div>
      <ResourceBar label="CPU Workers" used={cpuB} total={TC} color="#4fc3f7" />
      {TG > 0 && (
        <ResourceBar
          label="GPU Workers"
          used={gpuB}
          total={TG}
          color="#bb86fc"
        />
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// GANTT CHART
// ─────────────────────────────────────────────────────────────────────────────
function GanttChart({ pipeline, nodeStates, elapsedMs, totalMs }) {
  return (
    <div style={{ padding: "12px 14px" }}>
      <div
        style={{
          fontSize: 8.5,
          color: "#4a5270",
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          marginBottom: 10,
        }}
      >
        Execution Timeline
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
        {pipeline.nodes.map((pn) => {
          const n = nodeStates[pn.id];
          if (!n) return null;
          const done = n.status === "DONE" || n.status === "SKIPPED";
          const left =
            n.startTime != null
              ? ((n.startTime / totalMs) * 100).toFixed(1)
              : null;
          const right =
            done && n.endTime != null
              ? ((n.endTime / totalMs) * 100).toFixed(1)
              : n.startTime != null
                ? ((Math.min(elapsedMs, totalMs) / totalMs) * 100).toFixed(1)
                : null;
          const bw =
            left != null && right != null
              ? Math.max(parseFloat(right) - parseFloat(left), 0.3)
              : 0;
          const col =
            n.status === "SKIPPED"
              ? "#bb86fc"
              : n.status === "RUNNING"
                ? "#4fc3f7"
                : n.status === "FAILED"
                  ? "#ff5252"
                  : done
                    ? "#69d991"
                    : "#2e3650";
          return (
            <div
              key={pn.id}
              style={{ display: "flex", alignItems: "center", gap: 5 }}
            >
              <div
                style={{
                  width: 82,
                  fontSize: 8.5,
                  color: "#6a7a9a",
                  fontFamily: "'IBM Plex Mono',monospace",
                  textAlign: "right",
                  flexShrink: 0,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {pn.label}
              </div>
              <div
                style={{
                  flex: 1,
                  height: 13,
                  background: "#13192b",
                  borderRadius: 3,
                  position: "relative",
                  overflow: "hidden",
                  border: "1px solid #1e2540",
                }}
              >
                {left != null && (
                  <div
                    style={{
                      position: "absolute",
                      left: `${left}%`,
                      width: `${bw}%`,
                      height: "100%",
                      background: col,
                      borderRadius: 2,
                      opacity: 0.85,
                      minWidth: 2,
                      boxShadow:
                        n.status === "RUNNING" ? `0 0 5px ${col}` : "none",
                      transition: "width 0.12s",
                    }}
                  />
                )}
                <div
                  style={{
                    position: "absolute",
                    left: `${Math.min((elapsedMs / totalMs) * 100, 100)}%`,
                    top: 0,
                    height: "100%",
                    width: 1,
                    background: "#ffffff12",
                  }}
                />
              </div>
              <div
                style={{
                  width: 26,
                  fontSize: 8,
                  color: done ? col : "#2e3650",
                  fontFamily: "'IBM Plex Mono',monospace",
                  flexShrink: 0,
                }}
              >
                {done
                  ? n.status === "SKIPPED"
                    ? "⚡"
                    : `${((n.endTime - n.startTime) / 1000).toFixed(1)}s`
                  : ""}
              </div>
            </div>
          );
        })}
      </div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginTop: 5,
          paddingLeft: 87,
        }}
      >
        {[0, 25, 50, 75, 100].map((p) => (
          <div
            key={p}
            style={{
              fontSize: 7,
              color: "#2e3650",
              fontFamily: "'IBM Plex Mono',monospace",
            }}
          >
            {(((p / 100) * totalMs) / 1000).toFixed(0)}s
          </div>
        ))}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// CACHE PANEL
// ─────────────────────────────────────────────────────────────────────────────
function CachePanel({ nodeStates }) {
  const entries = Object.values(nodeStates).filter(
    (n) => n.status === "DONE" || n.status === "SKIPPED",
  );
  const hits = Object.values(nodeStates).filter((n) => n.cacheHit).length;
  const misses = entries.length - hits;
  const hr = entries.length > 0 ? Math.round((hits / entries.length) * 100) : 0;
  return (
    <div style={{ padding: "12px 14px" }}>
      <div
        style={{
          fontSize: 8.5,
          color: "#4a5270",
          textTransform: "uppercase",
          letterSpacing: "0.1em",
          marginBottom: 10,
        }}
      >
        Cache Index (LRU)
      </div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "1fr 1fr 1fr",
          gap: 6,
          marginBottom: 12,
        }}
      >
        {[
          { l: "Hit Rate", v: `${hr}%`, c: "#bb86fc" },
          { l: "Hits", v: hits, c: "#69d991" },
          { l: "Misses", v: misses, c: "#f0a500" },
        ].map((s) => (
          <div
            key={s.l}
            style={{
              background: "#0d1320",
              border: "1px solid #1e2540",
              borderRadius: 6,
              padding: "8px 5px",
              textAlign: "center",
            }}
          >
            <div
              style={{
                fontSize: 16,
                fontWeight: 700,
                color: s.c,
                fontFamily: "'IBM Plex Mono',monospace",
              }}
            >
              {s.v}
            </div>
            <div
              style={{
                fontSize: 7.5,
                color: "#4a5270",
                marginTop: 2,
                fontFamily: "'IBM Plex Mono',monospace",
                textTransform: "uppercase",
              }}
            >
              {s.l}
            </div>
          </div>
        ))}
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
        {entries.map((n) => (
          <div
            key={n.id}
            style={{
              background: "#0d1320",
              border: `1px solid ${n.cacheHit ? "#bb86fc2a" : "#1e2540"}`,
              borderRadius: 6,
              padding: "6px 9px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
            }}
          >
            <div>
              <div
                style={{
                  fontSize: 9.5,
                  fontWeight: 600,
                  color: n.cacheHit ? "#bb86fc" : "#8892aa",
                  fontFamily: "'IBM Plex Mono',monospace",
                }}
              >
                {n.label}
              </div>
              <div
                style={{
                  fontSize: 8,
                  color: "#4a5270",
                  fontFamily: "'IBM Plex Mono',monospace",
                  marginTop: 1,
                }}
              >
                {n.result
                  ? n.result.length > 32
                    ? n.result.slice(0, 32) + "…"
                    : n.result
                  : "—"}
              </div>
            </div>
            <div
              style={{
                fontSize: 8,
                padding: "2px 6px",
                borderRadius: 7,
                background: n.cacheHit ? "#bb86fc15" : "#69d99115",
                color: n.cacheHit ? "#bb86fc" : "#69d991",
                fontFamily: "'IBM Plex Mono',monospace",
                fontWeight: 600,
              }}
            >
              {n.cacheHit ? "⚡ HIT" : "✓ MISS"}
            </div>
          </div>
        ))}
        {entries.length === 0 && (
          <div
            style={{
              color: "#2e3650",
              fontSize: 10,
              fontFamily: "'IBM Plex Mono',monospace",
              padding: "6px 0",
            }}
          >
            No cached results yet
          </div>
        )}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// NODE DETAIL
// ─────────────────────────────────────────────────────────────────────────────
function NodeDetail({ nodeId, nodeStates, pipeline }) {
  const cp = useMemo(
    () => computeCP(pipeline.nodes, pipeline.edges),
    [pipeline],
  );

  if (!nodeId)
    return (
      <div
        style={{
          padding: "14px",
          color: "#2e3650",
          fontSize: 9.5,
          fontFamily: "'IBM Plex Mono',monospace",
        }}
      >
        Click a node to inspect
      </div>
    );
  const n = nodeStates[nodeId],
    pn = pipeline.nodes.find((p) => p.id === nodeId);
  if (!n || !pn) return null;
  const meta = STATUS_META[n.status] || STATUS_META.PENDING;
  return (
    <div style={{ padding: "12px 14px" }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 7,
          marginBottom: 12,
        }}
      >
        <div
          style={{
            width: 7,
            height: 7,
            borderRadius: "50%",
            background: meta.color,
            boxShadow: `0 0 7px ${meta.color}`,
          }}
        />
        <div
          style={{
            fontSize: 12,
            fontWeight: 700,
            color: "#e8edf8",
            fontFamily: "'IBM Plex Mono',monospace",
          }}
        >
          {pn.label}
        </div>
      </div>
      <NodeFact l="Status" v={meta.label} c={meta.color} />
      <NodeFact l="Resource" v={pn.resource} c={RC[pn.resource]} />
      <NodeFact l="Cost est." v={`${pn.cost}s`} />
      <NodeFact l="Max retries" v={pn.maxRetries} />
      <NodeFact
        l="Critical path"
        v={cp.has(nodeId) ? "YES" : "no"}
        c={cp.has(nodeId) ? "#f0a500" : "#3a4155"}
      />
      <NodeFact
        l="Cache"
        v={n.cacheHit ? "⚡ hit" : n.status === "DONE" ? "stored" : "—"}
        c={n.cacheHit ? "#bb86fc" : undefined}
      />
      {n.result && (
        <NodeFact
          l="Output"
          v={n.result.length > 26 ? n.result.slice(0, 26) + "…" : n.result}
          c="#69d991"
        />
      )}
      {n.error && (
        <div
          style={{
            marginTop: 8,
            padding: 6,
            background: "#ff525215",
            border: "1px solid #ff525230",
            borderRadius: 4,
          }}
        >
          <div
            style={{
              fontSize: 7,
              color: "#ff5252",
              fontWeight: 700,
              textTransform: "uppercase",
            }}
          >
            Error Logs
          </div>
          <div
            style={{
              fontSize: 8,
              color: "#ffa2a2",
              fontFamily: "monospace",
              overflowX: "auto",
              whiteSpace: "pre-wrap",
              marginTop: 2,
            }}
          >
            {n.error}
          </div>
        </div>
      )}
      {n.startTime != null && (
        <NodeFact l="Started" v={`+${(n.startTime / 1000).toFixed(2)}s`} />
      )}
      {n.endTime != null && (
        <NodeFact
          l="Duration"
          v={`${((n.endTime - n.startTime) / 1000).toFixed(2)}s`}
        />
      )}
      <div style={{ marginTop: 10 }}>
        <div
          style={{
            fontSize: 7.5,
            color: "#4a5270",
            marginBottom: 5,
            textTransform: "uppercase",
            letterSpacing: "0.08em",
          }}
        >
          Upstream deps
        </div>
        {pipeline.edges
          .filter((e) => e.to === nodeId)
          .map((e) => {
            const up = nodeStates[e.from],
              s = STATUS_META[up?.status] || STATUS_META.PENDING;
            return (
              <div
                key={e.from}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 4,
                  fontSize: 9,
                  color: "#8892aa",
                  marginBottom: 3,
                  fontFamily: "'IBM Plex Mono',monospace",
                }}
              >
                <div
                  style={{
                    width: 4,
                    height: 4,
                    borderRadius: "50%",
                    background: s.color,
                    flexShrink: 0,
                  }}
                />
                {pipeline.nodes.find((p) => p.id === e.from)?.label}
                <span style={{ color: s.color, fontSize: 8 }}>({s.label})</span>
              </div>
            );
          })}
        {pipeline.edges.filter((e) => e.to === nodeId).length === 0 && (
          <div
            style={{
              fontSize: 9,
              color: "#3a4155",
              fontFamily: "'IBM Plex Mono',monospace",
            }}
          >
            None (entry node)
          </div>
        )}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// LOG PANEL
// ─────────────────────────────────────────────────────────────────────────────
function LogPanel({ logs }) {
  const ref = useRef(null);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [logs]);
  const lc = {
    INFO: "#4fc3f7",
    DONE: "#69d991",
    CACHE: "#bb86fc",
    WARN: "#ff5252",
    SCHED: "#f0a500",
  };
  return (
    <div
      ref={ref}
      style={{
        height: 175,
        overflowY: "auto",
        padding: "7px 13px",
        fontFamily: "'JetBrains Mono',monospace",
        fontSize: 10,
        lineHeight: 1.7,
        scrollbarWidth: "thin",
        scrollbarColor: "#2e3650 #0d1117",
      }}
    >
      {logs.length === 0 ? (
        <div style={{ color: "#2e3650", paddingTop: 4 }}>
          Awaiting pipeline start…
        </div>
      ) : (
        logs.map((log, i) => (
          <div
            key={i}
            style={{ display: "flex", gap: 8, alignItems: "baseline" }}
          >
            <span style={{ color: "#3a4155", flexShrink: 0, fontSize: 8 }}>
              {log.time}
            </span>
            <span
              style={{
                color: lc[log.level] || "#6a7a9a",
                minWidth: 42,
                flexShrink: 0,
                fontWeight: 700,
                fontSize: 8,
              }}
            >
              [{log.level}]
            </span>
            <span style={{ color: "#8892aa" }}>{log.msg}</span>
          </div>
        ))
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// STATS BAR
// ─────────────────────────────────────────────────────────────────────────────
function StatsBar({ nodeStates, elapsedMs, runIndex, pipeline }) {
  const counts = Object.values(nodeStates).reduce((a, n) => {
    a[n.status] = (a[n.status] || 0) + 1;
    return a;
  }, {});
  const total = pipeline.nodes.length;
  const done = (counts.DONE || 0) + (counts.SKIPPED || 0);
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 14,
        padding: "0 22px",
        height: "100%",
        flexWrap: "wrap",
      }}
    >
      {[
        { k: "DONE", c: "#69d991", l: "Done" },
        { k: "SKIPPED", c: "#bb86fc", l: "Cached" },
        { k: "RUNNING", c: "#4fc3f7", l: "Running" },
        { k: "READY", c: "#f0a500", l: "Ready" },
        { k: "PENDING", c: "#3a4155", l: "Pending" },
      ].map((s) => (
        <div key={s.k} style={{ textAlign: "center" }}>
          <div
            style={{
              fontSize: 15,
              fontWeight: 700,
              color: s.c,
              fontFamily: "'IBM Plex Mono',monospace",
              lineHeight: 1,
            }}
          >
            {counts[s.k] || 0}
          </div>
          <div
            style={{
              fontSize: 8,
              color: "#4a5270",
              fontFamily: "'IBM Plex Mono',monospace",
              textTransform: "uppercase",
              letterSpacing: "0.06em",
            }}
          >
            {s.l}
          </div>
        </div>
      ))}
      <div style={{ width: 1, height: 22, background: "#1e2540" }} />
      <div style={{ textAlign: "center" }}>
        <div
          style={{
            fontSize: 15,
            fontWeight: 700,
            color: "#e8edf8",
            fontFamily: "'IBM Plex Mono',monospace",
            lineHeight: 1,
          }}
        >
          {(elapsedMs / 1000).toFixed(1)}s
        </div>
        <div
          style={{
            fontSize: 8,
            color: "#4a5270",
            fontFamily: "'IBM Plex Mono',monospace",
            textTransform: "uppercase",
          }}
        >
          Elapsed
        </div>
      </div>
      <div style={{ textAlign: "center" }}>
        <div
          style={{
            fontSize: 15,
            fontWeight: 700,
            color: "#69d991",
            fontFamily: "'IBM Plex Mono',monospace",
            lineHeight: 1,
          }}
        >
          {total > 0 ? `${Math.round((done / total) * 100)}%` : "0%"}
        </div>
        <div
          style={{
            fontSize: 8,
            color: "#4a5270",
            fontFamily: "'IBM Plex Mono',monospace",
            textTransform: "uppercase",
          }}
        >
          Progress
        </div>
      </div>
      {runIndex > 0 && (
        <div
          style={{
            fontSize: 8.5,
            padding: "3px 8px",
            borderRadius: 8,
            background: "#bb86fc15",
            border: "1px solid #bb86fc2a",
            color: "#bb86fc",
            fontFamily: "'IBM Plex Mono',monospace",
            fontWeight: 600,
          }}
        >
          Run #{runIndex} · Cache Warm
        </div>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN APP
// ─────────────────────────────────────────────────────────────────────────────
export default function App() {
  const [allPipelines, setAllPipelines] = useState(() => {
    const saved = localStorage.getItem("custom_pipelines");
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        return [...PIPELINE_REGISTRY, ...parsed];
      } catch (e) {
        console.error(e);
      }
    }
    return PIPELINE_REGISTRY;
  });

  const [active, setActive] = useState(PIPELINE_REGISTRY[0]);
  const [positions, setPositions] = useState(() => {
    const p = {};
    PIPELINE_REGISTRY[0].nodes.forEach((n) => {
      p[n.id] = { x: n.x, y: n.y };
    });
    return p;
  });

  const [status, setStatus] = useState({
    isRunning: false,
    nodes: {},
    metrics: {},
    logs: [],
    start_time: null,
    active_pipeline: null,
  });

  const [isRunning, setIsRunning] = useState(false);
  const [isDone, setIsDone] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [selNode, setSelNode] = useState(null);
  const [panel, setPanel] = useState("timeline");
  const [sideMode, setSideMode] = useState("registry");
  const [runIdx, setRunIdx] = useState(0);
  const [animTick, setAnimTick] = useState(0);

  const timers = useRef([]);
  const raf = useRef(null);
  const startT = useRef(null);
  const elapsedRef = useRef(0);

  // Sync active pipeline nodes to state if not running
  const nodeStates = useMemo(() => {
    if (
      !status.nodes ||
      Object.keys(status.nodes).length === 0 ||
      status.active_pipeline !== active.id
    ) {
      return initNodes(active);
    }

    const states = {};
    Object.entries(status.nodes).forEach(([id, node]) => {
      const statusStr = (node.status || "PENDING").toUpperCase();
      const startTime =
        node.started_at && status.start_time
          ? (node.started_at - status.start_time) * 1000
          : null;
      const endTime =
        node.finished_at && status.start_time
          ? (node.finished_at - status.start_time) * 1000
          : null;

      let progress = 0;
      if (statusStr === "DONE" || statusStr === "SKIPPED") {
        progress = 100;
      } else if (statusStr === "RUNNING" && startTime != null) {
        const duration = (node.cost_estimate || 2.0) * 1000;
        progress = Math.min(
          ((elapsed - startTime) / (duration * 0.95)) * 100,
          95,
        );
      }

      const origNode = active.nodes.find((pn) => pn.id === id);
      const label = origNode
        ? origNode.label
        : id.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

      states[id] = {
        id,
        label,
        status: statusStr,
        startTime,
        endTime,
        progress,
        result:
          node.result ||
          (node.error
            ? null
            : statusStr === "DONE"
              ? "/output/" + id + "_result.out"
              : null),
        cacheHit: statusStr === "SKIPPED",
        retries: node.retry_count || 0,
        resource: (node.resource || "CPU").toUpperCase(),
        error: node.error,
      };
    });

    active.nodes.forEach((pn) => {
      if (!states[pn.id]) {
        const hasUpstream = active.edges.some((e) => e.to === pn.id);
        states[pn.id] = {
          id: pn.id,
          label: pn.label,
          status: hasUpstream ? "PENDING" : "READY",
          startTime: null,
          endTime: null,
          progress: 0,
          result: null,
          cacheHit: false,
          retries: 0,
          resource: pn.resource,
          error: null,
        };
      }
    });

    return states;
  }, [
    status.nodes,
    status.start_time,
    elapsed,
    active,
    status.active_pipeline,
  ]);

  // Format backend logs for relative time
  const normalizedLogs = useMemo(() => {
    if (!status.logs) return [];
    return status.logs.map((log) => {
      const relTime = status.start_time ? log.time - status.start_time : 0;
      const timeStr = relTime >= 0 ? `${relTime.toFixed(2)}s` : "0.00s";
      return {
        time: timeStr,
        level: log.level || "INFO",
        msg: log.msg,
      };
    });
  }, [status.logs, status.start_time]);

  // Gantt Chart bounds
  const totalMs = useMemo(() => {
    const cpSet = computeCP(active.nodes, active.edges);
    const cpCost = active.nodes
      .filter((n) => cpSet.has(n.id))
      .reduce((sum, n) => sum + (n.cost || 1.0), 0);
    const baseEst = cpCost * 1000;
    return Math.max(baseEst, elapsed + 1000);
  }, [active, elapsed]);

  const loadPipeline = useCallback((pipeline) => {
    timers.current.forEach(clearTimeout);
    cancelAnimationFrame(raf.current);
    setActive(pipeline);
    const pos = {};
    if (pipeline.nodes[0]?.x != null) {
      pipeline.nodes.forEach((n) => {
        pos[n.id] = { x: n.x, y: n.y };
      });
    } else {
      const auto = autoLayout(pipeline.nodes, pipeline.edges);
      pipeline.nodes.forEach((n) => {
        pos[n.id] = auto[n.id] || { x: 340, y: 300 };
      });
    }
    setPositions(pos);
    setElapsed(0);
    setSelNode(null);
    setRunIdx(0);
    setIsRunning(false);
    setIsDone(false);
    setStatus({
      isRunning: false,
      nodes: {},
      metrics: {},
      logs: [],
      start_time: null,
      active_pipeline: null,
    });
    startT.current = null;
  }, []);

  const reset = useCallback(async () => {
    timers.current.forEach(clearTimeout);
    cancelAnimationFrame(raf.current);
    try {
      await api.reset();
    } catch (e) {
      console.error(e);
    }
    setStatus({
      isRunning: false,
      nodes: {},
      metrics: {},
      logs: [],
      start_time: null,
      active_pipeline: null,
    });
    setElapsed(0);
    setRunIdx(0);
    setIsRunning(false);
    setIsDone(false);
    setSelNode(null);
    startT.current = null;
  }, []);

  const run = useCallback(async () => {
    timers.current.forEach(clearTimeout);
    cancelAnimationFrame(raf.current);

    setElapsed(0);
    setIsRunning(true);
    setIsDone(false);

    const payload = {
      pipeline: active.id,
      cpus: active.totalCPU || 4,
      gpus: active.totalGPU || 0,
      parallelism: 100,
    };

    if (active.custom) {
      payload.custom_dag = {
        nodes: active.nodes.map((n) => ({
          id: n.id,
          resource: n.resource,
          cost: n.cost,
          maxRetries: n.maxRetries,
        })),
        edges: active.edges,
      };
    }

    try {
      await api.run(payload);
      setRunIdx((prev) => prev + 1);
      startT.current = performance.now();
    } catch (e) {
      console.error("Failed to run pipeline", e);
      setIsRunning(false);
    }
  }, [active]);

  // Polling loop
  useEffect(() => {
    if (!isRunning) return;

    const poll = async () => {
      try {
        const data = await api.getStatus();
        setStatus(data);

        if (!data.isRunning) {
          setIsRunning(false);
          setIsDone(true);
          if (data.metrics?.pipeline?.elapsed_s) {
            setElapsed(data.metrics.pipeline.elapsed_s * 1000);
          }
        }
      } catch (e) {
        console.error("Polling status failed", e);
      }
    };

    poll();
    const iv = setInterval(poll, 250);
    return () => clearInterval(iv);
  }, [isRunning]);

  // Smooth clock tick
  useEffect(() => {
    elapsedRef.current = elapsed;
  }, [elapsed]);

  useEffect(() => {
    if (!isRunning) return;
    const sT = performance.now() - elapsedRef.current;
    const tick = () => {
      setElapsed(performance.now() - sT);
      raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf.current);
  }, [isRunning]);

  // Ticker for node progress glow
  useEffect(() => {
    const iv = setInterval(() => setAnimTick((t) => t + 1), 50);
    return () => clearInterval(iv);
  }, []);

  // Initial backend check (hooks back to running process on page reload)
  useEffect(() => {
    const checkInitial = async () => {
      try {
        const data = await api.getStatus();
        if (data.isRunning && data.active_pipeline) {
          const matching = allPipelines.find(
            (x) => x.id === data.active_pipeline,
          );
          if (matching) {
            setActive(matching);
            const pos = {};
            matching.nodes.forEach((n) => {
              pos[n.id] = { x: n.x, y: n.y };
            });
            setPositions(pos);
          }
          setStatus(data);
          setIsRunning(true);
          if (data.start_time) {
            setElapsed(
              Math.max(0, (Date.now() / 1000 - data.start_time) * 1000),
            );
          }
        }
      } catch (e) {
        console.error("Initial server check failed", e);
      }
    };
    checkInitial();
  }, [allPipelines]);

  const saveCustom = useCallback(
    (p) => {
      const customOnly = allPipelines.filter((x) => x.custom);
      const updatedCustom = customOnly.find((x) => x.id === p.id)
        ? customOnly.map((x) => (x.id === p.id ? p : x))
        : [...customOnly, p];

      localStorage.setItem("custom_pipelines", JSON.stringify(updatedCustom));
      setAllPipelines([...PIPELINE_REGISTRY, ...updatedCustom]);
      setSideMode("registry");
      loadPipeline(p);
    },
    [allPipelines, loadPipeline],
  );

  const TABS = [
    { id: "timeline", label: "Timeline" },
    { id: "cache", label: "Cache" },
    { id: "node", label: "Node" },
  ];

  return (
    <div className="dashboard-root">
      {/* HEADER */}
      <div className="dashboard-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div
            style={{
              width: 26,
              height: 26,
              borderRadius: 6,
              background: "linear-gradient(135deg,#4fc3f7,#bb86fc)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 13,
              fontWeight: 700,
              color: "#080d16",
            }}
          >
            ◈
          </div>
          <div>
            <div
              style={{
                fontSize: 12,
                fontWeight: 700,
                color: "#e8edf8",
                letterSpacing: "0.04em",
              }}
            >
              DAG Scheduler
            </div>
            <div
              style={{
                fontSize: 8,
                color: "#4a5270",
                letterSpacing: "0.08em",
                textTransform: "uppercase",
              }}
            >
              ML Workflow Visualiser
            </div>
          </div>
          <div
            style={{
              width: 1,
              height: 22,
              background: "#1a2035",
              margin: "0 4px",
            }}
          />
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 5,
              background: active.color + "0f",
              border: `1px solid ${active.color}2a`,
              borderRadius: 6,
              padding: "3px 8px",
            }}
          >
            <span style={{ fontSize: 10, color: active.color }}>
              {active.icon}
            </span>
            <span
              style={{ fontSize: 9.5, color: active.color, fontWeight: 600 }}
            >
              {active.name}
            </span>
            {active.custom && (
              <span style={{ fontSize: 8, color: active.color, opacity: 0.7 }}>
                (custom)
              </span>
            )}
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <div
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: isRunning
                  ? "#4fc3f7"
                  : isDone
                    ? "#69d991"
                    : "#3a4155",
                animation: isRunning ? "pulse 1.2s infinite" : "none",
                boxShadow: isRunning
                  ? "0 0 6px #4fc3f7"
                  : isDone
                    ? "0 0 6px #69d991"
                    : "none",
              }}
            />
            <span
              style={{
                fontSize: 9.5,
                color: isRunning ? "#4fc3f7" : isDone ? "#69d991" : "#4a5270",
              }}
            >
              {isRunning ? "Running" : isDone ? "Complete" : "Idle"}
            </span>
          </div>
          {(isRunning || isDone) && (
            <button
              onClick={reset}
              style={{
                background: "transparent",
                border: "1px solid #2a3650",
                color: "#6a7290",
                borderRadius: 5,
                padding: "4px 10px",
                fontSize: 9,
                cursor: "pointer",
                fontFamily: "inherit",
              }}
            >
              Reset
            </button>
          )}
          <button
            onClick={run}
            disabled={isRunning}
            className="rb"
            style={{
              background: isRunning
                ? "linear-gradient(135deg,#4fc3f722,#bb86fc22)"
                : "linear-gradient(135deg,#4fc3f7,#bb86fc)",
              border: "none",
              color: isRunning ? "#6a7a9a" : "#080d16",
              borderRadius: 7,
              padding: "7px 17px",
              fontSize: 10,
              fontWeight: 700,
              cursor: isRunning ? "not-allowed" : "pointer",
              fontFamily: "inherit",
              transition: "all 0.2s",
              letterSpacing: "0.04em",
            }}
          >
            {isRunning
              ? "▶ Running…"
              : isDone && runIdx > 0
                ? "▶ Run Again (Cached)"
                : "▶ Run Pipeline"}
          </button>
        </div>
      </div>

      {/* STATS */}
      <div className="dashboard-statsbar">
        <StatsBar
          nodeStates={nodeStates}
          elapsedMs={elapsed}
          runIndex={runIdx > 0 ? runIdx : 0}
          pipeline={active}
        />
      </div>

      {/* 3-COL LAYOUT */}
      <div className="dashboard-grid">
        {/* LEFT */}
        <div className="panel-left">
          <div
            style={{
              display: "flex",
              borderBottom: "1px solid #1a2035",
              flexShrink: 0,
            }}
          >
            {[
              { id: "registry", label: "Pipelines" },
              { id: "builder", label: "+ Custom" },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setSideMode(m.id)}
                style={{
                  flex: 1,
                  padding: "8px 2px",
                  background: "transparent",
                  border: "none",
                  borderBottom: `2px solid ${sideMode === m.id ? "#4fc3f7" : "transparent"}`,
                  color: sideMode === m.id ? "#4fc3f7" : "#4a5270",
                  fontSize: 9,
                  cursor: "pointer",
                  fontFamily: "inherit",
                  textTransform: "uppercase",
                  letterSpacing: "0.06em",
                  fontWeight: sideMode === m.id ? 700 : 400,
                }}
              >
                {m.label}
              </button>
            ))}
          </div>
          <div style={{ flex: 1, overflow: "hidden" }}>
            {sideMode === "registry" ? (
              <PipelineRegistry
                registeredPipelines={allPipelines}
                onSelect={(p) => {
                  loadPipeline(p);
                }}
                activePipelineId={active.id}
              />
            ) : (
              <PipelineBuilder
                onSave={saveCustom}
                onCancel={() => setSideMode("registry")}
              />
            )}
          </div>
        </div>

        {/* CENTRE */}
        <div className="panel-centre">
          <div className="panel-centre-dag">
            <div
              style={{
                padding: "6px 12px",
                position: "absolute",
                top: 0,
                left: 0,
                right: 0,
                zIndex: 2,
                background: "linear-gradient(#0d1117e0,transparent)",
                pointerEvents: "none",
              }}
            >
              <span
                style={{
                  fontSize: 8,
                  color: "#3a4155",
                  textTransform: "uppercase",
                  letterSpacing: "0.1em",
                }}
              >
                {active.name} · {active.nodes.length} tasks ·{" "}
                {active.edges.length} edges
              </span>
            </div>
            <div className="panel-centre-dag-inner">
              <DAGGraph
                pipeline={active}
                nodeStates={nodeStates}
                selectedNode={selNode}
                onSelect={(id) => {
                  setSelNode(id);
                  setPanel("node");
                }}
                animTick={animTick}
                positions={positions}
              />
            </div>
          </div>
          <div className="panel-centre-log">
            <div
              style={{
                padding: "5px 13px",
                borderBottom: "1px solid #1a2035",
                display: "flex",
                alignItems: "center",
                gap: 6,
              }}
            >
              <div
                style={{
                  width: 5,
                  height: 5,
                  borderRadius: "50%",
                  background: isRunning ? "#4fc3f7" : "#3a4155",
                  animation: isRunning ? "pulse 1s infinite" : "none",
                }}
              />
              <span
                style={{
                  fontSize: 8,
                  color: "#4a5270",
                  textTransform: "uppercase",
                  letterSpacing: "0.1em",
                }}
              >
                Execution Log
              </span>
              <span
                style={{ fontSize: 8, color: "#3a4155", marginLeft: "auto" }}
              >
                {normalizedLogs.length} events
              </span>
            </div>
            <LogPanel logs={normalizedLogs} />
          </div>
        </div>

        {/* RIGHT */}
        <div className="panel-right">
          <div style={{ borderBottom: "1px solid #1a2035", flexShrink: 0 }}>
            <ResourceMonitor nodeStates={nodeStates} pipeline={active} />
          </div>
          <div
            style={{
              display: "flex",
              borderBottom: "1px solid #1a2035",
              flexShrink: 0,
            }}
          >
            {TABS.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setPanel(tab.id)}
                style={{
                  flex: 1,
                  padding: "7px 2px",
                  background: "transparent",
                  border: "none",
                  borderBottom: `2px solid ${panel === tab.id ? "#4fc3f7" : "transparent"}`,
                  color: panel === tab.id ? "#4fc3f7" : "#4a5270",
                  fontSize: 8.5,
                  cursor: "pointer",
                  fontFamily: "inherit",
                  textTransform: "uppercase",
                  letterSpacing: "0.06em",
                  fontWeight: panel === tab.id ? 700 : 400,
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <div style={{ flex: 1, overflowY: "auto" }}>
            {panel === "timeline" && (
              <GanttChart
                pipeline={active}
                nodeStates={nodeStates}
                elapsedMs={elapsed}
                totalMs={totalMs}
              />
            )}
            {panel === "cache" && <CachePanel nodeStates={nodeStates} />}
            {panel === "node" && (
              <NodeDetail
                nodeId={selNode}
                nodeStates={nodeStates}
                pipeline={active}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
