const entityColors = {
  process: "#247c73",
  file: "#376ca8",
  network: "#b8792b",
  unknown: "#71808b",
};

const entityLanes = {
  process: 72,
  file: 176,
  network: 280,
  unknown: 374,
};

function canonicalType(value) {
  const type = String(value ?? "").toLowerCase();
  if (type === "process" || type === "subject") return "process";
  if (type === "file" || type === "fileobject") return "file";
  if (type === "network" || type === "socket" || type === "netflow") return "network";
  return "unknown";
}

function shortId(value) {
  if (!value || value === "UNKNOWN") return "UNKNOWN";
  return value.length < 16 ? value : `${value.slice(0, 4)}…${value.slice(-3)}`;
}

function eventTime(event) {
  const timestamp = Number(event.estimated_timestamp ?? event.timestamp);
  return Number.isFinite(timestamp) ? timestamp : null;
}

function timeLabel(timestamp) {
  return new Date(timestamp * 1000).toISOString().replace("T", " ").slice(0, 16);
}

export function ReconstructionTimeline({ events }) {
  const rows = (events ?? [])
    .map((event, index) => ({ event, index, timestamp: eventTime(event) }))
    .filter((row) => row.timestamp !== null);
  if (rows.length === 0) {
    return <section className="visualization-card"><p className="empty-events">No timestamped events to plot.</p></section>;
  }

  const times = rows.map((row) => row.timestamp);
  const minTime = Math.min(...times);
  const maxTime = Math.max(...times);
  const range = maxTime - minTime || 1;
  const observedCount = rows.filter((row) => row.event.status !== "inferred").length;
  const inferredCount = rows.length - observedCount;
  const xForTime = (timestamp) => 38 + ((timestamp - minTime) / range) * 924;

  return (
    <section className="visualization-card">
      <div className="visualization-heading">
        <div><h3>Event timeline</h3><p>Supplied record timestamps and model-inferred candidates</p></div>
        <span className="count-pill">{rows.length} events</span>
      </div>
      <div className="timeline-legend">
        <span><i className="legend-dot observed-dot" /> Observed ({observedCount})</span>
        <span><i className="legend-dot inferred-dot" /> Inferred ({inferredCount})</span>
      </div>
      <svg className="timeline-svg" viewBox="0 0 1000 132" role="img" aria-label="Timeline of supplied and model-inferred events">
        <line x1="38" y1="39" x2="962" y2="39" className="timeline-track" />
        <line x1="38" y1="76" x2="962" y2="76" className="timeline-track inferred-track" />
        <text x="0" y="42" className="timeline-row-label">OBS</text>
        <text x="0" y="79" className="timeline-row-label">INF</text>
        {rows.map(({ event, index, timestamp }) => {
          const inferred = event.status === "inferred";
          const jitter = ((index % 5) - 2) * 1.1;
          return (
            <circle
              key={`${event.event_id ?? "event"}-${index}`}
              cx={xForTime(timestamp)}
              cy={(inferred ? 76 : 39) + jitter}
              r={rows.length > 200 ? 2.1 : 3.2}
              className={inferred ? "timeline-inferred" : "timeline-observed"}
            >
              <title>{`${inferred ? "Inferred" : "Observed"} · ${event.event_type ?? "UNKNOWN"} · ${timeLabel(timestamp)} UTC · ${event.source_type ?? "unknown"} ${shortId(event.source_id)} → ${event.destination_type ?? "unknown"} ${shortId(event.destination_id)}`}</title>
            </circle>
          );
        })}
        <text x="38" y="119" className="timeline-axis-label">{timeLabel(minTime)} UTC</text>
        <text x="962" y="119" textAnchor="end" className="timeline-axis-label">{timeLabel(maxTime)} UTC</text>
      </svg>
    </section>
  );
}

function buildGraph(events) {
  const nodes = new Map();
  const edges = new Map();

  (events ?? []).forEach((event, index) => {
    const endpoints = ["source", "destination"].map((side) => {
      const type = canonicalType(event[`${side}_type`]);
      const rawId = String(event[`${side}_id`] ?? "").trim();
      const id = rawId && rawId !== "UNKNOWN" ? rawId : `UNKNOWN-${event.event_id ?? index}-${side}`;
      const key = `${type}:${id}`;
      const node = nodes.get(key) ?? { key, id: rawId || "UNKNOWN", type, degree: 0 };
      node.degree += 1;
      nodes.set(key, node);
      return node;
    });
    const [source, destination] = endpoints;
    const eventType = String(event.event_type ?? "UNKNOWN").toUpperCase();
    const edgeKey = JSON.stringify([source.key, destination.key, eventType]);
    const edge = edges.get(edgeKey) ?? { key: edgeKey, source: source.key, destination: destination.key, eventType, count: 0, inferred: false };
    edge.count += 1;
    edge.inferred ||= event.status === "inferred";
    edges.set(edgeKey, edge);
  });

  const allNodes = [...nodes.values()].sort((left, right) => right.degree - left.degree || left.key.localeCompare(right.key));
  const visibleNodes = allNodes.slice(0, 20);
  const positions = new Map();
  for (const type of Object.keys(entityLanes)) {
    const laneNodes = visibleNodes.filter((node) => node.type === type);
    laneNodes.forEach((node, index) => {
      positions.set(node.key, {
        ...node,
        x: 110 + ((index + 1) * 820) / (laneNodes.length + 1),
        y: entityLanes[type],
      });
    });
  }
  const visibleEdges = [...edges.values()]
    .filter((edge) => positions.has(edge.source) && positions.has(edge.destination));
  return {
    nodes: [...positions.values()],
    edges: visibleEdges,
    totalNodes: nodes.size,
    totalEdges: edges.size,
  };
}

export function ProvenanceGraph({ events }) {
  const graph = buildGraph(events);
  if (graph.totalEdges === 0) {
    return <section className="visualization-card"><p className="empty-events">No event relationships to draw.</p></section>;
  }

  return (
    <section className="visualization-card">
      <div className="visualization-heading">
        <div><h3>Provenance relationship map</h3><p>Directed entity relationships from supplied and candidate events</p></div>
        <span className="count-pill">{graph.nodes.length} / {graph.totalNodes} entities</span>
      </div>
      <div className="graph-legend">
        {Object.entries(entityColors).map(([type, color]) => (
          <span key={type}><i style={{ backgroundColor: color }} />{type}</span>
        ))}
        <span><i className="legend-edge" />observed edge</span>
        <span><i className="legend-edge inferred-edge" />inferred edge</span>
      </div>
      <svg className="provenance-svg" viewBox="0 0 1000 430" role="img" aria-label="Directed provenance relationships from supplied and model-inferred events">
        <defs>
          <marker id="provenance-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#80909b" />
          </marker>
        </defs>
        {Object.entries(entityLanes).map(([type, y]) => (
          <g key={type}>
            <text x="8" y={y + 4} className="graph-lane-label">{type.toUpperCase()}</text>
            <line x1="94" y1={y} x2="970" y2={y} className="graph-lane" />
          </g>
        ))}
        {graph.edges.map((edge) => {
          const source = graph.nodes.find((node) => node.key === edge.source);
          const destination = graph.nodes.find((node) => node.key === edge.destination);
          if (!source || !destination) return null;
          return (
            <line
              key={edge.key}
              x1={source.x}
              y1={source.y}
              x2={destination.x}
              y2={destination.y}
              className={edge.inferred ? "graph-edge inferred-graph-edge" : "graph-edge"}
              strokeWidth={0.8 + Math.min(2, Math.log2(edge.count + 1))}
              markerEnd="url(#provenance-arrow)"
            >
              <title>{`${edge.eventType} · ${edge.count} event${edge.count === 1 ? "" : "s"} · ${source.type} ${source.id} → ${destination.type} ${destination.id}`}</title>
            </line>
          );
        })}
        {graph.nodes.map((node) => (
          <g key={node.key}>
            <circle cx={node.x} cy={node.y} r={5 + Math.min(3, Math.log2(node.degree))} fill={entityColors[node.type]} className="graph-node" />
            <text x={node.x} y={node.y + 18} textAnchor="middle" className="graph-node-label">{shortId(node.id)}</text>
            <title>{`${node.type} ${node.id} · ${node.degree} event endpoint${node.degree === 1 ? "" : "s"}`}</title>
          </g>
        ))}
      </svg>
      <p className="graph-caption">
        Showing {graph.nodes.length} most-connected entities and {graph.edges.length} relationships from {events.length} reconstructed events.
        {graph.totalNodes > graph.nodes.length ? " Remaining entities are omitted from this compact view." : ""}
      </p>
    </section>
  );
}
