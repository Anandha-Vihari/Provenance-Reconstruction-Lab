import { useEffect, useState } from "react";
import { ProvenanceGraph, ReconstructionTimeline } from "./Visualizations";

const algorithms = [
  ["combined", "Combined reconstruction"],
  ["markov", "Markov transition model"],
  ["gru", "GRU-assisted event-type reranking"],
  ["neural", "V4 experimental model"],
  ["hybrid", "Statistical + temporal-graph hybrid"],
  ["alignment", "Needleman–Wunsch alignment"],
  ["graph", "Temporal graph ranking"],
];

const algorithmNames = Object.fromEntries(algorithms);

function formatTime(seconds) {
  if (seconds == null) return "—";
  return `${seconds.toFixed(3)} s`;
}

function formatMemory(bytes) {
  if (bytes == null) return "—";
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatModelLabel(model) {
  if (!model) return "";
  if (model.gru_event_type) {
    return model.v4_experimental
      ? "GRU-CADETS + V4 experimental checkpoint · CPU inference"
      : "GRU-CADETS event-type reranker · CPU inference";
  }
  return `${model.version ?? "Model"} checkpoint · ${model.device ?? "CPU"} inference`;
}

function csvCell(value) {
  let text = value == null ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return `"${text.replace(/"/g, '""')}"`;
}

function shortId(value) {
  if (!value) return "UNKNOWN";
  if (value.length < 20) return value;
  return `${value.slice(0, 8)}…${value.slice(-5)}`;
}

function MetricComparison({ rows, selectedAlgorithm }) {
  if (!rows?.length) return null;
  return (
    <section className="comparison-panel">
      <div className="comparison-heading">
        <div>
          <h3>Evaluation comparison</h3>
          <p>Methods use the same observed records. Held-out reference events are isolated from inference.</p>
        </div>
        <span className="comparison-count">{rows.length} methods</span>
      </div>
      <div className="comparison-table-wrap" role="region" aria-label="Algorithm comparison metrics" tabIndex="0">
        <table className="comparison-table">
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col">Inferred</th>
              <th scope="col">Precision</th>
              <th scope="col">Recall</th>
              <th scope="col">F1</th>
              <th scope="col">Type acc.</th>
              <th scope="col">Edge F1</th>
              <th scope="col">Runtime</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr
                key={row.algorithm}
                className={row.algorithm === selectedAlgorithm ? "selected-method" : ""}
              >
                <th scope="row">
                  {algorithmNames[row.algorithm] ?? row.algorithm}
                  {row.algorithm === selectedAlgorithm && <span className="selected-tag">SELECTED</span>}
                </th>
                <td>{row.predicted_count}</td>
                <td>{row.metrics.missing_event_precision.toFixed(3)}</td>
                <td>{row.metrics.missing_event_recall.toFixed(3)}</td>
                <td>{row.metrics.missing_event_f1.toFixed(3)}</td>
                <td>{row.metrics.event_type_accuracy.toFixed(3)}</td>
                <td>{row.metrics.edge_recovery_f1.toFixed(3)}</td>
                <td>{formatTime(row.inference_time_seconds)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function EventList({ title, subtitle, events, tone }) {
  const rows = events ?? [];
  return (
    <section className={`sequence-card ${tone}`}>
      <div className="sequence-heading">
        <div>
          <h3>{title}</h3>
          <p>{subtitle}</p>
        </div>
        <span className="count-pill">{rows.length}</span>
      </div>
      {rows.length === 0 ? (
        <div className="empty-events">No events in this sequence.</div>
      ) : (
        <div className="event-list">
          {rows.slice(0, 18).map((event, index) => {
            const timestamp = event.estimated_timestamp ?? event.timestamp;
            const isInferred = event.status === "inferred";
            const eventRole = tone === "reference"
              ? "REFERENCE"
              : isInferred
                ? "INFERRED"
                : "SUPPLIED";
            const roleClass = tone === "reference"
              ? "reference-tag"
              : isInferred
                ? "inferred-tag"
                : "observed-tag";
            return (
              <article className={`event-row ${isInferred ? "inferred" : ""}`} key={`${event.event_id}-${index}`}>
                <span className="event-index">{String(index + 1).padStart(2, "0")}</span>
                <div className="event-main">
                  <div className="event-label-line">
                    <strong>{event.event_type ?? "NO EVENT"}</strong>
                    <span className={`event-role ${roleClass}`}>{eventRole}</span>
                  </div>
                  <span className="event-entities">
                    {event.source_type ?? "unknown"}:{shortId(event.source_id)}
                    <span className="arrow"> → </span>
                    {event.destination_type ?? "unknown"}:{shortId(event.destination_id)}
                  </span>
                  {timestamp != null && (
                    <time>{new Date(timestamp * 1000).toISOString().replace("T", " ").slice(0, 23)} UTC</time>
                  )}
                </div>
                {event.score != null && <span className="event-score">{event.score.toFixed(3)}</span>}
              </article>
            );
          })}
          {rows.length > 18 && <div className="more-events">Showing 18 of {rows.length} events</div>}
        </div>
      )}
    </section>
  );
}

function Metric({ label, value, note }) {
  return (
    <div className="metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
      {note && <small>{note}</small>}
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [file, setFile] = useState(null);
  const [algorithm, setAlgorithm] = useState("combined");
  const [mode, setMode] = useState("direct");
  const [strategy, setStrategy] = useState("continuous");
  const [missingRatio, setMissingRatio] = useState(0.2);
  const [includeComparison, setIncludeComparison] = useState(true);
  const [inputFormat, setInputFormat] = useState("normalized");
  const [gapThreshold, setGapThreshold] = useState(0.5);
  const [combinedGapThreshold, setCombinedGapThreshold] = useState(0.01);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.3);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch("/api/health")
      .then(async (response) => {
        if (!response.ok) throw new Error("Backend health check failed.");
        return response.json();
      })
      .then((payload) => {
        setHealth(payload);
        setAlgorithm(payload.gru_model ? "gru" : payload.model ? "neural" : "hybrid");
      })
      .catch((reason) => setHealthError(reason.message));
  }, []);

  async function submitRun(selectedFile, settings) {
    setBusy(true);
    setError("");
    setResult(null);
    const form = new FormData();
    form.set("file", selectedFile);
    form.set("algorithm", settings.algorithm);
    form.set("mode", settings.mode);
    if (settings.mode === "evaluation") {
      form.set("strategy", settings.strategy);
      form.set("missing_ratio", settings.strategy === "none" ? "0" : String(settings.missingRatio));
      form.set("include_comparison", String(settings.includeComparison));
    }
    form.set("input_format", settings.inputFormat);
    form.set(
      "gap_threshold",
      String(settings.algorithm === "combined" ? settings.combinedGapThreshold : settings.gapThreshold),
    );
    form.set("confidence_threshold", String(settings.confidenceThreshold));
    try {
      const response = await fetch("/api/reconstruct", { method: "POST", body: form });
      const payload = await response.json();
      if (!response.ok) {
        const detail = payload.detail;
        throw new Error(typeof detail === "string" ? detail : "Reconstruction request failed.");
      }
      setResult(payload);
    } catch (reason) {
      setError(reason.message || "Unable to reach the reconstruction service.");
    } finally {
      setBusy(false);
    }
  }

  async function runBundledDemo() {
    setError("");
    const demoAlgorithm = health?.gru_model && health?.model
      ? "combined"
      : health?.gru_model
        ? "gru"
        : "hybrid";
    try {
      const response = await fetch("/api/sample");
      if (!response.ok) throw new Error("Could not load the bundled CADETS sample.");
      const blob = await response.blob();
      const demoFile = new File(
        [blob],
        "cadets_e3_official_2_sample.jsonl",
        { type: "application/x-ndjson" },
      );
      setFile(demoFile);
      setAlgorithm(demoAlgorithm);
      setMode("evaluation");
      setStrategy("continuous");
      setMissingRatio(0.2);
      setInputFormat("normalized");
      setIncludeComparison(true);
      await submitRun(demoFile, {
        algorithm: demoAlgorithm,
        mode: "evaluation",
        strategy: "continuous",
        missingRatio: 0.2,
        inputFormat: "normalized",
        combinedGapThreshold: 0.01,
        gapThreshold: 0.5,
        confidenceThreshold: 0.3,
        includeComparison: true,
      });
    } catch (reason) {
      setError(reason.message || "Could not run the bundled CADETS demo.");
    }
  }

  function runReconstruction(event) {
    event.preventDefault();
    if (!file) {
      setError("Choose an event log or run the bundled CADETS demo first.");
      return;
    }
    void submitRun(file, {
      algorithm,
      mode,
      strategy,
      missingRatio,
      inputFormat,
      combinedGapThreshold,
      gapThreshold,
      confidenceThreshold,
      includeComparison,
    });
  }

  function downloadResult() {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "cyberattack-provenance-review.json";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function downloadCsv() {
    if (!result) return;
    const sequences = [
      ["reference", result.reference_sequence],
      ["corrupted", result.corrupted_sequence],
      ["actual_withheld", result.actual_withheld_events],
      ["reconstructed", result.reconstructed_sequence],
      ["predicted_missing", result.predicted_missing_events],
    ];
    const columns = [
      "record_type",
      "sequence",
      "algorithm",
      "status",
      "event_id",
      "event_type",
      "source_type",
      "source_id",
      "destination_type",
      "destination_id",
      "timestamp",
      "score",
      "predicted_count",
      "precision",
      "recall",
      "f1",
      "event_type_accuracy",
      "edge_f1",
      "inference_time_seconds",
    ];
    const eventRows = sequences.flatMap(([sequence, events]) =>
      (events ?? []).map((event) => ({
        record_type: "event",
        sequence,
        algorithm: result.algorithm,
        status: sequence === "actual_withheld" ? "withheld" : event.status ?? "observed",
        event_id: event.event_id,
        event_type: event.event_type,
        source_type: event.source_type,
        source_id: event.source_id,
        destination_type: event.destination_type,
        destination_id: event.destination_id,
        timestamp: event.estimated_timestamp ?? event.timestamp,
        score: event.score,
      })),
    );
    const runMetricRow = {
      record_type: "run_metrics",
      algorithm: result.algorithm,
      predicted_count: result.predicted_missing_events.length,
      precision: result.metrics?.missing_event_precision ?? "",
      recall: result.metrics?.missing_event_recall ?? "",
      f1: result.metrics?.missing_event_f1 ?? "",
      event_type_accuracy: result.metrics?.event_type_accuracy ?? "",
      edge_f1: result.metrics?.edge_recovery_f1 ?? "",
      inference_time_seconds: result.inference_time_seconds,
    };
    const comparisonRows = (result.algorithm_comparison ?? []).map((row) => ({
      record_type: "algorithm_comparison",
      algorithm: row.algorithm,
      predicted_count: row.predicted_count,
      precision: row.metrics.missing_event_precision,
      recall: row.metrics.missing_event_recall,
      f1: row.metrics.missing_event_f1,
      event_type_accuracy: row.metrics.event_type_accuracy,
      edge_f1: row.metrics.edge_recovery_f1,
      inference_time_seconds: row.inference_time_seconds,
    }));
    const rows = [...eventRows, runMetricRow, ...comparisonRows];
    const content = [
      columns.join(","),
      ...rows.map((row) => columns.map((column) => csvCell(row[column])).join(",")),
    ].join("\r\n");
    const blob = new Blob([content], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "cyberattack-provenance-review.csv";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const metrics = result?.metrics;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-mark">K</span>
          <span>CYBER ATTACK <em>RECONSTRUCTION LAB</em></span>
        </a>
        <div className={`service-state ${health ? "online" : ""}`}>
          <span className="state-dot" />
          {health
            ? health.model
              ? "LOCAL ANALYSIS ENGINE ONLINE"
              : "LOCAL ENGINE ONLINE · STATISTICAL MODE"
            : healthError || "Connecting to local analysis engine"}
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="eyebrow"><span className="eyebrow-line" /> DIGITAL FORENSICS · PROVENANCE ANALYSIS</div>
          <h1>Review gaps in<br /><span>system activity.</span></h1>
          <p className="hero-copy">
            Examine observed provenance records and generate candidate reconstructions for review. Inferred events are analytical hypotheses—not recovered facts—and should be checked against independent evidence.
          </p>
          <div className="hero-meta">
            <span className="status-chip">
              <i /> {health?.model
                ? `${health.model.version} MODEL`
                : health
                  ? "STATISTICAL METHODS"
                  : "GRU MODEL"} · CPU
            </span>
            <span>LOCAL ANALYSIS</span>
            <span>OBSERVED ≠ INFERRED</span>
          </div>
        </section>

        <aside className="prototype-notice" role="note">
          <span className="notice-mark">!</span>
          <div>
            <strong>Research prototype—not a validated forensic product</strong>
            <p>This application does not establish chain of custody or verify source authenticity. Preserve and validate original evidence independently.</p>
          </div>
        </aside>

        <section className="workspace">
          <form className="control-panel" onSubmit={runReconstruction}>
            <div className="panel-title">
              <div className="step-number">01</div>
              <div><h2>Evidence intake</h2><p>Select an activity export and review configuration.</p></div>
            </div>

            <div className="field-label">SOURCE EXPORT <span>JSON · JSONL · CSV</span></div>
            <label
              className="upload-zone"
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                const droppedFile = event.dataTransfer.files?.[0];
                if (droppedFile) setFile(droppedFile);
              }}
            >
              <input
                type="file"
                accept=".json,.jsonl,.ndjson,.csv"
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
              />
              <span className="upload-icon">↑</span>
              <strong>{file ? file.name : "Drop an activity export"}</strong>
              <small>{file ? `${(file.size / 1024).toFixed(1)} KB · selected for local parsing` : "or select a file from this device"}</small>
            </label>
            <button
              type="button"
              className="demo-button"
              onClick={runBundledDemo}
              disabled={busy || !health}
            >
              <span className="demo-button-icon">▶</span>
              <span>
                <strong>Open bundled CADETS evaluation</strong>
                <small>
                  Bundled sample · controlled deletion · {health?.model ? "model comparison" : "statistical comparison"}
                </small>
              </span>
              <span className="demo-button-arrow">→</span>
            </button>

            <div className="form-grid">
              <label className="field">
                <span>ANALYSIS MODE</span>
                <select value={mode} onChange={(event) => setMode(event.target.value)}>
                  <option value="direct">Direct review · all uploaded records</option>
                  <option value="evaluation">Controlled evaluation · held-out split</option>
                </select>
              </label>
              <label className="field">
                <span>RECORD FORMAT</span>
                <select value={inputFormat} onChange={(event) => setInputFormat(event.target.value)}>
                  <option value="normalized">Normalized events</option>
                  <option value="cadets">Raw CADETS CDM events</option>
                </select>
              </label>
              <label className="field">
                <span>RECONSTRUCTION METHOD</span>
                <select value={algorithm} onChange={(event) => setAlgorithm(event.target.value)}>
                  {algorithms.map(([value, label]) => (
                    <option key={value} value={value}>
                      {label}
                    </option>
                  ))}
                </select>
                {health && !health.model && (
                  <small className="field-hint">
                    GRU and Combined can be selected, but require the PyTorch runtime, which is currently unavailable.
                  </small>
                )}
              </label>
            </div>

            {mode === "evaluation" ? (
              <>
                <div className="form-grid">
                  <label className="field">
                    <span>DELETION PROTOCOL</span>
                    <select value={strategy} onChange={(event) => setStrategy(event.target.value)}>
                      <option value="random">Random event removal</option>
                      <option value="continuous">Contiguous interval removal</option>
                      <option value="none">No artificial deletion</option>
                    </select>
                  </label>
                  <label className="field">
                    <span>WITHHOLD RATE <b>{strategy === "none" ? "0%" : `${Math.round(missingRatio * 100)}%`}</b></span>
                    <input
                      type="range"
                      min="0.1"
                      max="0.5"
                      step="0.1"
                      value={missingRatio}
                      disabled={strategy === "none"}
                      onChange={(event) => setMissingRatio(Number(event.target.value))}
                    />
                  </label>
                </div>

                <label className="comparison-toggle">
                  <input
                    type="checkbox"
                    checked={includeComparison}
                    onChange={(event) => setIncludeComparison(event.target.checked)}
                  />
                  <span>
                    <strong>Compare methods on the same evaluation split</strong>
                    <small>
                      {health?.model
                        ? "Runs Markov, hybrid, V4 experimental, GRU-assisted, and Combined on the same observed records."
                        : "Runs Markov, alignment, graph, and hybrid methods; model reranking is unavailable."}
                    </small>
                  </span>
                </label>
              </>
            ) : (
              <p className="score-disclaimer" role="note">
                Direct review processes every valid uploaded record without splitting or removing events.
                Accuracy metrics are unavailable without an independent reference; inferred events remain hypotheses.
              </p>
            )}

            {(algorithm === "neural" || algorithm === "combined") && (
              <label className="field threshold-field">
                <span>
                  V4 GAP DETECTION THRESHOLD{" "}
                  <b>
                    {(algorithm === "combined"
                      ? combinedGapThreshold
                      : gapThreshold
                    ).toFixed(2)}
                  </b>
                </span>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={algorithm === "combined" ? combinedGapThreshold : gapThreshold}
                  onChange={(event) => {
                    const value = Number(event.target.value);
                    if (algorithm === "combined") setCombinedGapThreshold(value);
                    else setGapThreshold(value);
                  }}
                />
                {(algorithm === "combined" || algorithm === "gru") && (
                  <small>V4 and GRU type signals refine candidates; V4 slots require this gap score threshold.</small>
                )}
              </label>
            )}
            {algorithm === "combined" && (
              <label className="field threshold-field">
                <span>CANDIDATE SCORE CUTOFF <b>{confidenceThreshold.toFixed(2)}</b></span>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={confidenceThreshold}
                  onChange={(event) => setConfidenceThreshold(Number(event.target.value))}
                />
                <small>Uncalibrated ranking threshold; this value is not a probability or confidence level.</small>
              </label>
            )}

            <button className="run-button" disabled={busy || !health}>
              {busy
                ? <><span className="spinner" /> {mode === "evaluation" && includeComparison ? "Running evaluation…" : "Analyzing records…"}</>
                : <>{mode === "direct" ? "Run direct review" : includeComparison ? "Run controlled evaluation" : "Run evaluation"} <span>→</span></>}
            </button>
            <p className="privacy-note"><span>◇</span> Files are parsed locally; temporary upload data is removed after processing.</p>
          </form>

          <aside className="model-card">
            <div className="model-card-top">
              <span className="model-badge">GRU MODEL</span>
              <span className={`model-status ${health?.gru_model ? "" : "offline"}`}>
                <i /> {health?.gru_model ? "READY" : health ? "UNAVAILABLE" : healthError ? "OFFLINE" : "LOADING"}
              </span>
            </div>
            <div className="model-glyph"><span /><span /><span /><span /><span /></div>
            <h2>Inference engine<br /><span>Bi-GRU</span></h2>
            <p>Separate local checkpoint used only to rerank event types. It does not infer gaps, timestamps, entities, or missing-event counts.</p>
            <div className="model-divider" />
            <dl>
              <div><dt>ARCHITECTURE</dt><dd>Bi-GRU</dd></div>
              <div><dt>DEVICE</dt><dd>CPU inference</dd></div>
              <div><dt>SEQUENCE LENGTH</dt><dd>{health?.gru_model?.sequence_length ?? 6} events</dd></div>
            </dl>
            <div className="model-footnote">Training-data provenance for this export is undocumented. Model output is unverified and is not an evidentiary conclusion.</div>
            {health?.model_error && (
              <p className="model-footnote" role="status">
                The GRU model cannot load in this environment. Statistical reconstruction is available; allow the PyTorch DLL through Windows policy to use GRU.
              </p>
            )}
          </aside>
        </section>

        {error && <div className="error-banner" role="alert"><strong>Run failed</strong><span>{error}</span></div>}

        {result && (
          <section className="results-section">
            <div className="results-header">
              <div>
                <div className="eyebrow"><span className="eyebrow-line" /> ANALYSIS COMPLETE</div>
                <h2>{result.mode === "direct" ? "Reconstruction review" : "Evaluation results"}</h2>
                <p>
                  Source: {result.input_summary.filename} · {result.input_summary.valid_events} parsed · {result.input_summary.rejected_events} rejected · {algorithmNames[result.algorithm] ?? result.algorithm}
                  {formatModelLabel(result.model) ? ` · ${formatModelLabel(result.model)}` : ""}
                </p>
              </div>
              <div className="export-actions">
                <button className="export-button" onClick={downloadResult}>↓ Export JSON review</button>
                <button className="export-button" onClick={downloadCsv}>↓ Export CSV review</button>
              </div>
            </div>
            {metrics ? (
              <div className="metrics-grid">
                <Metric label="MISSING-EVENT F1" value={metrics.missing_event_f1.toFixed(3)} note="timestamp-matched" />
                <Metric label="PRECISION" value={metrics.missing_event_precision.toFixed(3)} />
                <Metric label="RECALL" value={metrics.missing_event_recall.toFixed(3)} />
                <Metric label="TYPE ACCURACY" value={metrics.event_type_accuracy.toFixed(3)} />
                <Metric label="SOURCE RECOVERY" value={metrics.source_recovery_accuracy.toFixed(3)} />
                <Metric label="DESTINATION RECOVERY" value={metrics.destination_recovery_accuracy.toFixed(3)} />
                <Metric label="EDGE F1" value={metrics.edge_recovery_f1.toFixed(3)} />
                <Metric label="INFERRED CANDIDATES" value={result.predicted_missing_events.length} />
                <Metric label="INFERENCE TIME" value={formatTime(result.inference_time_seconds)} />
                <Metric label="TRACED PYTHON MEMORY" value={formatMemory(result.peak_traced_python_memory_bytes)} />
                <Metric label="SEQUENCE EDIT DISTANCE" value={metrics.sequence_edit_distance} />
              </div>
            ) : (
              <>
                <p className="score-disclaimer" role="status">
                  Direct review retained all {result.corrupted_sequence.length} supplied records. No independent reference was provided, so accuracy metrics are not reported.
                </p>
                <div className="metrics-grid">
                  <Metric label="UPLOADED OBSERVED" value={result.corrupted_sequence.length} />
                  <Metric label="INFERRED CANDIDATES" value={result.predicted_missing_events.length} />
                  <Metric label="INFERENCE TIME" value={formatTime(result.inference_time_seconds)} />
                  <Metric label="TRACED PYTHON MEMORY" value={formatMemory(result.peak_traced_python_memory_bytes)} />
                </div>
              </>
            )}
            {result.model_diagnostics && Object.keys(result.model_diagnostics).length > 0 && (
              <p className="score-disclaimer">
                GRU gap-head score {Number(result.model_diagnostics.v4_gap_detector_score).toFixed(3)}
                {" · "}
                type refinement {result.model_diagnostics.v4_type_refinement_active ? "active" : "inactive"}
                {" · "}
                candidate-score cutoff {Number(result.model_diagnostics.candidate_score_threshold).toFixed(2)}
              </p>
            )}
            <MetricComparison
              rows={result.algorithm_comparison}
              selectedAlgorithm={result.algorithm}
            />
            <section className="visualizations-section">
              <div className="visualizations-title">
                <div className="eyebrow"><span className="eyebrow-line" /> EVIDENCE REVIEW</div>
                <p>
                  Visualizations summarize the reviewed sequence
                  {result.mode === "evaluation"
                    ? "; held-out reference events are not inserted into the reconstruction."
                    : "; candidate events are marked separately from supplied records."}
                </p>
              </div>
              <div className="visualizations-grid">
                <ReconstructionTimeline events={result.reconstructed_sequence} />
                <ProvenanceGraph events={result.reconstructed_sequence} />
              </div>
            </section>
            <div className="sequence-legend" aria-label="Event roles">
              {result.mode === "evaluation" && <span><i className="role-dot original-dot" /> Held-out reference</span>}
              <span><i className="role-dot observed-dot" /> Supplied record</span>
              <span><i className="role-dot inferred-dot" /> Model-inferred candidate</span>
            </div>
            <div className={`sequence-grid ${result.mode === "direct" ? "direct-mode" : ""}`}>
              {result.mode === "evaluation" && (
                <EventList
                  title="Held-out reference"
                  subtitle="Scoring only · isolated from inference"
                  events={result.reference_sequence}
                  tone="reference"
                />
              )}
              <EventList
                title={result.mode === "direct" ? "Supplied records" : "Observed records"}
                subtitle={result.mode === "direct" ? "All uploaded records · unchanged" : "Records available to the evaluation run"}
                events={result.corrupted_sequence}
                tone="observed"
              />
              <EventList
                title="Reconstruction sequence"
                subtitle={`${result.corrupted_sequence.length} supplied · ${result.predicted_missing_events.length} inferred candidates`}
                events={result.reconstructed_sequence}
                tone="reconstructed"
              />
            </div>
            {result.mode === "evaluation" && (
              <>
                <div className="withheld-card">
                  <div><span className="withheld-mark">!</span><div><strong>Held-out reference events</strong><small>Evaluation reference only; excluded from reconstruction input.</small></div></div>
                  <span className="count-pill">{result.actual_withheld_events.length}</span>
                  <div className="withheld-tags">
                    {result.actual_withheld_events.slice(0, 12).map((event, index) => <span key={`${event.event_id}-${index}`}>{event.event_type}</span>)}
                    {result.actual_withheld_events.length > 12 && <span>+{result.actual_withheld_events.length - 12} more</span>}
                  </div>
                </div>
                <p className="score-disclaimer">Model and candidate scores are uncalibrated ranking values, not probabilities. Timestamp matches alone do not establish event or entity recovery.</p>
              </>
            )}
          </section>
        )}
      </main>
      <footer><span>ROBUST CYBER ATTACK SEQUENCE RECONSTRUCTION</span><span>Local analysis · candidate output · not validated for evidentiary use</span></footer>
    </div>
  );
}
