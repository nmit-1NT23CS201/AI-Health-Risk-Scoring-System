"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, BarChart3, ChevronDown, Info, RotateCcw } from "lucide-react";
import { getModelMetrics, getModelVisuals } from "@/lib/api";
import { EASE_OUT_EXPO, SPRING_SNAPPY, STAGGER_CONTAINER, STAGGER_ITEM } from "@/lib/motion";
import type { Disease, Mode, ModelConfigMetrics, ModelMetricsResponse, ModelVisualsResponse } from "@/lib/types";
import { CalibrationChart, GlobalShapChart, OutcomeGrid, RocChart, SeparationChart } from "@/components/PerformanceCharts";

const DISEASES: { id: Disease; title: string; short: string; noun: string; sub: string }[] = [
  { id: "cvd", title: "Cardiovascular disease", short: "CVD", noun: "cardiovascular disease", sub: "Self-reported prior diagnosis" },
  { id: "diabetes", title: "Diabetes", short: "Diabetes", noun: "diabetes", sub: "Measured values or diagnosis" },
  { id: "hypertension", title: "Hypertension", short: "Hypertension", noun: "hypertension", sub: "Measured blood pressure or diagnosis" },
];
const MODES: { id: Mode; title: string; sub: string }[] = [
  { id: "A", title: "Mode A", sub: "no blood test" },
  { id: "B", title: "Mode B", sub: "with labs" },
];

const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
const key = (d: Disease, m: Mode) => `${d}_mode_${m.toLowerCase()}`;

/* ------------------------------------------------------------------ methodology tables (unchanged content) */
type Row = {
  key: string;
  label: string;
  hint: string;
  get: (c: ModelConfigMetrics) => number;
  better: "higher" | "lower" | "none";
  digits?: number;
};

const GROUPS: { title: string; rows: Row[] }[] = [
  {
    title: "Discrimination",
    rows: [
      { key: "roc", label: "ROC-AUC", hint: "How well the model ranks people with the condition above those without (0.5 = chance, 1 = perfect).", get: (c) => c.test_metrics.roc_auc, better: "higher" },
      { key: "pr", label: "PR-AUC", hint: "Precision–recall trade-off across all thresholds; depends strongly on how common the condition is.", get: (c) => c.test_metrics.pr_auc, better: "higher" },
    ],
  },
  {
    title: "Calibration",
    rows: [
      { key: "brier", label: "Brier score", hint: "Mean squared error of the estimated probabilities (lower is better).", get: (c) => c.test_metrics.brier_score, better: "lower" },
      { key: "ece", label: "ECE", hint: "Expected calibration error: average gap between estimated and observed rates (lower is better).", get: (c) => c.test_metrics.ece, better: "lower" },
    ],
  },
  {
    title: "Operating point at the locked screening threshold",
    rows: [
      { key: "thr", label: "Threshold", hint: "Locked cut-off chosen on validation data; estimates at or above it are flagged.", get: (c) => c.locked_threshold, better: "none", digits: 2 },
      { key: "sens", label: "Sensitivity", hint: "Share of people with the condition who are flagged.", get: (c) => c.test_binary_at_locked_threshold.sensitivity, better: "higher" },
      { key: "spec", label: "Specificity", hint: "Share of people without the condition who are not flagged.", get: (c) => c.test_binary_at_locked_threshold.specificity, better: "higher" },
      { key: "prec", label: "Precision", hint: "Share of flagged people who have the condition.", get: (c) => c.test_binary_at_locked_threshold.precision, better: "higher" },
      { key: "npv", label: "NPV", hint: "Share of people not flagged who do not have the condition.", get: (c) => c.test_binary_at_locked_threshold.npv, better: "higher" },
      { key: "f1", label: "F1", hint: "Balance of precision and sensitivity.", get: (c) => c.test_binary_at_locked_threshold.f1, better: "higher" },
      { key: "bacc", label: "Balanced accuracy", hint: "Average of sensitivity and specificity.", get: (c) => c.test_binary_at_locked_threshold.balanced_accuracy, better: "higher" },
    ],
  },
];

function Delta({ row, a, b }: { row: Row; a: number; b: number }) {
  if (row.better === "none") {
    return (
      <span className="delta flat">
        <span aria-hidden="true">—</span>
        <span className="sr-only">not compared</span>
      </span>
    );
  }
  const d = b - a;
  if (Math.abs(d) < 0.00005) {
    return (
      <span className="delta flat">
        0.0000 <span className="delta-tag">same</span>
      </span>
    );
  }
  const improved = row.better === "higher" ? d > 0 : d < 0;
  return (
    <span className={`delta ${improved ? "up" : "down"}`}>
      {d > 0 ? "+" : "−"}
      {Math.abs(d).toFixed(4)} <span className="delta-tag">{improved ? "B better" : "A better"}</span>
    </span>
  );
}

function MetricLabel({ row, scopeId }: { row: Row; scopeId: string }) {
  const [open, setOpen] = useState(false);
  const hintId = `hint-${scopeId}-${row.key}`;
  return (
    <>
      <span className="metric-label">
        {row.label}
        <button
          type="button"
          className="info"
          aria-label={`About ${row.label}`}
          aria-expanded={open}
          aria-controls={hintId}
          onClick={() => setOpen((o) => !o)}
        >
          <Info size={13} aria-hidden />
        </button>
      </span>
      <span id={hintId} className={open ? "metric-hint" : "sr-only"}>
        {row.hint}
        {row.better === "higher" ? " Higher is better." : ""}
      </span>
    </>
  );
}

function MetricsTable({ meta, a, b }: { meta: (typeof DISEASES)[number]; a: ModelConfigMetrics; b: ModelConfigMetrics }) {
  return (
    <article className="glass perf-card">
      <div className="card-top">
        <div>
          <h3 className="disease-name">{meta.title}</h3>
          <div className="disease-sub">{meta.sub}</div>
        </div>
      </div>
      <div className="perf-scroll">
        <table className="perf-table">
          <thead>
            <tr>
              <th scope="col">
                <span className="sr-only">Metric</span>
              </th>
              <th scope="col">
                <span className="mode-badge">Mode A</span>
              </th>
              <th scope="col">
                <span className="mode-badge">Mode B</span>
              </th>
              <th scope="col" className="dcol">
                <span aria-hidden="true">B − A</span>
                <span className="sr-only">Difference, Mode B minus Mode A</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {GROUPS.map((g) => (
              <MetricGroup key={g.title} scopeId={meta.id} title={g.title} rows={g.rows} a={a} b={b} />
            ))}
          </tbody>
        </table>
      </div>
    </article>
  );
}

function MetricGroup({ scopeId, title, rows, a, b }: { scopeId: string; title: string; rows: Row[]; a: ModelConfigMetrics; b: ModelConfigMetrics }) {
  return (
    <>
      <tr className="group-row">
        <th colSpan={4} scope="colgroup">
          {title}
        </th>
      </tr>
      {rows.map((r) => {
        const av = r.get(a);
        const bv = r.get(b);
        const d = r.digits ?? 4;
        return (
          <tr key={r.key}>
            <th scope="row">
              <MetricLabel row={r} scopeId={scopeId} />
            </th>
            <td className="num">{av.toFixed(d)}</td>
            <td className="num">{bv.toFixed(d)}</td>
            <td className="num dcol">
              <Delta row={r} a={av} b={bv} />
            </td>
          </tr>
        );
      })}
    </>
  );
}

/* ------------------------------------------------------------------ selector */
function Choice<T extends string>({
  idPrefix,
  label,
  options,
  value,
  onChange,
}: {
  idPrefix: string;
  label: string;
  options: { id: T; title: string; sub?: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  function onKeyDown(e: KeyboardEvent, i: number) {
    const map: Record<string, number> = {
      ArrowRight: (i + 1) % options.length,
      ArrowDown: (i + 1) % options.length,
      ArrowLeft: (i - 1 + options.length) % options.length,
      ArrowUp: (i - 1 + options.length) % options.length,
      Home: 0,
      End: options.length - 1,
    };
    const next = map[e.key];
    if (next === undefined) return;
    e.preventDefault();
    refs.current[next]?.focus();
    onChange(options[next].id);
  }
  return (
    <div className="pv-choice" role="radiogroup" aria-label={label}>
      {options.map((o, i) => {
        const on = o.id === value;
        return (
          <button
            key={o.id}
            ref={(el) => {
              refs.current[i] = el;
            }}
            type="button"
            role="radio"
            aria-checked={on}
            tabIndex={on ? 0 : -1}
            className={`pv-choice-btn${on ? " on" : ""}`}
            onClick={() => onChange(o.id)}
            onKeyDown={(e) => onKeyDown(e, i)}
          >
            {on && <motion.span layoutId={`pv-pill-${idPrefix}`} className="pv-choice-pill" transition={SPRING_SNAPPY} aria-hidden />}
            {o.title}
            {o.sub && <small>{o.sub}</small>}
          </button>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------ cards */
function Card({ title, question, children, className = "" }: { title: string; question: string; children: ReactNode; className?: string }) {
  return (
    <section className={`pv-card ${className}`} aria-label={title}>
      <header className="pv-card-head">
        <h3>{title}</h3>
        <p>{question}</p>
      </header>
      {children}
    </section>
  );
}

function aucBand(auc: number) {
  // Hosmer & Lemeshow's conventional reading of the area under the ROC curve
  if (auc >= 0.9) return { label: "outstanding", cls: "good" };
  if (auc >= 0.8) return { label: "excellent", cls: "good" };
  if (auc >= 0.7) return { label: "acceptable", cls: "ok" };
  return { label: "poor", cls: "weak" };
}

function Kpis({ m }: { m: ModelConfigMetrics }) {
  const t = m.test_metrics;
  const op = m.test_binary_at_locked_threshold;
  const baseline = t.observed_rate * (1 - t.observed_rate);
  const band = aucBand(t.roc_auc);
  const items = [
    {
      k: "ROC-AUC",
      v: t.roc_auc.toFixed(3),
      tag: band,
      sub: `Ranks a random person with the condition above one without it ${pct(t.roc_auc)} of the time (coin flip = 50%).`,
    },
    {
      k: "Sensitivity",
      v: pct(op.sensitivity, 1),
      sub: `Catches about ${Math.round(op.sensitivity * 10)} in 10 people who have the condition.`,
    },
    {
      k: "Specificity",
      v: pct(op.specificity, 1),
      sub: `Correctly clears about ${Math.round(op.specificity * 10)} in 10 people who don't.`,
    },
    {
      k: "Brier score",
      v: t.brier_score.toFixed(3),
      sub: `Probability error; lower is better. Guessing the average rate for everyone scores ${baseline.toFixed(3)}.`,
    },
  ];
  return (
    <motion.div
      className="pv-kpis"
      role="list"
      aria-label="Headline test-set metrics"
      variants={STAGGER_CONTAINER}
      initial="hidden"
      animate="show"
    >
      {items.map((it) => (
        <motion.div key={it.k} className="pv-kpi" role="listitem" variants={STAGGER_ITEM}>
          <div className="pv-kpi-k">
            {it.k}
            {it.tag && <span className={`pv-tag ${it.tag.cls}`}>{it.tag.label}</span>}
          </div>
          <div className="pv-kpi-v">{it.v}</div>
          <div className="pv-kpi-sub">{it.sub}</div>
        </motion.div>
      ))}
    </motion.div>
  );
}

function ModeCompare({ a, b, current }: { a: ModelConfigMetrics; b: ModelConfigMetrics; current: Mode }) {
  const rows: { k: string; get: (c: ModelConfigMetrics) => number; better: "higher" | "lower"; f: (x: number) => string }[] = [
    { k: "ROC-AUC", get: (c) => c.test_metrics.roc_auc, better: "higher", f: (x) => x.toFixed(3) },
    { k: "PR-AUC", get: (c) => c.test_metrics.pr_auc, better: "higher", f: (x) => x.toFixed(3) },
    { k: "Sensitivity", get: (c) => c.test_binary_at_locked_threshold.sensitivity, better: "higher", f: (x) => pct(x, 1) },
    { k: "Specificity", get: (c) => c.test_binary_at_locked_threshold.specificity, better: "higher", f: (x) => pct(x, 1) },
    { k: "Precision", get: (c) => c.test_binary_at_locked_threshold.precision, better: "higher", f: (x) => pct(x, 1) },
    { k: "Brier score", get: (c) => c.test_metrics.brier_score, better: "lower", f: (x) => x.toFixed(3) },
  ];
  const dAuc = b.test_metrics.roc_auc - a.test_metrics.roc_auc;
  const dSens = b.test_binary_at_locked_threshold.sensitivity - a.test_binary_at_locked_threshold.sensitivity;
  return (
    <>
      <table className="pv-compare">
        <thead>
          <tr>
            <th scope="col">
              <span className="sr-only">Metric</span>
            </th>
            <th scope="col" className={current === "A" ? "cur" : ""}>
              Mode A <small>{a.model_name}</small>
            </th>
            <th scope="col" className={current === "B" ? "cur" : ""}>
              Mode B <small>{b.model_name}</small>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const av = r.get(a);
            const bv = r.get(b);
            const win = Math.abs(av - bv) < 1e-9 ? null : (r.better === "higher" ? bv > av : bv < av) ? "B" : "A";
            return (
              <tr key={r.k}>
                <th scope="row">{r.k}</th>
                <td className={win === "A" ? "win" : ""}>
                  {r.f(av)}
                  {win === "A" && <span className="sr-only"> (better)</span>}
                </td>
                <td className={win === "B" ? "win" : ""}>
                  {r.f(bv)}
                  {win === "B" && <span className="sr-only"> (better)</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="pv-compare-note">
        Adding labs {dAuc >= 0 ? "improves" : "lowers"} ranking (ROC-AUC {dAuc >= 0 ? "+" : "−"}
        {Math.abs(dAuc).toFixed(3)})
        {Math.abs(dSens) >= 0.005 && (
          <>
            {" "}
            and {dSens > 0 ? "catches more" : "catches fewer"} cases at the screening threshold ({dSens > 0 ? "+" : "−"}
            {pct(Math.abs(dSens), 1)})
          </>
        )}
        . Better ranking does not automatically mean more cases are caught: each mode has its own locked threshold.
      </p>
    </>
  );
}

/* ------------------------------------------------------------------ page */
export default function ModelPerformanceView() {
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [visuals, setVisuals] = useState<ModelVisualsResponse | null>(null);
  const [visualsError, setVisualsError] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [disease, setDisease] = useState<Disease>("cvd");
  const [mode, setMode] = useState<Mode>("A");

  // Charts are an enhancement: if they fail (e.g. an older API), the metrics still show.
  const fetchAll = useCallback(() => {
    const vis = getModelVisuals().then(
      (v) => {
        setVisuals(v);
        setVisualsError(false);
      },
      () => {
        setVisuals(null);
        setVisualsError(true);
      },
    );
    const met = getModelMetrics().then(
      (m) => {
        setMetrics(m);
        setError(null);
      },
      (e: unknown) => {
        setMetrics(null); // never show stale numbers next to an error
        setError(e instanceof Error ? e.message : "Could not load evaluation results.");
      },
    );
    return Promise.allSettled([vis, met]).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    void fetchAll();
  }, [fetchAll]);

  function retry() {
    setLoading(true);
    setError(null);
    setMetrics(null);
    setVisuals(null);
    void fetchAll();
  }

  const meta = DISEASES.find((d) => d.id === disease) ?? DISEASES[0];
  const m = metrics?.configs[key(disease, mode)];
  const ma = metrics?.configs[key(disease, "A")];
  const mb = metrics?.configs[key(disease, "B")];
  const v = visuals?.configs[key(disease, mode)];
  const vOther = visuals?.configs[key(disease, mode === "A" ? "B" : "A")];

  const pairs = useMemo(
    () =>
      DISEASES.map((d) => ({ meta: d, a: metrics?.configs[key(d.id, "A")], b: metrics?.configs[key(d.id, "B")] })).filter(
        (p): p is { meta: (typeof DISEASES)[number]; a: ModelConfigMetrics; b: ModelConfigMetrics } => Boolean(p.a && p.b),
      ),
    [metrics],
  );

  return (
    <>
      <div className="page-head">
        <div className="eyebrow">Model performance</div>
        <h1>How well the models work</h1>
        <p>
          Results on the held-out test set: {`15%`} of NHANES participants the models never saw during training, tuning or
          threshold selection. Each condition is evaluated on its own; nothing is combined into a single score.
        </p>
      </div>

      {error && (
        <div className="banner banner-error" role="alert">
          <AlertCircle size={16} />
          <div>
            <strong>{error}</strong>
            <div>
              <button type="button" className="btn-ghost" style={{ marginTop: 8 }} onClick={retry}>
                <RotateCcw size={13} /> Try again
              </button>
            </div>
          </div>
        </div>
      )}

      {loading && (
        <div className="pv-grid" aria-busy="true">
          <span className="sr-only">Loading evaluation results…</span>
          {[0, 1, 2, 3].map((i) => (
            <div className="pv-card" key={i}>
              <div className="skeleton sk-title" />
              <div className="skeleton" style={{ height: 180, marginTop: 12 }} />
            </div>
          ))}
        </div>
      )}

      {!loading && metrics && (
        <div className="pv-page">
          <div className="pv-toolbar">
            <Choice idPrefix="disease" label="Condition" options={DISEASES.map((d) => ({ id: d.id, title: d.short }))} value={disease} onChange={setDisease} />
            <Choice idPrefix="mode" label="Input mode" options={MODES} value={mode} onChange={setMode} />
            {m && (
              <div className="pv-meta">
                <span>
                  <strong>{m.model_name}</strong>
                </span>
                <span>{m.n_test.toLocaleString("en-US")} test participants</span>
                <span>{pct(m.test_metrics.observed_rate, 1)} have it</span>
                <span>
                  threshold <strong>{m.locked_threshold}</strong>
                </span>
              </div>
            )}
          </div>

          {!m ? (
            <div className="banner banner-info" role="status">
              <Info size={16} aria-hidden />
              <span>Evaluation results for this model are not available.</span>
            </div>
          ) : (
            <AnimatePresence mode="wait" initial={false}>
              <motion.div
                key={`${disease}-${mode}`}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.16, ease: EASE_OUT_EXPO }}
                className="pv-body"
              >
                <Kpis m={m} />

                {visualsError && (
                  <div className="banner banner-info" role="status">
                    <Info size={16} aria-hidden />
                    <span>Charts are not available from the API right now; the numbers below are unaffected.</span>
                  </div>
                )}

                {v && (
                  <div className="pv-grid">
                    <Card title="Who gets flagged" question={`What happens to the test group at the threshold of ${v.threshold}?`}>
                      <OutcomeGrid c={v} conditionName={meta.noun} />
                    </Card>
                    <Card title="ROC curve" question="How well does the model separate cases from non-cases at every possible cut-off?">
                      <RocChart c={v} other={vOther} />
                    </Card>
                    <Card title="Risk score separation" question="Do people with the condition get higher scores than people without it?">
                      <SeparationChart c={v} />
                    </Card>
                    <Card title="Calibration" question="When the model says 20%, do about 20% really have the condition?">
                      <CalibrationChart c={v} brier={m.test_metrics.brier_score} ece={m.test_metrics.ece} />
                    </Card>
                    <Card title="What the model relies on" question="Which inputs drive this model's estimates overall (global SHAP)?">
                      <GlobalShapChart c={v} />
                    </Card>
                    {ma && mb && (
                      <Card title="Mode A vs Mode B" question={`What do lab results add for ${meta.noun}?`}>
                        <ModeCompare a={ma} b={mb} current={mode} />
                      </Card>
                    )}
                  </div>
                )}
              </motion.div>
            </AnimatePresence>
          )}

          <details className="pv-method">
            <summary>
              <BarChart3 size={16} aria-hidden />
              <span>Methodology and full metric tables</span>
              <ChevronDown size={16} className="pv-chev" aria-hidden />
            </summary>
            <div className="pv-method-body">
              <ul className="pv-caveats">
                {metrics.caveats.map((c) => (
                  <li key={c}>{c}</li>
                ))}
                <li>
                  Thresholds were locked on validation data (sensitivity and specificity both at least 65%, then the best
                  Youden&apos;s J) before the test set was evaluated once.
                </li>
                {visuals?.notes.map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
              {pairs.map((p) => (
                <MetricsTable key={p.meta.id} meta={p.meta} a={p.a} b={p.b} />
              ))}
              <p className="disclaimer-line">
                The “B − A” column states which mode is better on each metric. For Brier score and calibration error lower is
                better, so a negative difference favours Mode B. These are offline evaluation results for a research
                prototype, not clinical validation.
              </p>
            </div>
          </details>
        </div>
      )}
    </>
  );
}
