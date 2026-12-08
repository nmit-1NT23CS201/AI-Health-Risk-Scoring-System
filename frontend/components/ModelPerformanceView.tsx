"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import { AlertCircle, BarChart3, Info, RotateCcw } from "lucide-react";
import { getModelMetrics } from "@/lib/api";
import { SPRING } from "@/lib/motion";
import type { Disease, ModelConfigMetrics, ModelMetricsResponse } from "@/lib/types";

const DISEASES: { id: Disease; title: string; sub: string }[] = [
  { id: "cvd", title: "Cardiovascular disease", sub: "Self-reported prior diagnosis" },
  { id: "diabetes", title: "Diabetes", sub: "Measured values or diagnosis" },
  { id: "hypertension", title: "Hypertension", sub: "Measured blood pressure or diagnosis" },
];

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

const fmt = (n: number, d = 4) => n.toFixed(d);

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
  // Direction is spelled out in text (not only colour); for lower-is-better metrics a negative
  // difference is the improvement.
  return (
    <span className={`delta ${improved ? "up" : "down"}`}>
      {d > 0 ? "+" : "−"}
      {Math.abs(d).toFixed(4)} <span className="delta-tag">{improved ? "B better" : "A better"}</span>
    </span>
  );
}

/** Row header with a keyboard/touch-reachable explanation of the metric (replaces a title-only tooltip). */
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

function DiseasePanel({
  meta,
  a,
  b,
}: {
  meta: (typeof DISEASES)[number];
  a: ModelConfigMetrics;
  b: ModelConfigMetrics;
}) {
  return (
    <motion.article
      className="glass perf-card"
      initial={{ opacity: 0, y: 18 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-40px" }}
      whileHover={{ y: -2 }}
      transition={SPRING}
    >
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
              <PerfGroup key={g.title} scopeId={meta.id} title={g.title} rows={g.rows} a={a} b={b} />
            ))}
          </tbody>
        </table>
      </div>
    </motion.article>
  );
}

function PerfGroup({
  scopeId,
  title,
  rows,
  a,
  b,
}: {
  scopeId: string;
  title: string;
  rows: Row[];
  a: ModelConfigMetrics;
  b: ModelConfigMetrics;
}) {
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
            <td className="num">{fmt(av, d)}</td>
            <td className="num">{fmt(bv, d)}</td>
            <td className="num dcol">
              <Delta row={r} a={av} b={bv} />
            </td>
          </tr>
        );
      })}
    </>
  );
}

export default function ModelPerformanceView() {
  const [data, setData] = useState<ModelMetricsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  // Async part only (state is set after the request settles), so it can run from the mount effect.
  const fetchMetrics = useCallback(() => {
    return getModelMetrics()
      .then(
        (metrics) => {
          setData(metrics);
          setError(null);
        },
        (e: unknown) => {
          setData(null); // never show stale numbers next to an error
          setError(e instanceof Error ? e.message : "Could not load evaluation results.");
        },
      )
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    void fetchMetrics();
  }, [fetchMetrics]);

  function retry() {
    setLoading(true);
    setError(null);
    setData(null);
    void fetchMetrics();
  }

  const panels = useMemo(() => {
    if (!data) return null;
    const configs = Object.values(data.configs);
    const find = (d: Disease, m: "A" | "B") => configs.find((c) => c.disease === d && c.mode === m);
    return DISEASES.map((meta) => ({ meta, a: find(meta.id, "A"), b: find(meta.id, "B") }));
  }, [data]);

  const pairs = useMemo(
    () =>
      (panels ?? []).filter((p): p is { meta: (typeof DISEASES)[number]; a: ModelConfigMetrics; b: ModelConfigMetrics } =>
        Boolean(p.a && p.b),
      ),
    [panels],
  );

  // Trade-off summary derived from the numbers themselves (complete Mode A / Mode B pairs only), never asserted.
  const summary = useMemo(() => {
    if (pairs.length === 0) return null;
    const total = pairs.length;
    const bAuc = pairs.filter((p) => p.b.test_metrics.roc_auc > p.a.test_metrics.roc_auc).length;
    const aSens = pairs.filter(
      (p) => p.a.test_binary_at_locked_threshold.sensitivity > p.b.test_binary_at_locked_threshold.sensitivity,
    ).length;
    return { total, bAuc, aSens };
  }, [pairs]);

  return (
    <>
      <div className="page-head">
        <div className="eyebrow">Model performance</div>
        <h1>How the models were evaluated</h1>
        <p>
          How each condition performs in Basic (Mode A) and Extended + Labs (Mode B). Each condition is assessed on its
          own; nothing here is combined into a single score.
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
        <div className="stack" aria-busy="true">
          <span className="sr-only">Loading evaluation results…</span>
          {[0, 1].map((i) => (
            <div className="glass perf-card" key={i}>
              <div className="skeleton sk-title" />
              {[0, 1, 2, 3, 4].map((r) => (
                <div className="skeleton" key={r} style={{ height: 16, marginTop: 12 }} />
              ))}
            </div>
          ))}
        </div>
      )}

      {!loading && panels && (
        <div className="stack">
          {summary && (
          <section className="glass callout tradeoff" aria-label="Mode A versus Mode B">
            <div className="callout-head">
              <BarChart3 size={18} />
              <h2>Mode A vs Mode B: a trade-off, not an upgrade</h2>
            </div>
            <p>
              Adding laboratory results (Mode B) improved how well the models rank people by risk in {summary.bAuc} of{" "}
              {summary.total} condition{summary.total === 1 ? "" : "s"}. At the screening thresholds, however, Mode A flagged more people who have the
              condition in {summary.aSens} of {summary.total}. Better ranking does not automatically mean more cases are
              caught, so the right mode depends on whether catching more cases or limiting false alarms matters more.
            </p>
            <p style={{ marginTop: 10 }}>
              These are offline evaluation results for a research prototype, not clinical validation.
            </p>
          </section>
          )}
          {panels.map((p) =>
            p.a && p.b ? (
              <DiseasePanel key={p.meta.id} meta={p.meta} a={p.a} b={p.b} />
            ) : (
              <div key={p.meta.id} className="glass perf-card">
                <div className="card-top">
                  <div>
                    <h3 className="disease-name">{p.meta.title}</h3>
                    <div className="disease-sub">{p.meta.sub}</div>
                  </div>
                </div>
                <div className="banner banner-info" role="status">
                  <Info size={16} aria-hidden />
                  <span>
                    Evaluation results for{" "}
                    {!p.a && !p.b ? "Mode A and Mode B" : !p.a ? "Mode A" : "Mode B"} are not available for this
                    condition, so the comparison cannot be shown.
                  </span>
                </div>
              </div>
            ),
          )}

          <p className="disclaimer-line">
            The “B − A” column states which mode is better on each metric (“B better” / “A better”, also shown in teal
            and amber). For Brier score and calibration error lower is better, so a negative difference favours Mode B.
          </p>
        </div>
      )}
    </>
  );
}
