"use client";

/**
 * Hand-built SVG charts for the Model performance page. All data comes from /v2/model-visuals
 * (offline aggregates of the held-out NHANES test split); nothing here is per-user.
 * Every chart has a text equivalent (figcaption / sr-only summary) so it works without sight.
 */

import { useMemo, useState, type PointerEvent } from "react";
import { motion } from "framer-motion";
import { EASE_OUT_EXPO } from "@/lib/motion";
import type { ModelVisualConfig } from "@/lib/types";

const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
const n = (x: number) => x.toLocaleString("en-US");

/* ------------------------------------------------------------------ shared axes */
type Box = { w: number; h: number; l: number; r: number; t: number; b: number };
const BOX: Box = { w: 340, h: 260, l: 44, r: 12, t: 12, b: 38 };
const sx = (b: Box, x: number, max = 1) => b.l + (x / max) * (b.w - b.l - b.r);
const sy = (b: Box, y: number, max = 1) => b.h - b.b - (y / max) * (b.h - b.t - b.b);

function Axes({
  box,
  xMax = 1,
  yMax = 1,
  xLabel,
  yLabel,
  xTicks,
  yTicks,
  fmtX = (v: number) => pct(v),
  fmtY = (v: number) => pct(v),
}: {
  box: Box;
  xMax?: number;
  yMax?: number;
  xLabel: string;
  yLabel: string;
  xTicks: number[];
  yTicks: number[];
  fmtX?: (v: number) => string;
  fmtY?: (v: number) => string;
}) {
  return (
    <g className="pv-axes" aria-hidden>
      {yTicks.map((v) => (
        <g key={`y${v}`}>
          <line className="pv-gridline" x1={box.l} x2={box.w - box.r} y1={sy(box, v, yMax)} y2={sy(box, v, yMax)} />
          <text className="pv-tick" x={box.l - 6} y={sy(box, v, yMax) + 3.5} textAnchor="end">
            {fmtY(v)}
          </text>
        </g>
      ))}
      {xTicks.map((v) => (
        <text key={`x${v}`} className="pv-tick" x={sx(box, v, xMax)} y={box.h - box.b + 14} textAnchor="middle">
          {fmtX(v)}
        </text>
      ))}
      <line className="pv-axis" x1={box.l} x2={box.w - box.r} y1={box.h - box.b} y2={box.h - box.b} />
      <line className="pv-axis" x1={box.l} x2={box.l} y1={box.t} y2={box.h - box.b} />
      <text className="pv-axis-label" x={(box.l + box.w - box.r) / 2} y={box.h - 4} textAnchor="middle">
        {xLabel}
      </text>
      <text
        className="pv-axis-label"
        transform={`translate(11 ${(box.t + box.h - box.b) / 2}) rotate(-90)`}
        textAnchor="middle"
      >
        {yLabel}
      </text>
    </g>
  );
}

/* ------------------------------------------------------------------ 2. outcome grid */
/** 100-cell waffle (largest-remainder rounding) of the confusion matrix at the locked threshold. */
export function OutcomeGrid({ c, conditionName }: { c: ModelVisualConfig; conditionName: string }) {
  const { tp, fn, fp, tn } = c.confusion;
  const total = tp + fn + fp + tn;
  const cells = useMemo(() => {
    const parts = [
      { k: "tp", v: tp },
      { k: "fn", v: fn },
      { k: "fp", v: fp },
      { k: "tn", v: tn },
    ];
    const raw = parts.map((p) => (p.v / total) * 100);
    const base = raw.map(Math.floor);
    let left = 100 - base.reduce((a, b) => a + b, 0);
    raw
      .map((r, i) => ({ i, rem: r - Math.floor(r) }))
      .sort((a, b) => b.rem - a.rem)
      .forEach(({ i }) => {
        if (left > 0) {
          base[i] += 1;
          left -= 1;
        }
      });
    // a non-zero group never disappears from the picture
    parts.forEach((p, i) => {
      if (p.v > 0 && base[i] === 0) {
        base[i] = 1;
        const j = base.indexOf(Math.max(...base));
        base[j] -= 1;
      }
    });
    return parts.flatMap((p, i) => Array.from({ length: base[i] }, () => p.k));
  }, [tp, fn, fp, tn, total]);

  const pos = tp + fn;
  const neg = fp + tn;
  const legend = [
    { k: "tp", label: "Caught", sub: `had it, flagged`, v: tp },
    { k: "fn", label: "Missed", sub: `had it, not flagged`, v: fn },
    { k: "fp", label: "False alarm", sub: `didn't have it, flagged`, v: fp },
    { k: "tn", label: "Correctly clear", sub: `didn't have it, not flagged`, v: tn },
  ];

  return (
    <figure className="pv-figure">
      <div className="pv-waffle-wrap">
        <svg className="pv-waffle" viewBox="0 0 109 109" role="img" aria-label="Outcome grid: 100 squares, each about 1% of the test group">
          {cells.map((k, i) => (
            <rect key={i} className={`pv-cell ${k}`} x={(i % 10) * 11} y={Math.floor(i / 10) * 11} width={9.5} height={9.5} rx={2} />
          ))}
        </svg>
        <ul className="pv-legend-list">
          {legend.map((l) => (
            <li key={l.k}>
              <span className={`pv-swatch ${l.k}`} aria-hidden />
              <span className="pv-legend-text">
                <strong>{n(l.v)}</strong> {l.label}
                <small>{l.sub}</small>
              </span>
            </li>
          ))}
        </ul>
      </div>
      <figcaption>
        Of <strong>{n(pos)}</strong> test participants with {conditionName}, the model flagged{" "}
        <strong>{n(tp)}</strong> ({pct(tp / Math.max(1, pos))}). Of the <strong>{n(neg)}</strong> without it,{" "}
        <strong>{n(fp)}</strong> ({pct(fp / Math.max(1, neg))}) were false alarms. Each square ≈ 1% of {n(total)} people.
      </figcaption>
    </figure>
  );
}

/* ------------------------------------------------------------------ 3. ROC curve */
export function RocChart({ c, other }: { c: ModelVisualConfig; other?: ModelVisualConfig }) {
  const box = BOX;
  const [hover, setHover] = useState<number | null>(null);
  const path = (pts: [number, number, number][]) =>
    pts.map((p, i) => `${i ? "L" : "M"}${sx(box, p[0]).toFixed(1)},${sy(box, p[1]).toFixed(1)}`).join("");
  const area = `${path(c.roc)}L${sx(box, 1)},${sy(box, 0)}L${sx(box, 0)},${sy(box, 0)}Z`;
  const op = c.operating_point;
  const h = hover !== null ? c.roc[hover] : null;

  function onMove(e: PointerEvent<SVGRectElement>) {
    const svg = e.currentTarget.ownerSVGElement;
    if (!svg) return;
    const r = svg.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * box.w;
    const fpr = Math.min(1, Math.max(0, (x - box.l) / (box.w - box.l - box.r)));
    let best = 0;
    c.roc.forEach((p, i) => {
      if (Math.abs(p[0] - fpr) < Math.abs(c.roc[best][0] - fpr)) best = i;
    });
    setHover(best);
  }

  return (
    <figure className="pv-figure">
      <svg className="pv-svg" viewBox={`0 0 ${box.w} ${box.h}`} role="img" aria-labelledby={`roc-${c.disease}-${c.mode}`}>
        <title id={`roc-${c.disease}-${c.mode}`}>
          {`ROC curve, Mode ${c.mode}: area under the curve ${c.roc_auc.toFixed(3)}. At the locked threshold ${c.threshold}, ${pct(op.tpr)} of cases are caught with a ${pct(op.fpr)} false-alarm rate.`}
        </title>
        <Axes
          box={box}
          xLabel="False-alarm rate (1 − specificity)"
          yLabel="Cases caught (sensitivity)"
          xTicks={[0, 0.25, 0.5, 0.75, 1]}
          yTicks={[0, 0.25, 0.5, 0.75, 1]}
        />
        <line className="pv-chance" x1={sx(box, 0)} y1={sy(box, 0)} x2={sx(box, 1)} y2={sy(box, 1)} />
        <text className="pv-note" x={sx(box, 0.62)} y={sy(box, 0.55)} transform={`rotate(-37 ${sx(box, 0.62)} ${sy(box, 0.55)})`}>
          random guess (0.50)
        </text>
        {other && <path className={`pv-roc-other mode-${other.mode}`} d={path(other.roc)} />}
        <path className="pv-roc-area" d={area} />
        <path className={`pv-roc mode-${c.mode}`} d={path(c.roc)} />
        <circle className="pv-op" cx={sx(box, op.fpr)} cy={sy(box, op.tpr)} r={5} />
        <text className="pv-op-label" x={sx(box, op.fpr) + 8} y={sy(box, op.tpr) + 14}>
          {`threshold ${c.threshold}`}
        </text>
        {h && (
          <g aria-hidden>
            <line className="pv-cross" x1={sx(box, h[0])} x2={sx(box, h[0])} y1={box.t} y2={box.h - box.b} />
            <circle className="pv-hover-dot" cx={sx(box, h[0])} cy={sy(box, h[1])} r={3.5} />
          </g>
        )}
        <rect
          className="pv-hit"
          x={box.l}
          y={box.t}
          width={box.w - box.l - box.r}
          height={box.h - box.t - box.b}
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        />
      </svg>
      <div className="pv-readout" aria-live="polite">
        {h ? (
          <>
            At a cut-off of <strong>{h[2].toFixed(3)}</strong>: catches <strong>{pct(h[1])}</strong> of cases,{" "}
            <strong>{pct(h[0])}</strong> false alarms
          </>
        ) : (
          <>
            <span className="pv-key mode-cur" /> Mode {c.mode} AUC <strong>{c.roc_auc.toFixed(3)}</strong>
            {other && (
              <>
                {"  "}
                <span className="pv-key mode-other" /> Mode {other.mode} {other.roc_auc.toFixed(3)}
              </>
            )}
            <span className="pv-hint"> · hover the curve</span>
          </>
        )}
      </div>
    </figure>
  );
}

/* ------------------------------------------------------------------ 4. risk-score separation */
export function SeparationChart({ c }: { c: ModelVisualConfig }) {
  const box = BOX;
  const { edges, positive, negative } = c.histogram;
  const nPos = positive.reduce((a, b) => a + b, 0) || 1;
  const nNeg = negative.reduce((a, b) => a + b, 0) || 1;
  const pShare = positive.map((v) => v / nPos);
  const nShare = negative.map((v) => v / nNeg);
  const xMax = edges[edges.length - 1];
  const yMaxRaw = Math.max(...pShare, ...nShare);
  // round the axis up to a whole tick step so the top tick is the top of the plot
  const step = yMaxRaw <= 0.2 ? 0.05 : 0.1;
  const yMax = Math.max(step, Math.ceil(yMaxRaw / step - 1e-9) * step);
  const yTicks = Array.from({ length: Math.round(yMax / step) + 1 }, (_, i) => +(i * step).toFixed(2));
  const xStep = xMax <= 0.5 ? 0.1 : 0.2;
  const xTicks = Array.from({ length: Math.floor(xMax / xStep + 1e-9) + 1 }, (_, i) => +(i * xStep).toFixed(2));

  // Flagged shares come from the exact confusion counts (bins need not align with the threshold).
  const { tp, fn, fp, tn } = c.confusion;
  const flaggedPos = tp / Math.max(1, tp + fn);
  const flaggedNeg = fp / Math.max(1, fp + tn);
  const tx = sx(box, c.threshold, xMax);
  const bw = (i: number) => sx(box, edges[i + 1], xMax) - sx(box, edges[i], xMax);

  const outline = (shares: number[]) =>
    shares
      .map((v, i) => `${i ? "L" : "M"}${sx(box, edges[i], xMax).toFixed(1)},${sy(box, v, yMax).toFixed(1)}H${sx(box, edges[i + 1], xMax).toFixed(1)}`)
      .join("");

  return (
    <figure className="pv-figure">
      <svg className="pv-svg" viewBox={`0 0 ${box.w} ${box.h}`} role="img" aria-labelledby={`sep-${c.disease}-${c.mode}`}>
        <title id={`sep-${c.disease}-${c.mode}`}>
          {`Distribution of estimated risk: people with the condition sit further right than people without it. The threshold ${c.threshold} splits flagged from not flagged.`}
        </title>
        <Axes
          box={box}
          xMax={xMax}
          yMax={yMax}
          xLabel="Estimated risk from the model"
          yLabel="Share of group"
          xTicks={xTicks}
          yTicks={yTicks}
        />
        <rect className="pv-flag-zone" x={tx} y={box.t} width={Math.max(0, box.w - box.r - tx)} height={box.h - box.t - box.b} />
        {nShare.map((v, i) => (
          <rect key={`n${i}`} className="pv-bar neg" x={sx(box, edges[i], xMax) + 0.3} y={sy(box, v, yMax)} width={Math.max(0, bw(i) - 0.6)} height={sy(box, 0, yMax) - sy(box, v, yMax)}>
            <title>{`${pct(edges[i], 1)}–${pct(edges[i + 1], 1)}: ${negative[i]} without the condition`}</title>
          </rect>
        ))}
        {pShare.map((v, i) => (
          <rect key={`p${i}`} className="pv-bar pos" x={sx(box, edges[i], xMax) + 0.3} y={sy(box, v, yMax)} width={Math.max(0, bw(i) - 0.6)} height={sy(box, 0, yMax) - sy(box, v, yMax)}>
            <title>{`${pct(edges[i], 1)}–${pct(edges[i + 1], 1)}: ${positive[i]} with the condition`}</title>
          </rect>
        ))}
        <path className="pv-outline neg" d={outline(nShare)} />
        <path className="pv-outline pos" d={outline(pShare)} />
        <line className="pv-threshold" x1={tx} x2={tx} y1={box.t} y2={box.h - box.b} />
        <text className="pv-threshold-label" x={tx + 5} y={box.t + 10}>
          {`flagged ≥ ${c.threshold}`}
        </text>
      </svg>
      <div className="pv-readout">
        <span className="pv-key pos" /> With the condition (n={n(c.n_positive)}) · <strong>{pct(flaggedPos)}</strong> flagged
        <br />
        <span className="pv-key neg" /> Without (n={n(c.n_test - c.n_positive)}) · <strong>{pct(flaggedNeg)}</strong> flagged
      </div>
    </figure>
  );
}

/* ------------------------------------------------------------------ 5. calibration */
export function CalibrationChart({ c, brier, ece }: { c: ModelVisualConfig; brier?: number; ece?: number }) {
  const box = BOX;
  const top = Math.max(...c.calibration.map((d) => Math.max(d.mean_predicted, d.observed_rate)));
  const step = top <= 0.35 ? 0.1 : 0.2;
  const max = Math.min(1, Math.ceil((top + 0.04) / step - 1e-9) * step);
  const ticks = Array.from({ length: Math.floor(max / step + 1e-9) + 1 }, (_, i) => +(i * step).toFixed(2));
  const line = c.calibration
    .map((d, i) => `${i ? "L" : "M"}${sx(box, d.mean_predicted, max).toFixed(1)},${sy(box, d.observed_rate, max).toFixed(1)}`)
    .join("");

  return (
    <figure className="pv-figure">
      <svg className="pv-svg" viewBox={`0 0 ${box.w} ${box.h}`} role="img" aria-labelledby={`cal-${c.disease}-${c.mode}`}>
        <title id={`cal-${c.disease}-${c.mode}`}>
          {`Calibration by risk decile: predicted risk against the share who actually had the condition. Points near the diagonal mean the estimates can be read as real probabilities.`}
        </title>
        <Axes box={box} xMax={max} yMax={max} xLabel="Predicted risk (average in decile)" yLabel="Actually had it" xTicks={ticks} yTicks={ticks} />
        <line className="pv-chance" x1={sx(box, 0, max)} y1={sy(box, 0, max)} x2={sx(box, max, max)} y2={sy(box, max, max)} />
        <text className="pv-note" x={sx(box, max * 0.74, max)} y={sy(box, max * 0.81, max)} transform={`rotate(-37 ${sx(box, max * 0.74, max)} ${sy(box, max * 0.81, max)})`}>
          perfect calibration
        </text>
        <path className="pv-cal-line" d={line} />
        {c.calibration.map((d, i) => (
          <circle key={i} className="pv-cal-dot" cx={sx(box, d.mean_predicted, max)} cy={sy(box, d.observed_rate, max)} r={4.5}>
            <title>{`Decile ${i + 1} (${d.count} people, risk ${pct(d.lo, 1)}–${pct(d.hi, 1)}): predicted ${pct(d.mean_predicted, 1)}, actual ${pct(d.observed_rate, 1)}`}</title>
          </circle>
        ))}
      </svg>
      <div className="pv-readout">
        Each dot = one tenth of the test group ({n(c.calibration[0]?.count ?? 0)} people).
        {brier !== undefined && ece !== undefined && (
          <>
            {" "}
            Brier <strong>{brier.toFixed(3)}</strong> · calibration error <strong>{pct(ece, 1)}</strong>
          </>
        )}
      </div>
    </figure>
  );
}

/* ------------------------------------------------------------------ 6. global SHAP */
export function GlobalShapChart({ c, limit = 10 }: { c: ModelVisualConfig; limit?: number }) {
  const rows = c.shap_global.slice(0, limit);
  const max = Math.max(...rows.map((r) => r.mean_abs_shap), 1e-12);
  return (
    <figure className="pv-figure">
      <ol className="pv-shap" aria-label="Features ranked by average impact on the model">
        {rows.map((r, i) => (
          <li key={r.feature} className="pv-shap-row">
            <span className="pv-shap-rank" aria-hidden>
              {r.rank}
            </span>
            <span className="pv-shap-name">{r.label}</span>
            <span className="pv-shap-track" aria-hidden>
              <motion.span
                className="pv-shap-bar"
                style={{ width: `${(r.mean_abs_shap / max) * 100}%`, transformOrigin: "left center" }}
                initial={{ scaleX: 0 }}
                animate={{ scaleX: 1 }}
                transition={{ duration: 0.28, ease: EASE_OUT_EXPO, delay: 0.03 + i * 0.025 }}
              />
            </span>
            <span className="pv-shap-val">{r.mean_abs_shap.toFixed(3)}</span>
          </li>
        ))}
      </ol>
      <figcaption>
        Mean |SHAP| on the test set: how much each input moves the {c.model_name} model&apos;s output on average, in either
        direction. It shows what the model relies on, not cause and effect.
      </figcaption>
    </figure>
  );
}
