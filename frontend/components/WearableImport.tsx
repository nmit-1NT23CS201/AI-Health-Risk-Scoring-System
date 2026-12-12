"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  FileUp,
  HeartPulse,
  Loader2,
  Moon,
  ShieldAlert,
  Watch,
  X,
} from "lucide-react";
import { ApiError, summarizeWearable } from "@/lib/api";
import { EASE_OUT_EXPO, TAP } from "@/lib/motion";
import type { DerivedInput, WearableDay, WearableSummary } from "@/lib/types";

const MAX_FILE_BYTES = 5 * 1024 * 1024; // matches the backend limit for this endpoint

export const SAMPLES: { file: string; title: string; sub: string }[] = [
  { file: "smartwatch_sedentary_hypertensive_58m.csv", title: "Sedentary, 58 M", sub: "Office worker, raised BP" },
  { file: "smartwatch_average_adult_47m.csv", title: "Average, 47 M", sub: "A few walks a week" },
  { file: "smartwatch_active_adult_34f.csv", title: "Active, 34 F", sub: "Runs four times a week" },
];

const FIELD_LABEL: Record<string, string> = {
  mean_pulse: "Resting pulse",
  physical_activity_level: "Physical activity level",
  sedentary_minutes: "Sedentary time",
  bmi: "Body mass index",
  mean_sbp: "Systolic BP",
  mean_dbp: "Diastolic BP",
};

const CONFIDENCE: Record<DerivedInput["confidence"], string> = {
  good: "Good",
  approximate: "Approximate",
  low: "Low accuracy",
};

function fmtValue(d: DerivedInput): string {
  if (typeof d.value === "string") return d.value[0].toUpperCase() + d.value.slice(1);
  return `${d.value}${d.unit ? ` ${d.unit}` : ""}`;
}

function shortDate(iso: string): string {
  return new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, { weekday: "short", day: "numeric" });
}

/** Seven-day overview: steps as bars, resting heart rate as a line (two independent scales). */
function WeekChart({ days }: { days: WearableDay[] }) {
  const W = 560;
  const H = 150;
  const padL = 34;
  const padR = 34;
  const padT = 12;
  const padB = 26;
  const n = Math.max(days.length, 1);
  const slot = (W - padL - padR) / n;
  const maxSteps = Math.max(1000, ...days.map((d) => d.steps ?? 0));
  const hrs = days.map((d) => d.resting_heart_rate).filter((v): v is number => v !== null);
  const hrMin = hrs.length ? Math.min(...hrs) - 5 : 40;
  const hrMax = hrs.length ? Math.max(...hrs) + 5 : 100;
  const y = (v: number, lo: number, hi: number) => padT + (H - padT - padB) * (1 - (v - lo) / Math.max(hi - lo, 1));
  const points = days
    .map((d, i) => (d.resting_heart_rate === null ? null : `${padL + slot * (i + 0.5)},${y(d.resting_heart_rate, hrMin, hrMax)}`))
    .filter(Boolean)
    .join(" ");

  return (
    <figure className="wk-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby="wk-chart-title wk-chart-desc">
        <title id="wk-chart-title">Daily steps and resting heart rate</title>
        <desc id="wk-chart-desc">
          {days
            .map((d) => `${d.date}: ${d.steps ?? "no"} steps, resting heart rate ${d.resting_heart_rate ?? "not available"}`)
            .join("; ")}
        </desc>
        {[0.25, 0.5, 0.75, 1].map((f) => (
          <line key={f} x1={padL} x2={W - padR} y1={y(f, 0, 1)} y2={y(f, 0, 1)} className="wk-grid" />
        ))}
        {days.map((d, i) => {
          const h = ((d.steps ?? 0) / maxSteps) * (H - padT - padB);
          return (
            <g key={d.date}>
              <rect
                x={padL + slot * i + slot * 0.22}
                y={H - padB - h}
                width={slot * 0.56}
                height={Math.max(h, 0)}
                rx={3}
                className={d.valid ? "wk-bar" : "wk-bar invalid"}
              />
              <text x={padL + slot * (i + 0.5)} y={H - 8} textAnchor="middle" className="wk-label">
                {shortDate(d.date)}
              </text>
            </g>
          );
        })}
        <polyline points={points} className="wk-line" />
        {days.map((d, i) =>
          d.resting_heart_rate === null ? null : (
            <circle key={d.date} cx={padL + slot * (i + 0.5)} cy={y(d.resting_heart_rate, hrMin, hrMax)} r={3.2} className="wk-dot" />
          ),
        )}
        <text x={4} y={padT + 4} className="wk-axis">{Math.round(maxSteps / 1000)}k</text>
        <text x={W - 4} y={padT + 4} textAnchor="end" className="wk-axis hr">{Math.round(hrMax)}</text>
        <text x={W - 4} y={H - padB} textAnchor="end" className="wk-axis hr">{Math.round(hrMin)}</text>
      </svg>
      <figcaption className="wk-legend">
        <span><i className="sw bar" /> Steps per day</span>
        <span><i className="sw line" /> Resting heart rate (bpm)</span>
        <span><i className="sw bar invalid" /> Under 10 h worn</span>
      </figcaption>
    </figure>
  );
}

export default function WearableImport({
  open,
  onClose,
  onApply,
}: {
  open: boolean;
  onClose: () => void;
  /** Called with form-ready string values for the selected inputs. */
  onApply: (values: Record<string, string>, summary: WearableSummary) => void;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [summary, setSummary] = useState<WearableSummary | null>(null);
  const [sourceName, setSourceName] = useState("");
  const [selected, setSelected] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  // Native <dialog>: focus containment, Escape and the backdrop come from the browser.
  useEffect(() => {
    const d = dialogRef.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  async function analyse(text: string, name: string) {
    setBusy(true);
    setError(null);
    try {
      const s = await summarizeWearable(text);
      setSummary(s);
      setSourceName(name);
      setSelected(Object.fromEntries(s.derived_inputs.map((d) => [d.name, d.apply_by_default])));
    } catch (e) {
      setSummary(null);
      setError(e instanceof ApiError ? e.message : "The file could not be analysed.");
    } finally {
      setBusy(false);
    }
  }

  async function readFile(file: File) {
    if (file.size > MAX_FILE_BYTES) {
      setError("The file is larger than 5 MB. Export a shorter period (7-14 days is enough).");
      return;
    }
    if (!/\.(csv|txt)$/i.test(file.name)) {
      setError("Please choose a .csv export.");
      return;
    }
    await analyse(await file.text(), file.name);
  }

  async function loadSample(file: string, title: string) {
    setBusy(true);
    setError(null);
    try {
      const res = await fetch(`/samples/${file}`);
      if (!res.ok) throw new Error();
      await analyse(await res.text(), `Sample: ${title}`);
    } catch {
      setBusy(false);
      setError("The sample file could not be loaded.");
    }
  }

  const chosen = useMemo(() => (summary?.derived_inputs ?? []).filter((d) => selected[d.name]), [summary, selected]);
  const bpSelected = chosen.some((d) => d.name === "mean_sbp" || d.name === "mean_dbp");
  const rejected = summary ? Object.values(summary.quality.records_rejected).reduce((a, b) => a + b, 0) : 0;

  function apply() {
    if (!summary) return;
    onApply(Object.fromEntries(chosen.map((d) => [d.name, String(d.value)])), summary);
  }

  const info = summary?.info ?? {};

  return (
    <dialog ref={dialogRef} className="wx-dialog" aria-labelledby="wx-title" onClose={onClose} onCancel={onClose}>
      <div className="wx-head">
        <div className="wx-title-wrap">
          <span className="wx-icon" aria-hidden>
            <Watch size={18} />
          </span>
          <div>
            <h2 id="wx-title">Import smartwatch data</h2>
            <p>Summarise a watch export and fill matching assessment fields. Nothing is stored.</p>
          </div>
        </div>
        <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
          <X size={18} />
        </button>
      </div>

      <div className="wx-body">
        <section className="wx-source" aria-label="Data source">
          <div
            className={`wx-drop${dragging ? " over" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void readFile(f);
            }}
          >
            <FileUp size={22} aria-hidden />
            <div>
              <strong>Drop a CSV export here</strong>
              <span>or</span>
            </div>
            <motion.button
              type="button"
              className="btn-secondary"
              onClick={() => fileRef.current?.click()}
              disabled={busy}
              whileTap={busy ? undefined : TAP}
            >
              Choose file
            </motion.button>
            <input
              ref={fileRef}
              type="file"
              accept=".csv,text/csv"
              className="sr-only"
              tabIndex={-1}
              aria-hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (f) void readFile(f);
              }}
            />
          </div>

          <div className="wx-samples">
            <div className="wx-subhead">Simulated exports (7 days)</div>
            <ul>
              {SAMPLES.map((s) => (
                <li key={s.file}>
                  <div>
                    <strong>{s.title}</strong>
                    <span>{s.sub}</span>
                  </div>
                  <div className="wx-sample-actions">
                    <button type="button" className="btn-ghost sm" disabled={busy} onClick={() => void loadSample(s.file, s.title)}>
                      Analyse
                    </button>
                    <a className="icon-btn" href={`/samples/${s.file}`} download aria-label={`Download ${s.title} sample CSV`}>
                      <Download size={15} />
                    </a>
                  </div>
                </li>
              ))}
            </ul>
          </div>

          <details className="wx-format">
            <summary>Expected file format</summary>
            <p>
              One measurement per row. Required columns: <code>timestamp</code> (ISO 8601), <code>metric</code>,{" "}
              <code>value</code>. Optional: <code>unit</code>, <code>context</code>, <code>source</code>,{" "}
              <code>device_id</code>, <code>detail</code>.
            </p>
            <p>
              Metrics: heart_rate, resting_heart_rate, steps, exercise_session, sedentary_minutes, body_weight, height,
              blood_pressure_systolic/diastolic, spo2, hrv_rmssd, sleep_duration.
            </p>
          </details>
        </section>

        <section className="wx-result" aria-live="polite" aria-busy={busy}>
          <AnimatePresence mode="wait" initial={false}>
            {busy ? (
              <motion.div
                key="wx-busy"
                className="wx-placeholder"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
              >
                <Loader2 size={22} className="spin" aria-hidden />
                <span>Analysing the export…</span>
              </motion.div>
            ) : error ? (
              <motion.div
                key="wx-err"
                className="banner banner-error"
                role="alert"
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.16, ease: EASE_OUT_EXPO }}
              >
                <AlertTriangle size={16} />
                <div>{error}</div>
              </motion.div>
            ) : !summary ? (
              <motion.div
                key="wx-empty"
                className="wx-placeholder"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.14 }}
              >
                <HeartPulse size={26} aria-hidden />
                <strong>No data loaded yet</strong>
                <span>Choose a file or analyse one of the simulated exports.</span>
              </motion.div>
            ) : (
              <motion.div
                key={sourceName || "wx-summary"}
                className="wx-summary-stack"
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18, ease: EASE_OUT_EXPO }}
              >
                <div className="wx-meta">
                  <div>
                    <span>Source</span>
                    <strong title={sourceName}>{sourceName}</strong>
                  </div>
                  <div>
                    <span>Period</span>
                    <strong>
                      {summary.quality.period_start} → {summary.quality.period_end}
                    </strong>
                  </div>
                  <div>
                    <span>Valid days</span>
                    <strong>
                      {summary.quality.valid_days} / {summary.quality.period_days}
                    </strong>
                  </div>
                  <div>
                    <span>Records used</span>
                    <strong>
                      {summary.quality.records_used.toLocaleString()}
                      {rejected > 0 && <em> · {rejected} rejected</em>}
                    </strong>
                  </div>
                </div>

                {summary.days.length > 0 && <WeekChart days={summary.days} />}

                {summary.warnings.length > 0 && (
                  <div className="banner banner-warn">
                    <AlertTriangle size={16} />
                    <div>
                      {summary.warnings.map((w, i) => (
                        <div key={`${i}-${w}`}>{w}</div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="wx-subhead">Suggested assessment values</div>
                <table className="wx-table">
                  <thead>
                    <tr>
                      <th scope="col">
                        <span className="sr-only">Apply</span>
                      </th>
                      <th scope="col">Field</th>
                      <th scope="col">Value</th>
                      <th scope="col">Reliability</th>
                    </tr>
                  </thead>
                  <tbody>
                    {summary.derived_inputs.map((d) => {
                      const id = `wx-apply-${d.name}`;
                      return (
                        <tr key={d.name} className={selected[d.name] ? "on" : ""}>
                          <td>
                            <input
                              id={id}
                              type="checkbox"
                              checked={!!selected[d.name]}
                              onChange={(e) => setSelected((s) => ({ ...s, [d.name]: e.target.checked }))}
                              aria-describedby={`${id}-how`}
                            />
                          </td>
                          <td>
                            <label htmlFor={id}>{FIELD_LABEL[d.name] ?? d.name}</label>
                            <small id={`${id}-how`}>{d.method}</small>
                          </td>
                          <td className="num">{fmtValue(d)}</td>
                          <td>
                            <span className={`conf ${d.confidence}`} title={d.note}>
                              {CONFIDENCE[d.confidence]}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
                {bpSelected && (
                  <div className="banner banner-warn" role="status">
                    <ShieldAlert size={16} />
                    <div>
                      Cuffless smartwatch blood pressure is not accurate enough for clinical decisions. Prefer a cuff
                      reading where one is available.
                    </div>
                  </div>
                )}

                <div className="wx-subhead">Also recorded (not used by the models)</div>
                <div className="wx-info">
                  <div>
                    <Activity size={15} aria-hidden />
                    <span>Steps / day</span>
                    <strong>{info.mean_daily_steps?.toLocaleString() ?? "—"}</strong>
                  </div>
                  <div>
                    <Moon size={15} aria-hidden />
                    <span>Sleep / night</span>
                    <strong>
                      {info.mean_sleep_minutes != null
                        ? `${Math.floor(info.mean_sleep_minutes / 60)} h ${Math.round(info.mean_sleep_minutes % 60)} min`
                        : "—"}
                    </strong>
                  </div>
                  <div>
                    <HeartPulse size={15} aria-hidden />
                    <span>Night SpO₂ (min)</span>
                    <strong>
                      {info.mean_spo2 ?? "—"}% {info.min_spo2 != null && <em>({info.min_spo2}%)</em>}
                    </strong>
                  </div>
                  <div>
                    <HeartPulse size={15} aria-hidden />
                    <span>HRV (RMSSD)</span>
                    <strong>{info.mean_hrv_rmssd != null ? `${info.mean_hrv_rmssd} ms` : "—"}</strong>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </section>
      </div>

      <div className="wx-foot">
        <span className="wx-foot-note">
          <ShieldAlert size={14} aria-hidden /> Simulated data for demonstration. Review every value before assessing.
        </span>
        <div className="wx-foot-actions">
          <button type="button" className="btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <motion.button
            type="button"
            className="btn-primary"
            disabled={!summary || chosen.length === 0}
            onClick={apply}
            whileTap={!summary || chosen.length === 0 ? undefined : TAP}
          >
            <CheckCircle2 size={16} aria-hidden /> Apply {chosen.length} value{chosen.length === 1 ? "" : "s"}
          </motion.button>
        </div>
      </div>
    </dialog>
  );
}
