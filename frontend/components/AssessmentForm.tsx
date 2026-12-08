"use client";

import { useMemo, useRef, useState } from "react";
import { motion } from "framer-motion";
import { AlertCircle, FlaskConical, Info, RotateCcw, ShieldAlert, Sparkles, Watch } from "lucide-react";
import type { FeatureMeta, Mode } from "@/lib/types";
import { buildInputs, formatNumber, type FormValues } from "@/lib/form";
import { hasOptionLabels, optionLabel, optionLabels } from "@/lib/labels";
import ModeToggle from "./ModeToggle";
import { TAP } from "@/lib/motion";

export interface SampleProfile {
  id: string;
  label: string;
  values: FormValues;
}

// Presentation grouping only. Fields the backend returns that are not listed here fall into the
// laboratory group, so new backend fields still render without a code change.
const GROUPS: { id: string; title: string; names: string[] }[] = [
  { id: "patient", title: "Patient", names: ["age", "gender", "bmi", "waist_circumference"] },
  { id: "vitals", title: "Vitals", names: ["mean_sbp", "mean_dbp", "mean_pulse"] },
  {
    id: "lifestyle",
    title: "Lifestyle",
    names: [
      "smoking_status",
      "alcohol_frequency",
      "physical_activity_level",
      "sedentary_minutes",
      "education_level",
      "poverty_income_ratio",
    ],
  },
];

/** Moves focus between radio chips with the arrow keys (roving tabindex), selecting as it goes. */
function chipKeyTarget(key: string, index: number, count: number): number | null {
  switch (key) {
    case "ArrowRight":
    case "ArrowDown":
      return (index + 1) % count;
    case "ArrowLeft":
    case "ArrowUp":
      return (index - 1 + count) % count;
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return null;
  }
}

function Field({
  meta,
  value,
  error,
  fromWatch = false,
  onChange,
}: {
  meta: FeatureMeta;
  value: string;
  error?: string;
  /** The current value was filled from a smartwatch import. */
  fromWatch?: boolean;
  onChange: (v: string) => void;
}) {
  const id = `f-${meta.name}`;
  const labelId = `${id}-label`;
  const errorId = `${id}-error`;
  const hintId = `${id}-hint`;
  const descId = `${id}-desc`;
  const { min, max } = meta.hard_bounds;
  const wide = meta.allowed_values !== null && meta.allowed_values.length > 2;
  const [descOpen, setDescOpen] = useState(false);
  const chipRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const range =
    meta.allowed_values || hasOptionLabels(meta.name)
      ? null
      : meta.training_range
        ? `typical ${formatNumber(meta.training_range[0])}–${formatNumber(meta.training_range[1])}`
        : min !== null && max !== null
          ? `${formatNumber(min)}–${formatNumber(max)}`
          : null;

  const describedBy =
    [error ? errorId : range ? hintId : null, meta.description ? descId : null].filter(Boolean).join(" ") || undefined;

  const labelContent = (
    <>
      {meta.label}
      {meta.required && (
        <>
          <span className="req" aria-hidden="true">
            *
          </span>
          <span className="sr-only"> (required)</span>
        </>
      )}
    </>
  );

  const label = (
    <div className="field-label">
      {meta.allowed_values ? (
        <span id={labelId}>{labelContent}</span>
      ) : (
        <label id={labelId} htmlFor={id}>
          {labelContent}
        </label>
      )}
      {fromWatch && (
        <span className="watch-badge" title="Filled from smartwatch data">
          <Watch size={11} aria-hidden />
          <span className="sr-only">(from smartwatch)</span>
        </span>
      )}
      {meta.description && (
        <button
          type="button"
          className="info"
          aria-label={`About ${meta.label}`}
          aria-expanded={descOpen}
          aria-controls={descId}
          onClick={() => setDescOpen((o) => !o)}
        >
          <Info size={13} aria-hidden />
        </button>
      )}
    </div>
  );

  // Always in the DOM so aria-describedby can reference it; only shown visually when expanded.
  const description = meta.description && (
    <span id={descId} className={descOpen ? "field-desc" : "sr-only"}>
      {meta.description}
    </span>
  );

  const errorText = error && (
    <span id={errorId} className="field-error">
      {error}
    </span>
  );

  if (meta.allowed_values) {
    const options = meta.allowed_values;
    const checkedIndex = options.indexOf(value);
    const focusIndex = checkedIndex >= 0 ? checkedIndex : 0;
    return (
      <div className={`field${wide ? " wide" : ""}`}>
        {label}
        {description}
        <div
          className="chips"
          role="radiogroup"
          id={id}
          aria-labelledby={labelId}
          aria-describedby={describedBy}
          aria-required={meta.required || undefined}
          aria-invalid={error ? true : undefined}
        >
          {options.map((opt, i) => (
            <motion.button
              key={opt}
              ref={(el) => {
                chipRefs.current[i] = el;
              }}
              whileTap={TAP}
              type="button"
              role="radio"
              aria-checked={value === opt}
              tabIndex={i === focusIndex ? 0 : -1}
              className={`chip${error ? " invalid" : ""}`}
              // Optional choices can be cleared by selecting the active option again.
              onClick={() => onChange(value === opt && !meta.required ? "" : opt)}
              onKeyDown={(e) => {
                const next = chipKeyTarget(e.key, i, options.length);
                if (next === null) return;
                e.preventDefault();
                chipRefs.current[next]?.focus();
                onChange(options[next]);
              }}
            >
              {optionLabel(meta.name, opt)}
            </motion.button>
          ))}
        </div>
        {errorText}
      </div>
    );
  }

  if (hasOptionLabels(meta.name)) {
    return (
      <div className="field wide">
        {label}
        {description}
        <div className="input-wrap">
          <select
            id={id}
            className={`input select${error ? " invalid" : ""}${value === "" ? " placeholder" : ""}`}
            value={value}
            aria-invalid={error ? true : undefined}
            aria-required={meta.required || undefined}
            aria-describedby={describedBy}
            onChange={(e) => onChange(e.target.value)}
          >
            <option value="">{meta.required ? "Select…" : "Not specified"}</option>
            {optionLabels(meta.name).map(([code, text]) => (
              <option key={code} value={code}>
                {text}
              </option>
            ))}
          </select>
        </div>
        {errorText}
      </div>
    );
  }

  return (
    <div className="field">
      {label}
      {description}
      <div className="input-wrap">
        {/* Free text rather than type="number": browsers blank out unparseable number input (e.g. "1e"),
            which would silently drop it. buildInputs() reports it as "Enter a number" instead. */}
        <input
          id={id}
          className={`input${error ? " invalid" : ""}`}
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          value={value}
          placeholder={meta.required ? "Required" : "Optional"}
          aria-invalid={error ? true : undefined}
          aria-required={meta.required || undefined}
          aria-describedby={describedBy}
          onChange={(e) => onChange(e.target.value)}
        />
        {meta.unit && (
          <span className="input-unit" aria-hidden="true">
            {meta.unit}
          </span>
        )}
      </div>
      {errorText ??
        (range && (
          <span id={hintId} className="field-hint">
            {range}
            {meta.unit && <span className="sr-only"> {meta.unit}</span>}
          </span>
        ))}
    </div>
  );
}

type SectionId = "patient" | "vitals" | "lifestyle" | "labs";

export default function AssessmentForm({
  mode,
  modeLocked,
  onModeChange,
  features,
  featuresError,
  featuresLoading,
  onRetry,
  values,
  onValueChange,
  onFill,
  onReset,
  profiles,
  saveToHistory,
  onSaveToHistoryChange,
  patientName,
  onPatientNameChange,
  submitting,
  onSubmit,
  serverErrors,
  watchFields,
  onImportWearable,
}: {
  mode: Mode;
  /** True while a prediction is running: switching mode is blocked so the result matches the form. */
  modeLocked: boolean;
  onModeChange: (m: Mode) => void;
  features: FeatureMeta[] | null;
  featuresError: string | null;
  featuresLoading: boolean;
  onRetry: () => void;
  values: FormValues;
  onValueChange: (name: string, value: string) => void;
  onFill: (p: SampleProfile) => void;
  onReset: () => void;
  profiles: SampleProfile[];
  saveToHistory: boolean;
  onSaveToHistoryChange: (v: boolean) => void;
  patientName: string;
  onPatientNameChange: (v: string) => void;
  submitting: boolean;
  onSubmit: (values: FormValues) => void;
  serverErrors: string[];
  /** Fields whose current value came from a smartwatch import (shown with a badge). */
  watchFields: Set<string>;
  onImportWearable: () => void;
}) {
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [section, setSection] = useState<SectionId>("patient");
  const sectionRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const bodyRef = useRef<HTMLDivElement>(null);

  const sections = useMemo(() => {
    const known = new Set(GROUPS.flatMap((g) => g.names));
    const byName = new Map((features ?? []).map((f) => [f.name, f]));
    const list: { id: SectionId; title: string; fields: FeatureMeta[] }[] = GROUPS.map((g) => ({
      id: g.id as SectionId,
      title: g.title,
      fields: g.names.map((n) => byName.get(n)).filter((f): f is FeatureMeta => !!f),
    }));
    const labs = (features ?? []).filter((f) => !known.has(f.name));
    if (labs.length > 0) list.push({ id: "labs", title: "Laboratory", fields: labs });
    return list.filter((s) => s.fields.length > 0);
  }, [features]);

  // A mode switch drops stale validation messages and leaves the lab tab if it no longer exists
  // (state adjusted during render, not in an effect).
  const [errorsMode, setErrorsMode] = useState(mode);
  if (errorsMode !== mode) {
    setErrorsMode(mode);
    setErrors({});
    if (mode === "A" && section === "labs") setSection("patient");
  }

  const active = sections.find((s) => s.id === section) ?? sections[0];
  const filled = (f: FeatureMeta) => (values[f.name] ?? "").trim() !== "";
  const labsSection = sections.find((s) => s.id === "labs");
  const labsFilled = labsSection ? labsSection.fields.filter(filled).length : 0;
  // Mode B estimates drift lower when labs are left out, so nudge toward Mode A (non-blocking).
  const showLabsNudge = mode === "B" && !!labsSection && labsFilled < 4;
  const requiredMissing = sections.flatMap((s) => s.fields).filter((f) => f.required && !filled(f)).length;

  function goTo(id: SectionId, focusTab = false) {
    setSection(id);
    bodyRef.current?.scrollTo({ top: 0 });
    if (focusTab) sectionRefs.current[sections.findIndex((s) => s.id === id)]?.focus();
  }

  function onSectionKey(e: React.KeyboardEvent, i: number) {
    const n = sections.length;
    const keys: Record<string, number> = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 };
    const next = keys[e.key];
    if (next === undefined) return;
    e.preventDefault();
    goTo(sections[next].id, true);
  }

  function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!features) return;
    const { errors: found } = buildInputs(features, values);
    setErrors(found);
    if (Object.keys(found).length > 0) {
      // Jump to the first section with a problem and focus its first invalid field.
      const target = sections.find((s) => s.fields.some((f) => found[f.name]));
      const first = target?.fields.find((f) => found[f.name]);
      if (target) setSection(target.id);
      if (first) {
        requestAnimationFrame(() => {
          const el = document.getElementById(`f-${first.name}`);
          const focusEl = el?.getAttribute("role") === "radiogroup" ? el.querySelector<HTMLElement>("[tabindex='0']") : el;
          focusEl?.focus();
        });
      }
      return;
    }
    onSubmit(values);
  }

  const setValue = (name: string, v: string) => {
    if (errors[name]) setErrors((prev) => ({ ...prev, [name]: "" }));
    onValueChange(name, v);
  };

  const hasErrors = Object.values(errors).some(Boolean) || serverErrors.length > 0;

  return (
    <form className="intake" onSubmit={submit} noValidate aria-labelledby="intake-title">
      <div className="intake-head">
        <div className="intake-title-row">
          <h2 id="intake-title">Patient intake</h2>
          <div className="intake-tools">
            <button type="button" className="btn-secondary sm" onClick={onImportWearable}>
              <Watch size={14} aria-hidden /> Smartwatch
            </button>
            <label className="sample-select">
              <span className="sr-only">Fill with a sample profile</span>
              <Sparkles size={13} aria-hidden />
              <select
                value=""
                onChange={(e) => {
                  const p = profiles.find((x) => x.id === e.target.value);
                  if (p) onFill(p);
                }}
              >
                <option value="">Sample…</option>
                {profiles.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
        <ModeToggle mode={mode} onChange={onModeChange} disabled={modeLocked} />
      </div>

      {featuresLoading && !features && (
        <div className="intake-body" aria-busy="true">
          <span className="sr-only">Loading the assessment form…</span>
          {[0, 1, 2, 3, 4].map((i) => (
            <div key={i} className="skeleton" style={{ height: 40, marginBottom: 12 }} />
          ))}
        </div>
      )}

      {featuresError && (
        <div className="intake-body">
          <div className="banner banner-error" role="alert">
            <AlertCircle size={16} />
            <div>
              <strong>Could not load the assessment form.</strong>
              <div>{featuresError}</div>
              <button type="button" className="btn-ghost" style={{ marginTop: 8 }} onClick={onRetry}>
                <RotateCcw size={13} /> Try again
              </button>
            </div>
          </div>
        </div>
      )}

      {features && active && (
        <>
          <div className="section-tabs" role="tablist" aria-label="Intake sections">
            {sections.map((s, i) => {
              const done = s.fields.filter(filled).length;
              const bad = s.fields.some((f) => errors[f.name]);
              const selected = s.id === active.id;
              return (
                <button
                  key={s.id}
                  ref={(el) => {
                    sectionRefs.current[i] = el;
                  }}
                  type="button"
                  role="tab"
                  id={`sec-tab-${s.id}`}
                  aria-selected={selected}
                  aria-controls={selected ? "sec-panel" : undefined}
                  tabIndex={selected ? 0 : -1}
                  className={`section-tab${bad ? " has-error" : ""}`}
                  onClick={() => goTo(s.id)}
                  onKeyDown={(e) => onSectionKey(e, i)}
                >
                  <span className="st-title">{s.title}</span>
                  <span className="st-count" aria-label={`${done} of ${s.fields.length} filled${bad ? ", has errors" : ""}`}>
                    {done}/{s.fields.length}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="intake-body" ref={bodyRef}>
            <div role="tabpanel" id="sec-panel" aria-labelledby={`sec-tab-${active.id}`}>
              {active.id === "patient" && (
                <div className="field patient-name">
                  <label className="field-label" htmlFor="patient-name">
                    Patient name or reference <span className="opt">(optional, saved with history only)</span>
                  </label>
                  <input
                    id="patient-name"
                    className="input"
                    type="text"
                    maxLength={120}
                    value={patientName}
                    placeholder="e.g., Aarav Sharma or MRN-0042"
                    autoComplete="off"
                    aria-describedby="history-privacy-note"
                    disabled={!saveToHistory}
                    onChange={(e) => onPatientNameChange(e.target.value)}
                  />
                </div>
              )}

              {active.id === "labs" && showLabsNudge && (
                <div className="banner banner-warn compact" role="status">
                  <FlaskConical size={15} />
                  <div>
                    Most laboratory fields are empty. Without lab results, Mode A gives a more reliable estimate.{" "}
                    <button type="button" className="link-btn" disabled={modeLocked} onClick={() => onModeChange("A")}>
                      Switch to Mode A
                    </button>
                  </div>
                </div>
              )}

              <div className="fields">
                {active.fields.map((f) => (
                  <Field
                    key={f.name}
                    meta={f}
                    value={values[f.name] ?? ""}
                    error={errors[f.name]}
                    fromWatch={watchFields.has(f.name)}
                    onChange={(v) => setValue(f.name, v)}
                  />
                ))}
              </div>
            </div>
          </div>

          <div className="intake-foot">
            {hasErrors && (
              <div className="banner banner-error compact" role="alert">
                <AlertCircle size={15} />
                <div>
                  <strong>Please review the highlighted values.</strong>
                  {serverErrors.length > 0 && (
                    <ul>
                      {serverErrors.map((s, i) => (
                        <li key={`${i}-${s}`}>{s}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            )}
            {!hasErrors && showLabsNudge && active.id !== "labs" && (
              <p className="foot-hint">
                <FlaskConical size={13} aria-hidden /> Mode B works best with laboratory results ({labsFilled} entered).
              </p>
            )}
            <div className="foot-row">
              <label className="check">
                <input type="checkbox" checked={saveToHistory} onChange={(e) => onSaveToHistoryChange(e.target.checked)} />
                Save to history
              </label>
              <span className="privacy-note" id="history-privacy-note">
                <ShieldAlert size={13} aria-hidden />
                <span>Stored for this browser only, without a login. Avoid real names on shared computers.</span>
              </span>
            </div>
            <div className="foot-actions">
              <button type="button" className="btn-ghost" onClick={onReset} aria-label="Clear form and results">
                <RotateCcw size={14} /> Clear
              </button>
              <button type="submit" className="btn-primary" disabled={submitting}>
                {submitting ? (
                  <>
                    <span className="spinner" /> Calculating…
                  </>
                ) : (
                  <>
                    Run assessment
                    {requiredMissing > 0 && <span className="btn-note">{requiredMissing} required left</span>}
                  </>
                )}
              </button>
            </div>
          </div>
        </>
      )}
    </form>
  );
}
